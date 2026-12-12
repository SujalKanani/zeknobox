"""The reference (run_setup_pro.reference) against scipy and the original create_cohort +
ttest_ind, the C0 circuit (PyTorch, float) against the reference, its gate, and the
shipped dataset store."""
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "examples" / "raw" / "processed_data.csv"


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data", "PAIRS": "70,70 100,100"}
    s.update(kw)
    return R.build_config(s, ROOT)


def _ds():
    return R.load_dataset(ROOT / "datasets", "processed_data")


def test_dataset_groups():
    ds = _ds()
    assert list(ds.groups) == ["MCI", "MCI_to_Dementia"]
    assert (len(ds.groups["MCI"]), len(ds.groups["MCI_to_Dementia"])) == (420, 168)
    assert R.two_groups(ds, _cfg()) == ("MCI", "MCI_to_Dementia")


def test_reference_matches_scipy_pooled():
    ds = _ds()
    a, b = np.array(ds.groups["MCI"][:30]), np.array(ds.groups["MCI_to_Dementia"][:17])
    ref = R.reference(a, b)["t"]
    res = stats.ttest_ind(a, b, equal_var=True)
    assert ref["t_signed"] == pytest.approx(res.statistic, rel=1e-12)
    assert ref["p_two_sided"] == pytest.approx(res.pvalue, rel=1e-10)
    assert ref["df"] == 45
    sp2 = (29 * a.var(ddof=1) + 16 * b.var(ddof=1)) / 45
    t_ = (a.mean() - b.mean()) / np.sqrt(sp2 * (1 / 30 + 1 / 17))
    assert ref["F"] == pytest.approx(abs(t_), rel=1e-12)


def test_tests_equal_lab_create_cohort():
    """The original run_setup_pro create_cohort: np.random.seed(110), then mci.sample(n=n1) and
    mci_dem.sample(n=n2) from that one stream; ttest_ind(equal_var=True). The values in
    the circuit are x 100000, as the original run_data_artifact_t."""
    pd = pytest.importorskip("pandas")
    data = pd.read_csv(RAW, index_col="RID")
    mci = data.loc[data.DIAGNOSIS == "MCI", "Hipp_to_ICV"]
    dem = data.loc[data.DIAGNOSIS == "MCI_to_Dementia", "Hipp_to_ICV"]
    tests = R.tests_of(_ds(), _cfg(PAIRS="50,50 70,70 100,100 30,60"))
    assert [t for t, _, _ in tests] == ["n50x50", "n70x70", "n100x100", "n30x60"]
    for (_, x1, x2), (n1, n2) in zip(tests, ((50, 50), (70, 70), (100, 100), (30, 60))):
        np.random.seed(110)
        g1 = mci.sample(n=n1).to_numpy(dtype=float)
        g2 = dem.sample(n=n2).to_numpy(dtype=float)
        assert np.allclose(np.array(x1) / 1e5, g1, rtol=1e-12)
        assert np.allclose(np.array(x2) / 1e5, g2, rtol=1e-12)
        res = stats.ttest_ind(g1, g2, equal_var=True)
        assert R.reference(x1, x2)["t"]["p_two_sided"] == pytest.approx(res.pvalue, rel=1e-9)


@pytest.mark.parametrize("n1,n2", [(20, 20), (64, 30), (2, 64)])
def test_c0_circuit_float_equals_reference(n1, n2):
    """The original C0 math (float PyTorch, inside C0Link) gives the reference |t| and n1+n2-2;
    the gate is 0; f_ref and k_ref carry the nonce."""
    torch = pytest.importorskip("torch")
    ds = _ds()
    x1, x2 = ds.groups["MCI"][:n1], ds.groups["MCI_to_Dementia"][:n2]
    ref = R.reference(x1, x2)["t"]
    mod = R.load_c0(64, 64, 126)
    link = R.C0Link(mod.MODEL_CLASS(), 64, 64, x_cap=1e9, scale=14)
    nonce = [0.25, -0.5, 0.75]
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(x1, x2, 64, 64, nonce, [7.0, -3.0, 5.0], [-6.0, 2.0, 4.0])]
    with torch.no_grad():
        f_ref, k_ref, gate, t, s_ref = link(*inp)
    assert float(gate) == pytest.approx(0.0, abs=1e-6)
    assert float(t) == pytest.approx(ref["F"], rel=1e-4)
    assert f_ref[0, 1:].tolist() == nonce
    assert round(float(k_ref[0, 0])) == ref["df"]
    assert k_ref[0, 1:].tolist() == nonce
    assert float(s_ref) == float(np.sign(np.mean(x1) - np.mean(x2)))


def test_c0_gate_catches_padding_and_bad_n():
    torch = pytest.importorskip("torch")
    ds = _ds()
    mod = R.load_c0(16, 16, 30)
    link = R.C0Link(mod.MODEL_CLASS(), 16, 16, x_cap=1e9, scale=14)

    def gate(x1, n1, x2, n2):
        d1, _, d2, _, nn_ = R.c0_input(x1, x2, 16, 16, [0.1, 0.2, 0.3], [7.0, -3.0, 5.0], [-6.0, 2.0, 4.0])
        inp = [torch.tensor([v], dtype=torch.float32)
               for v in (d1, [float(n1)], d2, [float(n2)], nn_)]
        with torch.no_grad():
            return float(link(*inp)[2])

    x1, x2 = ds.groups["MCI"][:10], ds.groups["MCI_to_Dementia"][:8]
    assert gate(x1, 10, x2, 8) == pytest.approx(0.0, abs=1e-6)
    assert gate(x1, 9, x2, 8) > 0.1          # a value of sample 1 hidden in its padding
    assert gate(x1, 10, x2, 7) > 0.1         # a value of sample 2 hidden in its padding
    assert gate(x1, 9.5, x2, 8) > 0.1        # n1 not a whole number
    assert gate(x1[:1], 1, x2, 8) > 0.1      # n1 < 2


def test_n_lookup_must_hold_the_largest_df():
    """C0 clamps df at N_LOOKUP - 1, so df = n1 + n2 - 2 must be < N_LOOKUP."""
    for bad in ("150", "198"):
        with pytest.raises(R.SettingError):
            R.build_config({"N1_MAX": "100", "N2_MAX": "100", "N_LOOKUP": bad}, ROOT)
    R.build_config({"N1_MAX": "100", "N2_MAX": "100", "N_LOOKUP": "199"}, ROOT)


def test_store_checks_pass():
    for e in R.list_datasets(ROOT / "datasets"):
        ds = R.load_dataset(ROOT / "datasets", f"{e['name']}@{e['version']}")
        assert ds.n > 0 and len(ds.sha256) == 64
