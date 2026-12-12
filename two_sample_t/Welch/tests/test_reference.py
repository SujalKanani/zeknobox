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
    s = {"DATASET_NAME": "processed_data", "PAIRS": "20,20 60,60 100,100"}
    s.update(kw)
    return R.build_config(s, ROOT)


def _ds():
    return R.load_dataset(ROOT / "datasets", "processed_data")


def test_dataset_groups():
    ds = _ds()
    assert list(ds.groups) == ["MCI", "MCI_to_Dementia"]
    assert (len(ds.groups["MCI"]), len(ds.groups["MCI_to_Dementia"])) == (420, 168)
    assert R.two_groups(ds, _cfg()) == ("MCI", "MCI_to_Dementia")


def test_reference_matches_scipy_welch():
    ds = _ds()
    a, b = np.array(ds.groups["MCI"][:30]), np.array(ds.groups["MCI_to_Dementia"][:17])
    ref = R.reference(a, b)["t"]
    res = stats.ttest_ind(a, b, equal_var=False)
    assert ref["t_signed"] == pytest.approx(res.statistic, rel=1e-12)
    assert ref["p_two_sided"] == pytest.approx(res.pvalue, rel=1e-10)
    v1, v2 = a.var(ddof=1) / 30, b.var(ddof=1) / 17
    v = (v1 + v2) ** 2 / (v1 ** 2 / 29 + v2 ** 2 / 16)
    assert ref["v"] == pytest.approx(v, rel=1e-12)
    assert ref["df"] == int(np.floor(v))
    assert ref["p_floor_df"] == pytest.approx(2 * stats.t.sf(abs(res.statistic), int(v)))


def test_tests_equal_lab_create_cohort():
    """The original run_setup_pro create_cohort: sample min(group, 100) values with
    random_state=110 once, take the first n; scipy ttest_ind(equal_var=False) on them.
    The values in the circuit are x 10000, as the original run_data_artifact_t."""
    pd = pytest.importorskip("pandas")
    data = pd.read_csv(RAW, index_col="RID")
    mci = data.loc[data.DIAGNOSIS == "MCI", "Hipp_to_ICV"]
    dem = data.loc[data.DIAGNOSIS == "MCI_to_Dementia", "Hipp_to_ICV"]
    np.random.seed(110)                       # reference create_cohort: ONE stream
    c1 = mci.sample(n=min(len(mci), 100)).to_numpy(dtype=float)
    c2 = dem.sample(n=min(len(dem), 100)).to_numpy(dtype=float)
    # the lab xlsx (lab_p) was made with the old per-group draw:
    b1 = mci.sample(n=min(len(mci), 100), random_state=110).to_numpy(dtype=float)
    b2 = dem.sample(n=min(len(dem), 100), random_state=110).to_numpy(dtype=float)
    tests = R.tests_of(_ds(), _cfg())
    assert [t for t, _, _ in tests] == ["n20x20", "n60x60", "n100x100"]
    lab_p = {20: 9.856034e-04, 60: 2.779108e-05, 100: 4.529346e-07}   # the original xlsx
    for (_, x1, x2), n in zip(tests, (20, 60, 100)):
        assert np.allclose(np.array(x1) / 1e4, c1[:n], rtol=1e-12)
        assert np.allclose(np.array(x2) / 1e4, c2[:n], rtol=1e-12)
        res = stats.ttest_ind(c1[:n], c2[:n], equal_var=False)
        ref = R.reference(x1, x2)["t"]
        assert ref["p_two_sided"] == pytest.approx(res.pvalue, rel=1e-9)
        lab = R.reference(b1[:n] * 1e4, b2[:n] * 1e4)["t"]       # old per-group draw
        assert lab["p_two_sided"] == pytest.approx(lab_p[n], rel=1e-6)


@pytest.mark.parametrize("n1,n2", [(20, 20), (64, 30), (2, 64)])
def test_c0_circuit_float_equals_reference(n1, n2):
    """The original C0 math (float PyTorch, inside C0Link) gives the reference |t| and floor(v);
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
    with pytest.raises(R.SettingError):
        R.build_config({"N1_MAX": "100", "N2_MAX": "100", "N_LOOKUP": "150"}, ROOT)


def test_store_checks_pass():
    for e in R.list_datasets(ROOT / "datasets"):
        ds = R.load_dataset(ROOT / "datasets", f"{e['name']}@{e['version']}")
        assert ds.n > 0 and len(ds.sha256) == 64
