"""The reference (run_setup_pro.reference) against scipy and the original create_cohort +
f_stat_local, the C0 circuit (PyTorch, float) against the reference, its gate, and the
shipped dataset store."""
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "examples" / "raw" / "processed_data.csv"


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data", "PAIRS": "10,10 50,50"}
    s.update(kw)
    return R.build_config(s, ROOT)


def _groups():
    ds = R.load_dataset(ROOT / "datasets", "processed_data")
    return ds, ds.groups["MCI"], ds.groups["MCI_to_Dementia"]


def test_dataset_groups():
    ds, g1, g2 = _groups()
    assert list(ds.groups) == ["MCI", "MCI_to_Dementia"]
    assert (len(g1), len(g2)) == (420, 168)
    assert R.two_groups(ds, _cfg()) == ("MCI", "MCI_to_Dementia")


def test_reference_matches_scipy():
    _, g1, g2 = _groups()
    a, b = np.array(g1[:30]), np.array(g2[:20])
    ref = R.reference(a, b, 1.0, 1.0)["F"]
    F = a.var(ddof=1) / b.var(ddof=1)
    assert ref["F"] == pytest.approx(F, rel=1e-12)
    assert (ref["df"], ref["df2"]) == (29, 19)
    cdf = stats.f.cdf(F, 29, 19)
    assert ref["p_two_sided"] == pytest.approx(2 * min(cdf, 1 - cdf), rel=1e-12)
    assert ref["p_upper"] == pytest.approx(stats.f.sf(F, 29, 19), rel=1e-12)
    # sigma1^2, sigma2^2 scale F as (s1^2/sigma1^2) / (s2^2/sigma2^2)
    assert R.reference(a, b, 2.0, 0.5)["F"]["F"] == pytest.approx(F / 4, rel=1e-12)


def test_tests_equal_lab_create_cohort():
    """The original create_cohort: np.random.seed(110), then pandas sample(n) of group 1 and group 2 from that one
    stream (Guideline.ipynb), x 100; then
    its f_stat_local and two-sided p_scipy (variance_1 = variance_2 = 1)."""
    pd = pytest.importorskip("pandas")
    data = pd.read_csv(RAW, index_col="RID")
    mci = data.loc[data.DIAGNOSIS == "MCI", "Hipp_to_ICV"]
    dem = data.loc[data.DIAGNOSIS == "MCI_to_Dementia", "Hipp_to_ICV"]
    ds, _, _ = _groups()
    tests = R.tests_of(ds, _cfg())
    assert [t for t, _, _ in tests] == ["n10x10", "n50x50"]
    for (_, x1, x2), n in zip(tests, (10, 50)):
        np.random.seed(110)                   # reference create_cohort: ONE stream
        g1 = mci.sample(n=n).to_numpy(dtype=float) * 100
        g2 = dem.sample(n=n).to_numpy(dtype=float) * 100
        assert np.allclose(x1, g1, rtol=1e-14) and np.allclose(x2, g2, rtol=1e-14)
        s1 = np.sum((g1 - g1.mean()) ** 2) / (n - 1)
        s2 = np.sum((g2 - g2.mean()) ** 2) / (n - 1)
        f_lab = s1 / (s2 + 1e-12)
        cdf = stats.f.cdf(f_lab, n - 1, n - 1)
        ref = R.reference(x1, x2)["F"]
        assert ref["F"] == pytest.approx(f_lab, rel=1e-8)
        assert ref["p_two_sided"] == pytest.approx(2 * min(cdf, 1 - cdf), rel=1e-6)


@pytest.mark.parametrize("n1,n2", [(10, 10), (50, 40), (2, 51)])
def test_c0_circuit_float_equals_reference(n1, n2):
    """The original C0 math (float PyTorch, inside C0Link) gives the reference F, df1, df2; the
    gate is 0; f_ref and k_ref carry the nonce."""
    torch = pytest.importorskip("torch")
    _, g1, g2 = _groups()
    x1, x2 = g1[:n1], g2[:n2]
    ref = R.reference(x1, x2)["F"]
    mod = R.load_c0(51, 51)
    link = R.C0Link(mod.MODEL_CLASS(), 51, 51, x_cap=1e9)
    nonce = [0.25, -0.5, 0.75]
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(x1, x2, 1.0, 1.0, 51, 51, nonce,
                                 [7.0, -3.0, 5.0], [-6.0, 2.0, 4.0])]
    with torch.no_grad():
        f_ref, k_ref, gate, F = link(*inp)
    assert float(gate) == pytest.approx(0.0, abs=1e-6)
    assert float(F) == pytest.approx(ref["F"], rel=1e-3)
    assert f_ref[0, 1:].tolist() == nonce
    assert [round(float(v)) for v in k_ref[0, :2]] == [ref["df"], ref["df2"]]
    assert k_ref[0, 2:].tolist() == nonce


def test_c0_gate_catches_padding_and_bad_n():
    torch = pytest.importorskip("torch")
    _, g1, g2 = _groups()
    mod = R.load_c0(16, 16)
    link = R.C0Link(mod.MODEL_CLASS(), 16, 16, x_cap=1e9)

    def gate(x1, n1, x2, n2):
        d1, s1, _, d2, s2, _, nn_ = R.c0_input(x1, x2, 1.0, 1.0, 16, 16, [0.1, 0.2, 0.3],
                                              [7.0, -3.0, 5.0], [-6.0, 2.0, 4.0])
        inp = [torch.tensor([v], dtype=torch.float32)
               for v in (d1, s1, [float(n1)], d2, s2, [float(n2)], nn_)]
        with torch.no_grad():
            return float(link(*inp)[2])

    x1, x2 = g1[:10], g2[:8]
    assert gate(x1, 10, x2, 8) == pytest.approx(0.0, abs=1e-6)
    assert gate(x1, 9, x2, 8) > 0.1          # a value of sample 1 hidden in its padding
    assert gate(x1, 10, x2, 7) > 0.1         # a value of sample 2 hidden in its padding
    assert gate(x1, 9.5, x2, 8) > 0.1        # n1 not a whole number
    assert gate(x1[:1], 1, x2, 8) > 0.1      # n1 < 2
    # the same value hidden at the same padding index of both samples: C0's diff_data
    # (diff_1 - diff_2) is 0 there; the per-sample gate still catches it
    y1 = list(x1[:9]) + [0.5]
    y2 = list(x2[:9]) + [0.5]
    assert gate(y1, 9, y2, 9) > 0.1


def test_store_checks_pass():
    for e in R.list_datasets(ROOT / "datasets"):
        ds = R.load_dataset(ROOT / "datasets", f"{e['name']}@{e['version']}")
        assert ds.n > 0 and len(ds.sha256) == 64
