"""The reference (run_setup_pro.reference) against scipy and the original create_cohort +
t_stat_local, the C0 circuit (PyTorch, float) against the reference, its gate, and the
shipped dataset store."""
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "examples" / "raw" / "processed_data.csv"


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data", "SIZES": "10 50 100", "A_LEVEL": "MCI",
         "MU0": "mean:MCI_to_Dementia"}
    s.update(kw)
    return R.build_config(s, ROOT)


def _ds():
    return R.load_dataset(ROOT / "datasets", "processed_data")


def test_dataset_groups():
    ds = _ds()
    assert list(ds.groups) == ["MCI", "MCI_to_Dementia"]
    assert (len(ds.groups["MCI"]), len(ds.groups["MCI_to_Dementia"])) == (420, 168)
    cfg = R.build_config({"DATASET_NAME": "processed_data"}, ROOT)    # "" = natural order
    assert (R.sample_group(ds, cfg), R.mu0_group(ds, cfg)) == ("MCI", "MCI_to_Dementia")


def test_reference_matches_scipy():
    x = np.array(_ds().groups["MCI"][:30])
    ref = R.reference(x, 0.35)["t"]
    st = stats.ttest_1samp(x, 0.35)
    assert ref["t_signed"] == pytest.approx(st.statistic, rel=1e-12)
    assert ref["F"] == pytest.approx(abs(st.statistic), rel=1e-12)
    assert ref["df"] == 29
    assert ref["p_two_sided"] == pytest.approx(st.pvalue, rel=1e-10)
    assert ref["p_upper"] == pytest.approx(st.pvalue / 2, rel=1e-10)


def test_tests_equal_lab_create_cohort():
    """The original create_cohort (np.random.seed(110), then pandas sample(n) of each group from that one stream, x 100),
    mu0 = mean of the MCI_to_Dementia draw, t_stat_local and p_scipy."""
    pd = pytest.importorskip("pandas")
    data = pd.read_csv(RAW, index_col="RID")
    cfg = _cfg()
    tests = R.tests_of(_ds(), cfg)
    assert [t for t, _, _ in tests] == ["n10", "n50", "n100"]
    for (_, x, mu0), n in zip(tests, (10, 50, 100)):
        np.random.seed(110)                  # reference create_cohort: ONE stream
        g1 = data.loc[data.DIAGNOSIS == "MCI", "Hipp_to_ICV"].sample(
            n=n).to_numpy(dtype=float) * 100
        g2 = data.loc[data.DIAGNOSIS == "MCI_to_Dementia", "Hipp_to_ICV"].sample(
            n=n).to_numpy(dtype=float) * 100
        assert np.allclose(x, g1, rtol=1e-14)
        assert mu0 == pytest.approx(g2.mean(), abs=2.0 ** -(cfg.scale + 1))   # on the grid
        assert mu0 * 2 ** cfg.scale == round(mu0 * 2 ** cfg.scale)
        se = math.sqrt(np.sum((g1 - g1.mean()) ** 2) / (n - 1) / n)
        t_lab = abs((g1.mean() - g2.mean()) / (se + 1e-12))
        assert R.reference(x, g2.mean())["t"]["F"] == pytest.approx(t_lab, rel=1e-9)
        p_lab = 2.0 * (1.0 - stats.t.cdf(t_lab, n - 1))
        assert R.reference(x, g2.mean())["t"]["p_two_sided"] == pytest.approx(
            p_lab, rel=1e-6, abs=1e-12)


def test_numeric_mu0():
    tests = R.tests_of(_ds(), _cfg(MU0="0.4", SIZES="10"))
    c = _cfg(MU0="0.4", SIZES="10")             # MU0 is held on C0's 2^-SCALE_C0 grid (rule 6)
    assert tests[0][2] == round(0.4 * 2 ** c.scale) / 2 ** c.scale
    assert tests[0][2] == pytest.approx(0.4, abs=2.0 ** -(c.scale + 1))
    # the scipy reference uses the exact mu0 (original convention), C0 the grid value
    assert R.mu0_exact(_ds(), c, 10) == 0.4


@pytest.mark.parametrize("n", [2, 10, 64])
def test_c0_circuit_float_equals_reference(n):
    """The original C0 math (float PyTorch, inside C0Link) gives the reference |t| and df; the
    gate is 0; f_ref and k_ref carry the nonce."""
    torch = pytest.importorskip("torch")
    x = _ds().groups["MCI"][:n]
    mu0 = 0.3875
    ref = R.reference(x, mu0)["t"]
    mod = R.load_c0(64)
    link = R.C0Link(mod.MODEL_CLASS(), 64, x_cap=1e9, scale=14)
    nonce = [0.25, -0.5, 0.75]
    inp = [torch.tensor([v], dtype=torch.float32) for v in R.c0_input(x, mu0, 64, nonce, [7.0, -3.0, 5.0])]
    with torch.no_grad():
        f_ref, k_ref, gate, t, _s_ref = link(*inp)
    assert float(gate) == pytest.approx(0.0, abs=1e-6)
    assert float(t) == pytest.approx(ref["F"], rel=1e-3)
    assert f_ref[0, 1:].tolist() == nonce
    assert round(float(k_ref[0, 0])) == ref["df"]
    assert k_ref[0, 1:].tolist() == nonce


def test_c0_gate_catches_padding_and_bad_n():
    torch = pytest.importorskip("torch")
    x = _ds().groups["MCI"][:10]
    mod = R.load_c0(16)
    link = R.C0Link(mod.MODEL_CLASS(), 16, x_cap=1e9, scale=14)

    def gate(vals, n):
        d, m, _, nn_ = R.c0_input(vals, 0.38, 16, [0.1, 0.2, 0.3], [7.0, -3.0, 5.0])
        inp = [torch.tensor([v], dtype=torch.float32) for v in (d, m, [float(n)], nn_)]
        with torch.no_grad():
            return float(link(*inp)[2])

    assert gate(x, 10) == pytest.approx(0.0, abs=1e-6)
    assert gate(x, 9) > 0.1          # a value hidden in the padding
    assert gate(x, 9.5) > 0.1        # n not a whole number
    assert gate(x[:1], 1) > 0.1      # n < 2


def test_store_checks_pass():
    for e in R.list_datasets(ROOT / "datasets"):
        ds = R.load_dataset(ROOT / "datasets", f"{e['name']}@{e['version']}")
        assert ds.n > 0 and len(ds.sha256) == 64
