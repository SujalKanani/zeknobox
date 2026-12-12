"""Tails (upper / lower / two-sided): the TAILS setting, the scipy reference per
tail (from the signed t), the one-sided formula from the two-sided p and the sign of t,
C0Link's hashed sign output s_ref (float PyTorch), the results columns and the bash file.
Only `two` is a proof output; upper / lower come from the verified two-sided p and C0's
verified sign (the same design as the other t-test packages)."""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]
BASH = ROOT / "t_test_one_sample.sh"


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data"}
    s.update(kw)
    return R.build_config(s, ROOT)


# ---- settings ----
def test_tail_settings():
    assert R.TAIL_NAMES == ("upper", "lower", "two")
    assert _cfg().tails == ("upper", "lower", "two")
    assert _cfg(TAILS="two upper").tails == ("upper", "two")      # TAIL_NAMES order
    assert _cfg(TAILS="lower lower").tails == ("lower",)          # no repeats
    with pytest.raises(R.SettingError):
        _cfg(TAILS="left")
    with pytest.raises(R.SettingError):
        _cfg(TAILS="")
    assert R.DEFAULTS["TAILS"] == "upper lower two"
    assert any("upper" in n and "two-sided" in n for n in _cfg().notes())


# ---- reference per tail vs scipy ----
@pytest.mark.parametrize("shift", [+0.4, -0.4])
def test_reference_per_tail(shift):
    """Positive and negative t: upper = P(T >= t), lower = P(T <= t), two = 2 P(T >= |t|),
    also against scipy's ttest_1samp(alternative=...)."""
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, 25) + shift
    ref = R.reference(x, 0.0)["t"]
    t, df = ref["t_signed"], 24
    assert np.sign(t) == np.sign(shift) and ref["sign"] == int(np.sign(shift))
    assert ref["p"]["upper"] == pytest.approx(stats.t.sf(t, df), rel=1e-12)
    assert ref["p"]["lower"] == pytest.approx(stats.t.cdf(t, df), rel=1e-12)
    assert ref["p"]["two"] == ref["p_two_sided"]
    for tail, alt in (("upper", "greater"), ("lower", "less"), ("two", "two-sided")):
        assert ref["p"][tail] == pytest.approx(
            stats.ttest_1samp(x, 0.0, alternative=alt).pvalue, rel=1e-9)
    assert ref["p"]["upper"] + ref["p"]["lower"] == pytest.approx(1.0, abs=1e-12)
    # the existing keys are unchanged
    assert ref["p_upper"] == pytest.approx(ref["p_two_sided"] / 2, rel=1e-12)


# ---- one-sided p from the two-sided p and the sign ----
def test_one_sided_formula():
    assert R.one_sided(0.25, 1) == (0.125, 0.875)
    assert R.one_sided(0.25, -1) == (0.875, 0.125)
    assert R.one_sided(0.25, 0) == (0.5, 0.5)
    with pytest.raises(ValueError):
        R.one_sided(0.25, 0.5)
    assert R.p_tail("two", 0.25, -1) == 0.25
    assert R.p_tail("upper", 0.25, -1) == 0.875 and R.p_tail("lower", 0.25, -1) == 0.125
    # equals scipy for the exact two-sided p, both signs
    for t in (2.1, -2.1, 0.3, -0.3):
        p_two = 2 * stats.t.sf(abs(t), 12)
        up, lo = R.one_sided(p_two, int(np.sign(t)))
        assert up == pytest.approx(stats.t.sf(t, 12), rel=1e-12)
        assert lo == pytest.approx(stats.t.cdf(t, 12), rel=1e-12)
    # p_two on C2's 2^-10 grid: p_two / 2 is exact
    p_two = 37 / 2 ** 10
    assert R.one_sided(p_two, 1)[0] * 2 ** 11 == 37


# ---- C0Link's sign output (float PyTorch) ----
@pytest.mark.parametrize("shift", [+0.01, -0.01])
def test_c0link_sign(shift):
    """s_ref == sign(mean - mu0) for a positive and a negative t; the other outputs equal
    the reference as before (data and mu0 on the 2^-14 grid, as in the circuit)."""
    torch = pytest.importorskip("torch")
    scale, n_max = 14, 32
    q = lambda v: round(float(v) * 2 ** scale) / 2 ** scale
    rng = np.random.default_rng(11)
    x = [q(v) for v in rng.normal(0.40, 0.03, 20)]
    mu0 = q(np.mean(x) - shift)
    ref = R.reference(x, mu0)["t"]
    assert ref["sign"] == int(np.sign(shift))
    mod = R.load_c0(n_max)
    link = R.C0Link(mod.MODEL_CLASS(), n_max, x_cap=1e9, scale=scale)
    nonce = [0.25, -0.5, 0.75]
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(x, mu0, n_max, nonce, [7.0, -3.0, 5.0])]
    with torch.no_grad():
        outs = link(*inp)
    assert len(outs) == len(R.C0_OUTPUT_NAMES) == 5 and R.C0_OUTPUT_NAMES[-1] == "s_ref"
    f_ref, k_ref, gate, t, s_ref = outs
    assert float(s_ref) == float(np.sign(shift))
    assert float(gate) == pytest.approx(0.0, abs=1e-6)
    assert float(t) == pytest.approx(ref["F"], rel=1e-3)
    assert round(float(k_ref[0, 0])) == ref["df"]
    assert f_ref[0, 1:].tolist() == nonce and k_ref[0, 1:].tolist() == nonce
    # mean exactly mu0 -> sign 0
    xs = [0.5, 0.25, 0.75, 0.5]
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(xs, 0.5, n_max, nonce, [7.0, -3.0, 5.0])]
    with torch.no_grad():
        assert float(link(*inp)[4]) == 0.0


def test_c0link_needs_scale():
    mod = R.load_c0(16)
    with pytest.raises(ValueError):
        R.C0Link(mod.MODEL_CLASS(), 16, x_cap=1e9)


def test_sign_of_and_check_chain():
    """sign_of maps C0's s_ref instance to -1 / 0 / +1 or None; check_chain adds the
    s_ref check (exact equality with fake hashes, no ezkl needed)."""
    hs = {-1: "h-1", 0: "h0", 1: "h+1"}
    c0 = ["d", "m", "n", "nonce", "f", "k", "hz", "t", "h-1"]
    assert R.C0_S == 8 and R.sign_of(c0, hs) == -1
    assert R.sign_of(c0[:-1] + ["other"], hs) is None
    assert R.sign_of(c0[:-1], hs) is None
    c1 = ["k", "x", "a", "hz"]
    c2 = ["a", "f", "p"]
    ok = dict(R.check_chain("t", c0, c1, c2, "hz", None, hs))
    assert all(ok.values()) and any("s_ref" in k for k in ok)
    bad = dict(R.check_chain("t", c0[:-1] + ["other"], c1, c2, "hz", None, hs))
    assert not all(bad.values())


# ---- result columns ----
def test_result_cols():
    cols = R.RESULT_COLS
    assert cols.index("tail") == cols.index("test") + 1
    for c in ("t_sign", "t_sign_scipy", "p_scipy", "p_zkp", "abs_err_p", "p_zkp_verified",
              "verified", "hashes_consistent"):
        assert c in cols
    assert "tail" not in R.TIMING_COLS            # timings: one row per test
    assert set(R.TAIL_MEANING) == set(R.TAIL_NAMES)


# ---- bash file ----
def test_bash_has_tails():
    text = BASH.read_text()
    assert ': "${TAILS:=upper lower two}"' in text
    fwd = re.search(r"for v in (PYTHON .*?); do", text, re.S)
    assert fwd and "TAILS" in fwd.group(1).replace("\\", " ").split()
    arr = re.search(r"^SETTINGS=\((.*?)\)", text, re.S | re.M)
    assert arr and "TAILS" in arr.group(1).split()
