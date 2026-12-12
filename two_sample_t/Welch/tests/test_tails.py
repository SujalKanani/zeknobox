"""Tails (upper / lower / two-sided): the TAILS setting, the scipy reference
per tail, the one-sided p from the two-sided p and the sign of t, C0Link's hashed sign
s_ref (float PyTorch), the hash check of s_ref, the result columns and the bash file."""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data", "PAIRS": "10,10"}
    s.update(kw)
    return R.build_config(s, ROOT)


def test_tail_settings():
    assert R.TAIL_NAMES == ("upper", "lower", "two")
    assert _cfg().tails == ("upper", "lower", "two")
    assert _cfg(TAILS="two upper").tails == ("upper", "two")      # TAIL_NAMES order
    assert _cfg(TAILS="lower lower").tails == ("lower",)           # no repeats
    with pytest.raises(R.SettingError):
        _cfg(TAILS="left")
    with pytest.raises(R.SettingError):
        _cfg(TAILS="")
    assert R.DEFAULTS["TAILS"] == "upper lower two"
    assert any("tails reported" in n for n in _cfg().notes())


@pytest.mark.parametrize("shift", [0.6, -0.6])
def test_reference_per_tail(shift):
    """Each tail against scipy ttest_ind(equal_var=False, alternative=...), for a
    positive and a negative t."""
    rng = np.random.default_rng(5)
    a, b = rng.normal(shift, 1.3, 25), rng.normal(0, 0.8, 18)
    ref = R.reference(a, b)
    t = stats.ttest_ind(a, b, equal_var=False)
    assert ref["t_signed"] == pytest.approx(t.statistic, rel=1e-12)
    assert ref["sign"] == int(np.sign(t.statistic)) == (1 if shift > 0 else -1)
    for tail, alt in (("upper", "greater"), ("lower", "less"), ("two", "two-sided")):
        want = stats.ttest_ind(a, b, equal_var=False, alternative=alt).pvalue
        assert ref["p"][tail] == pytest.approx(want, rel=1e-10), tail
    assert ref["p"]["two"] == ref["t"]["p_two_sided"]
    assert ref["p"]["upper"] + ref["p"]["lower"] == pytest.approx(1.0, abs=1e-12)
    # the same three at df = floor(v)
    df = ref["t"]["df"]
    assert ref["p_floor_df"]["upper"] == pytest.approx(stats.t.sf(t.statistic, df), rel=1e-10)
    assert ref["p_floor_df"]["lower"] == pytest.approx(stats.t.cdf(t.statistic, df), rel=1e-10)
    assert ref["p_floor_df"]["two"] == ref["t"]["p_floor_df"]
    # upper / lower from the two-sided p and the sign equal scipy's one-sided p
    pu, pl = R.one_sided_p(ref["p"]["two"], ref["sign"])
    assert pu == pytest.approx(ref["p"]["upper"], rel=1e-9)
    assert pl == pytest.approx(ref["p"]["lower"], rel=1e-9)


def test_one_sided_p_from_sign():
    p = 0.0625                                   # on the 2^-scale grid
    assert R.one_sided_p(p, 1) == (p / 2, 1 - p / 2)
    assert R.one_sided_p(p, -1) == (1 - p / 2, p / 2)
    assert R.one_sided_p(p, 0) == (0.5, 0.5)
    assert R.one_sided_p(None, 1) == (None, None)
    assert R.one_sided_p(p, None) == (None, None)
    assert R.tail_p(p, -1, "two") == p and R.tail_p(p, None, "two") == p
    assert R.tail_p(p, 1, "upper") == p / 2 and R.tail_p(p, 1, "lower") == 1 - p / 2
    # exact: p_two on a 2^-10 grid, p_two / 2 and 1 - p_two / 2 exact in float64
    q = 357 / 2 ** 10
    pu, pl = R.one_sided_p(q, -1)
    assert pu == 1 - 357 / 2 ** 11 and pl == 357 / 2 ** 11


def _link_outputs(x1, x2, n_max=16, scale=14):
    torch = pytest.importorskip("torch")
    mod = R.load_c0(n_max, n_max, 2 * n_max)
    inner = mod.MODEL_CLASS()
    link = R.C0Link(inner, n_max, n_max, x_cap=1e9, scale=scale)
    nonce = [0.25, -0.5, 0.75]
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(x1, x2, n_max, n_max, nonce, [7.0, -3.0, 5.0], [-6.0, 2.0, 4.0])]
    with torch.no_grad():
        out = link(*inp)
        t_in, k_in, _, _, _ = inner(inp[0][:, :n_max], inp[1], inp[2][:, :n_max], inp[3])
    return out, float(t_in), float(k_in)


def test_c0link_sign_of_t():
    """s_ref == sgn(mean A_1 - mean A_2) for a positive, a negative and a zero difference;
    the other outputs are those of the original C0 (|t|, df) and the gate is 0."""
    g = 2.0 ** -14
    rng = np.random.default_rng(11)
    a = list(np.round(rng.normal(31.6, 3.0, 12) / g) * g)     # values on the 2^-14 grid
    b = list(np.round(rng.normal(29.6, 3.0, 9) / g) * g)
    assert np.mean(a) > np.mean(b)
    for x1, x2, want in ((a, b, 1.0), (b, a, -1.0), (a, a, 0.0)):
        (f_ref, k_ref, gate, t, s_ref), t_in, k_in = _link_outputs(x1, x2)
        assert tuple(s_ref.shape) == (1, 1)
        assert float(s_ref) == want
        if want:
            assert want == float(np.sign(stats.ttest_ind(x1, x2, equal_var=False).statistic))
        assert float(gate) == pytest.approx(0.0, abs=1e-6)
        assert float(t) == t_in and float(f_ref[0, 0]) == t_in
        assert float(k_ref[0, 0]) == k_in
        assert f_ref[0, 1:].tolist() == [0.25, -0.5, 0.75]
    # swapping the samples flips only the sign
    (_, _, _, t1, _), _, _ = _link_outputs(a, b)
    (_, _, _, t2, _), _, _ = _link_outputs(b, a)
    assert float(t1) == pytest.approx(float(t2), rel=1e-5)


def test_c0_s_ref_is_the_last_output_and_checked():
    assert R.C0_OUTPUT_NAMES[-1] == "s_ref"
    assert R.C0_S == R.C0_IN + len(R.C0_OUTPUT_NAMES) - 1
    assert R.C0_S == R.C0_IN + 4                 # after f_ref, k_ref, gate, |t|
    h_sign = {-1: "0xm1", 0: "0x00", 1: "0xp1"}
    c0 = ["d1", "n1", "d2", "n2", "nonce", "f", "k", "0x00", "t", "0xm1"]
    assert R.sign_of(c0, h_sign) == -1
    assert R.sign_of(c0[:-1] + ["0xp1"], h_sign) == 1
    assert R.sign_of(c0[:-1] + ["0xbad"], h_sign) is None
    assert R.sign_of(c0[:-1], h_sign) is None    # an old C0 without s_ref
    c1 = ["k", "mask", "a", "0x00"]
    c2 = ["a", "f", "p"]
    links = dict(R.check_chain("t", c0, c1, c2, "0x00", h_sign))
    assert all(links.values())
    name = "C0.s_ref in {hash(-1), hash(0), hash(+1)} (sign of t)"
    assert links[name]
    bad = dict(R.check_chain("t", c0[:-1] + ["0xbad"], c1, c2, "0x00", h_sign))
    assert not bad[name]
    assert name not in dict(R.check_chain("t", c0, c1, c2, "0x00"))


def test_old_runs_are_refused():
    with pytest.raises(R.VerifyError, match="before the tails change"):
        R._require_tails({"chains": []}, "old_run")
    R._require_tails({"tails": ["two"]}, "new_run")


def test_result_columns_have_tail_and_sign():
    cols = list(R.RESULT_COLS)
    assert cols[cols.index("test") + 1] == "tail"
    for c in ("t_sign", "t_sign_scipy", "p_scipy", "p_scipy_floor_df", "p_zkp", "abs_err_p",
              "p_zkp_verified", "verified", "hashes_consistent"):
        assert c in cols, c
    assert "tail" not in R.TIMING_COLS           # timings: one row per test (shared proofs)


def test_bash_file_has_tails():
    sh = (ROOT / "t_test_welch.sh").read_text()
    assert ': "${TAILS:=two}"' in sh   # default p is two-sided
    assert "RUN_TAILS" not in sh                 # one C2 only: nothing per tail is proved
    settings = re.search(r"SETTINGS=\((.*?)\)", sh, re.S).group(1).split()
    assert "TAILS" in settings
    fwd = re.search(r"for v in PYTHON (.*?); do", sh, re.S).group(1).replace("\\", " ").split()
    assert "TAILS" in fwd
