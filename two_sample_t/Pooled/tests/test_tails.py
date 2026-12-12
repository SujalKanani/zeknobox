"""Tails (upper / lower / two-sided): the TAILS setting, the scipy reference per tail, the
one-sided p from the two-sided p and the sign of t, C0Link's s_ref (float PyTorch), the
result columns and the bash file."""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data", "PAIRS": "70,70"}
    s.update(kw)
    return R.build_config(s, ROOT)


def test_tail_settings():
    assert R.TAIL_NAMES == ("upper", "lower", "two")
    assert R.DEFAULTS["TAILS"] == "upper lower two"
    assert _cfg().tails == ("upper", "lower", "two")
    assert _cfg(TAILS="two upper two").tails == ("upper", "two")    # order, no repeats
    assert _cfg(TAILS="lower").tails == ("lower",)
    for bad in ("left", "", "upper greater"):
        with pytest.raises(R.SettingError):
            _cfg(TAILS=bad)
    assert any("tails reported" in n for n in _cfg().notes())


@pytest.mark.parametrize("shift", [0.8, -0.8])
def test_reference_per_tail(shift):
    """Per tail == scipy ttest_ind(equal_var=True, alternative=...), positive and
    negative t; the old keys are kept."""
    rng = np.random.default_rng(5)
    a, b = rng.normal(shift, 1.0, 23), rng.normal(0.0, 1.0, 17)
    ref = R.reference(a, b)
    alt = {"upper": "greater", "lower": "less", "two": "two-sided"}
    for tail, al in alt.items():
        want = stats.ttest_ind(a, b, equal_var=True, alternative=al).pvalue
        assert ref["p"][tail] == pytest.approx(want, rel=1e-12)
    res = stats.ttest_ind(a, b, equal_var=True)
    assert ref["t_signed"] == pytest.approx(res.statistic, rel=1e-12)
    assert ref["sign"] == int(np.sign(a.mean() - b.mean())) == int(np.sign(res.statistic))
    assert ref["sign"] == (1 if shift > 0 else -1)
    assert ref["p"]["two"] == ref["t"]["p_two_sided"]
    assert ref["p"]["upper"] + ref["p"]["lower"] == pytest.approx(1.0, abs=1e-12)
    for k in ("F", "t_signed", "df", "p_two_sided", "p_upper"):     # old keys kept
        assert k in ref["t"]
    # the one-sided p derived from the two-sided p and the sign == scipy's
    pu, pl = R.one_sided(ref["p"]["two"], ref["sign"])
    assert pu == pytest.approx(ref["p"]["upper"], rel=1e-10)
    assert pl == pytest.approx(ref["p"]["lower"], rel=1e-10)


def test_one_sided_from_sign():
    assert R.one_sided(0.25, 1) == (0.125, 0.875)
    assert R.one_sided(0.25, -1) == (0.875, 0.125)
    assert R.one_sided(0.25, 0) == (0.5, 0.5)
    assert R.one_sided(None, 1) == (None, None)
    assert R.one_sided(0.25, None) == (None, None)
    assert R.tail_p(0.25, 1, "two") == 0.25
    assert R.tail_p(0.25, 1, "upper") == 0.125
    assert R.tail_p(0.25, 1, "lower") == 0.875
    assert R.tail_p(0.25, -1, "upper") == 0.875
    assert R.tail_p(0.25, None, "upper") is None
    # exact on the 2^-10 grid (C2's p): no rounding added
    p = 357 / 2 ** 10
    assert R.one_sided(p, -1)[0] == 1 - 357 / 2 ** 11


def test_sign_of_instances():
    hs = {1: "0xa", 0: "0xb", -1: "0xc"}
    inst = ["0x0"] * R.C0_S + ["0xc"]
    assert R.sign_of(inst, hs) == -1
    assert R.sign_of(inst[:-1] + ["0xd"], hs) is None
    assert R.sign_of(inst[:-1], hs) is None              # an old C0 without s_ref
    assert R.C0_S == R.C0_IN + 4 == len(R.C0_OUTPUT_NAMES) - 1 + R.C0_IN
    assert R.C0_OUTPUT_NAMES[-1] == "s_ref"


def _grid(v):
    return [round(float(x) * 2 ** 6) / 2 ** 6 for x in v]    # on the 2^-14 grid too


@pytest.mark.parametrize("shift,want", [(15.0, 1), (-15.0, -1), (0.0, 0)])
def test_c0link_sign(shift, want):
    """C0Link float forward: s_ref == sgn(mean A_1 - mean A_2) (0 for the same sample);
    the other outputs are those of the original C0 (|t|, df), gate 0, nonce in f_ref / k_ref."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    x1 = _grid(rng.normal(500.0 + shift, 5.0, 20))
    x2 = list(x1) if shift == 0 else _grid(rng.normal(500.0, 5.0, 14))
    mod = R.load_c0(32, 32, 64)
    link = R.C0Link(mod.MODEL_CLASS(), 32, 32, x_cap=1e9, scale=14)
    nonce = [0.25, -0.5, 0.75]
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(x1, x2, 32, 32, nonce, [7.0, -3.0, 5.0], [-6.0, 2.0, 4.0])]
    with torch.no_grad():
        out = link(*inp)
        assert len(out) == len(R.C0_OUTPUT_NAMES) == 5
        f_ref, k_ref, gate, t, s_ref = out
        t_in, k_in, _, _, _ = mod.MODEL_CLASS()(inp[0][:, :32], inp[1], inp[2][:, :32], inp[3])
    assert float(s_ref) == want
    assert want == (int(np.sign(np.mean(x1) - np.mean(x2))) if shift else 0)
    assert float(gate) == pytest.approx(0.0, abs=1e-6)
    assert float(t) == float(t_in)
    assert float(f_ref[0, 0]) == float(t_in)
    assert f_ref[0, 1:].tolist() == nonce and k_ref[0, 1:].tolist() == nonce
    assert float(k_ref[0, 0]) == float(k_in) == len(x1) + len(x2) - 2
    if shift:
        ref = R.reference(x1, x2)
        assert ref["sign"] == want
        assert float(t) == pytest.approx(ref["t"]["F"], rel=1e-4)


def test_result_columns_have_tail():
    cols = R.RESULT_COLS
    for c in ("tail", "t_sign", "p_scipy", "p_zkp", "abs_err_p", "p_zkp_verified",
              "verified", "hashes_consistent", "p_upper_scipy"):
        assert c in cols
    assert cols.index("tail") == cols.index("test") + 1
    assert "tail" not in R.TIMING_COLS              # one timings row per test


def test_bash_file_has_tails():
    sh = (ROOT / "t_test_pooled.sh").read_text()
    assert ': "${TAILS:=upper lower two}"' in sh
    settings = re.search(r"SETTINGS=\((.*?)\)", sh, re.S).group(1).split()
    assert "TAILS" in settings
    fwd = re.search(r"for v in PYTHON (.*?); do", sh, re.S).group(1).replace("\\", " ").split()
    assert "TAILS" in fwd
    assert "RUN_TAILS" not in settings and "RUN_TAILS" not in fwd
