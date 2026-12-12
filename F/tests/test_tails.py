"""Tails (upper / lower / two-sided): settings, the scipy reference per tail, C2 per tail
(float PyTorch) against its float64 formula, one C2 artifact per tail, the bash file."""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import circuit_c1 as c1
import circuit_c2 as c2
import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**kw):
    s = {"DATASET_NAME": "processed_data", "PAIRS": "10,10"}
    s.update(kw)
    return R.build_config(s, ROOT)


def test_tail_settings():
    cfg = _cfg()
    assert cfg.tails == ("upper", "lower", "two") and cfg.run_tails == cfg.tails
    cfg = _cfg(TAILS="two upper", RUN_TAILS="two")
    assert cfg.tails == ("upper", "two") and cfg.run_tails == ("two",)
    with pytest.raises(R.SettingError):
        _cfg(TAILS="left")
    with pytest.raises(R.SettingError):
        _cfg(TAILS="")


def test_reference_per_tail():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1.3, 25), rng.normal(0, 1.0, 18)
    ref = R.reference(a, b)["F"]
    F, d1, d2 = ref["F"], 24, 17
    assert ref["p"]["upper"] == pytest.approx(stats.f.sf(F, d1, d2), rel=1e-12)
    assert ref["p"]["lower"] == pytest.approx(stats.f.cdf(F, d1, d2), rel=1e-12)
    assert ref["p"]["two"] == pytest.approx(
        2 * min(stats.f.sf(F, d1, d2), stats.f.cdf(F, d1, d2)), rel=1e-12)
    assert ref["p"]["two"] == ref["p_two_sided"]


@pytest.mark.parametrize("tail", c2.TAILS)
def test_c2_float_per_tail(tail):
    """C2 of each tail (float PyTorch) == its float64 formula p_float; lower = the swapped
    cell's upper tail at 1/x; upper + lower ~ 1; two = min(1, 2 min(upper, lower));
    each tail within 3 % of scipy at its 5 % point."""
    torch = pytest.importorskip("torch")
    tab = c1.table_cells([(9, 9), (30, 20), (20, 30)], workers=1)
    t = {(int(r[0]), int(r[1])): list(r[2:]) for r in tab}
    for (d1, d2), row in t.items():
        lms = row + t[(d2, d1)]
        mod = c2.C2PValue(1 / 64, 64.0, c2.taylor_order(0.5 * np.log(64.0) + 1), tail=tail)
        for x in (stats.f.isf(0.05, d1, d2), stats.f.ppf(0.05, d1, d2), 1.0):
            p = float(mod(torch.tensor([lms + [0.0, 0.0, 0.0]], dtype=torch.float32),
                          torch.tensor([[x, 0.0, 0.0, 0.0]], dtype=torch.float32)))
            assert p == pytest.approx(c2.p_float(x, lms, tail), abs=2e-5)
            up, lo = (c2.p_float(x, lms, s) for s in ("upper", "lower"))
            assert up + lo == pytest.approx(1.0, abs=0.05)   # two fits near the median
            assert c2.p_float(x, lms, "two") == pytest.approx(min(1.0, 2 * min(up, lo)), abs=1e-12)
        assert c2.p_float(stats.f.isf(0.05, d1, d2), lms, "upper") == pytest.approx(0.05, rel=0.03)
        assert c2.p_float(stats.f.ppf(0.05, d1, d2), lms, "lower") == pytest.approx(0.05, rel=0.03)


def test_c2_rejects_unknown_tail():
    with pytest.raises(ValueError):
        c2.C2PValue(1 / 64, 64.0, 4, tail="left")


def test_plan_has_one_c2_per_tail():
    cfg = _cfg(TAILS="upper two")
    info = {"lam": [-1.0, 1.0], "mu": [0.0, 1.0], "sigma": [0.1, 1.0], "table_sha256": "x"}
    p = R.plan(cfg, info)
    assert sorted(p) == ["C0", "C1", "C2_two", "C2_upper"]
    assert p["C2_upper"].name.startswith("pvalue_upper_")
    assert p["C2_two"].name.startswith("pvalue_two_sided_")
    assert p["C2_upper"].name.split("__")[-1] != p["C2_two"].name.split("__")[-1]
    assert sorted(R.plan(cfg, info, ["lower"])) == ["C0", "C1", "C2_lower"]


def test_result_columns_have_tail():
    for col in ("tail", "p_scipy", "p_table_float", "p_zkp", "abs_err_p", "abs_err_p_circuit"):
        assert col in R.RESULT_COLS
    assert "tail" in R.TIMING_COLS


def test_bash_file_has_tails():
    sh = (ROOT / "f_test.sh").read_text()
    assert ': "${TAILS:=upper lower two}"' in sh
    assert ': "${RUN_TAILS:=' in sh                 # default (two) or empty
    settings = re.search(r"SETTINGS=\((.*?)\)", sh, re.S).group(1).split()
    assert "TAILS" in settings and "RUN_TAILS" in settings
    fwd = re.search(r"for v in PYTHON (.*?); do", sh, re.S).group(1).replace("\\", " ").split()
    assert "TAILS" in fwd and "RUN_TAILS" in fwd
