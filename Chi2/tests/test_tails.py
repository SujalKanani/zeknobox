"""Tails (upper / lower / two-sided): settings, the scipy reference per tail, C2 per tail
(float PyTorch) against its float64 formula, the lower-tail table accuracy, one C2
artifact per tail, the bash file."""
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
    s = {"DATASET_NAME": "processed_data", "SIZES": "10"}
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


@pytest.mark.parametrize("sd", [0.05, 0.1])        # chi2 below and above df (sigma0^2 5e-3)
def test_reference_per_tail(sd):
    x = np.random.default_rng(5).normal(0.4, sd, 30)
    ref = R.reference(x, 5e-3)["chi2"]
    st, df = ref["F"], 29
    assert ref["p"]["upper"] == pytest.approx(stats.chi2.sf(st, df), rel=1e-12)
    assert ref["p"]["lower"] == pytest.approx(stats.chi2.cdf(st, df), rel=1e-12)
    assert ref["p"]["two"] == pytest.approx(
        2 * min(stats.chi2.sf(st, df), stats.chi2.cdf(st, df)), rel=1e-12)
    assert ref["p"]["two"] == ref["p_two_sided"]


@pytest.mark.parametrize("tail", c2.TAILS)
def test_c2_float_per_tail(tail):
    """C2 of each tail (float PyTorch) == its float64 formula p_float; the tails add up."""
    torch = pytest.importorskip("torch")
    table = c1.table_rows(12, workers=1)
    for df, lam, mu, sig in table[2::4]:
        mod = c2.C2PValue(0.01, 200.0, c2.taylor_order(abs(lam) * np.log(200.0) + 1),
                          tail=tail)
        for x in (stats.chi2.isf(0.05, df), stats.chi2.ppf(0.05, df), float(df)):
            p = float(mod(torch.tensor([[lam, mu, sig, 0.0, 0.0, 0.0]], dtype=torch.float32),
                          torch.tensor([[x, 0.0, 0.0, 0.0]], dtype=torch.float32)))
            assert p == pytest.approx(c2.p_float(x, lam, mu, sig, tail), abs=2e-5)
            up, lo = (c2.p_float(x, lam, mu, sig, t) for t in ("upper", "lower"))
            assert up + lo == pytest.approx(1.0, abs=1e-12)
            assert c2.p_float(x, lam, mu, sig, "two") == pytest.approx(2 * min(up, lo), abs=1e-12)
        # the upper-tail table p at the upper 5 % point is close to 0.05 (fitted there)
        assert c2.p_float(stats.chi2.isf(0.05, df), lam, mu, sig, "upper") == \
            pytest.approx(0.05, rel=0.1)


def test_c2_rejects_unknown_tail():
    with pytest.raises(ValueError):
        c2.C2PValue(0.01, 200.0, 4, tail="left")


def test_lower_tail_accuracy_columns():
    table = np.asarray(c1.table_rows(12, workers=1))
    rows = R._add_lower_accuracy(table, [{"df": str(d)} for d in (3, 12)])
    for r in rows:
        df = int(r["df"])
        _, lam, mu, sig = table[df - 1]
        x = stats.chi2.ppf(0.05, df)
        assert r["p_lower_0.05_table"] == pytest.approx(c2.p_float(x, lam, mu, sig, "lower"))
        assert r["rel_err_lower_0.05"] == pytest.approx(abs(r["p_lower_0.05_table"] - 0.05) / 0.05)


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
    sh = (ROOT / "chi2_variance.sh").read_text()
    assert ': "${TAILS:=upper lower two}"' in sh
    assert ': "${RUN_TAILS:=two}"' in sh   # default p is two-sided
    settings = re.search(r"SETTINGS=\((.*?)\)", sh, re.S).group(1).split()
    assert "TAILS" in settings and "RUN_TAILS" in settings
    fwd = re.search(r"for v in PYTHON (.*?); do", sh, re.S).group(1).replace("\\", " ").split()
    assert "TAILS" in fwd and "RUN_TAILS" in fwd
