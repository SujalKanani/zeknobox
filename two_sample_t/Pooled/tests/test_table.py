"""The lookup table (the original Monte Carlo method), the C1 one-hot circuit and C2."""
import numpy as np
import pytest
from scipy import stats

import circuit_c1 as c1
import circuit_c2 as c2


@pytest.fixture(scope="module")
def table():
    return c1.table_rows(12, workers=1, n_samples=20_000)


def test_seeds_equal_lab_loop():
    """The original loop: rng = default_rng(0); per df, in order, random_state =
    int(rng.integers(0, 2**31 - 1))."""
    rng = np.random.default_rng(0)
    lab = [int(rng.integers(0, 2 ** 31 - 1)) for _ in range(30)]
    assert c1.row_seeds(30, 0) == lab
    assert c1.row_seeds(10, 0) == lab[:10]           # a smaller table = the first rows


def test_row_equals_lab_code():
    """One row computed exactly as the original make_lookup_table."""
    from scipy.stats import boxcox_normmax
    rng = np.random.default_rng(0)
    for df in range(1, 4):
        rs = int(rng.integers(0, 2 ** 31 - 1))
        sim = np.abs(stats.t.rvs(df=df, size=50_000, random_state=rs)) + 1e-12
        lam = float(boxcox_normmax(sim, method="mle"))
        Y = (np.power(sim, lam) - 1.0) / lam
        assert c1.table_row(df, rs, 50_000) == (lam, float(Y.mean()), float(Y.std(ddof=1)))


def test_parallel_equals_single(table):
    assert c1.table_rows(12, workers=2, n_samples=20_000) == table


def test_p_formula_upper_is_the_t_test_p(table):
    """For large |t| the upper formula is near the t-test p and the original (lab) formula about
    twice it (df >= 5, p = 0.05)."""
    for df, lam, mu, sig in table[4:]:
        x = stats.t.isf(0.025, df)                 # two-sided p 0.05
        up = float(c1.p_model(x, lam, mu, sig, "upper"))
        lab = float(c1.p_model(x, lam, mu, sig, "lab"))
        assert up == pytest.approx(0.05, rel=0.25)
        assert lab == pytest.approx(2 * up, rel=0.05)


def test_c1_selects_the_row_and_viol_is_zero(table):
    torch = pytest.importorskip("torch")
    m = c1.LambdaLookupMask(table)
    for df in (1, 5, 12):
        k = torch.tensor([[float(df), 0.1, 0.2, 0.3]])
        a, viol = m(k, torch.tensor([c1.one_hot(df, 12)]))
        assert float(viol) == 0.0
        assert a[0, :3].tolist() == pytest.approx(list(table[df - 1][1:]), rel=1e-6)
        assert a[0, 3:].tolist() == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.parametrize("mask", ["wrong_row", "two_rows", "half"])
def test_c1_viol_catches_bad_mask(table, mask):
    torch = pytest.importorskip("torch")
    m = c1.LambdaLookupMask(table)
    o = {"wrong_row": c1.one_hot(6, 12),
         "two_rows": [a + b for a, b in zip(c1.one_hot(5, 12), c1.one_hot(6, 12))],
         "half": [0.5 * v for v in c1.one_hot(5, 12)]}[mask]
    _, viol = m(torch.tensor([[5.0, 0, 0, 0]]), torch.tensor([o]))
    assert float(viol) > 0.2


@pytest.mark.parametrize("formula", ["upper", "lab"])
def test_c2_float_equals_table_model(table, formula):
    torch = pytest.importorskip("torch")
    for df in (3, 8, 12):
        _, lam, mu, sig = table[df - 1]
        mod = c2.C2PValue(1e-3, 100.0, c2.taylor_order(abs(lam) * np.log(1000.0) + 1),
                          formula=formula)
        for p in (0.5, 0.1, 0.01):
            x = stats.t.isf(p / 2, df)
            pz = float(mod(torch.tensor([[lam, mu, sig, 0.0, 0.0, 0.0]], dtype=torch.float32),
                           torch.tensor([[x, 0.0, 0.0, 0.0]], dtype=torch.float32)))
            assert pz == pytest.approx(float(c1.p_model(x, lam, mu, sig, formula)), abs=2e-5)


# --------------------------------------------------------------------------- #
# TABLE_METHOD=tailopt (default): fitted to C2's p
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def table_opt():
    return c1.table_rows(12, workers=1, method="tailopt")


def test_tailopt_deterministic_and_parallel_equal(table_opt):
    assert c1.table_rows(12, workers=2, method="tailopt") == table_opt


def test_tailopt_accuracy_over_the_whole_range():
    """Relative error of p (P_FORMULA=upper) vs scipy's two-sided t p at p = 0.5 .. 0.001:
    below 12 % everywhere and below 5 % at p >= 0.05 for df >= 10 (the mc table: 63 %
    median at p = 0.01, 250 % at 0.001)."""
    tab = c1.table_rows(200, workers=1, method="tailopt", start=1)
    for r in c1.accuracy([tab[d - 1] for d in (1, 2, 5, 10, 34, 105, 200)], formula="upper"):
        for p in ("0.5", "0.2", "0.1", "0.05", "0.01", "0.001"):
            assert r[f"rel_err_{p}"] < 0.12, (r["df"], p, r[f"rel_err_{p}"])
        if r["df"] >= 10:
            for p in ("0.2", "0.1", "0.05"):
                assert r[f"rel_err_{p}"] < 0.05, (r["df"], p)


def test_tailopt_needs_the_upper_formula():
    import run_setup_pro as R
    with pytest.raises(R.SettingError):
        R.build_config({"TABLE_METHOD": "tailopt", "P_FORMULA": "lab"}, ".")
    R.build_config({"TABLE_METHOD": "mc", "P_FORMULA": "lab"}, ".")


# --------------------------------------------------------------------------- #
# TABLE_METHOD=lab (default here): the original make_lookup_table, with P_FORMULA=lab
# --------------------------------------------------------------------------- #
def test_lab_row_close_to_the_quantile_grid_fit():
    """TABLE_METHOD=lab now starts from Monte Carlo draws; the original start was a
    quantile grid of |T|. Both are refitted by the same Nelder-Mead at the same tail
    points, so the rows agree closely (the start only changes where Nelder-Mead stops)."""
    from scipy.optimize import minimize
    from scipy.special import erf
    from scipy.stats import boxcox_normmax
    ev = np.unique(np.concatenate([np.linspace(0.501, 0.80, 20), np.linspace(0.80, 0.95, 20),
                                   np.linspace(0.95, 0.999, 30), np.linspace(0.999, 0.9999, 10)]))
    true_ps = 2.0 * (1.0 - ev)
    for df in (3, 31, 98):
        n_pts = 500_000 if df <= 30 else 100_000
        quants = np.abs(stats.t.ppf(np.linspace(0.0005, 0.9995, n_pts), df=df)) + 1e-12
        lam0 = float(boxcox_normmax(quants, method="mle"))
        Y0 = (np.power(quants, lam0) - 1.0) / lam0
        t_eval = np.abs(stats.t.ppf(ev, df=df))

        def loss(params):
            lam_s, mu_s, sig_s = params
            if sig_s <= 0:
                return 1e9
            y = (np.power(np.maximum(t_eval, 1e-12), lam_s) - 1.0) / lam_s
            z = (y - mu_s) / sig_s
            p_hat = np.clip(1.0 - np.abs(erf(z / np.sqrt(2))), 1e-12, 1.0)
            return np.mean((np.log(p_hat) - np.log(true_ps)) ** 2)

        res = minimize(loss, x0=[lam0, float(Y0.mean()), float(Y0.std(ddof=1))],
                       method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 100_000})
        assert np.allclose(c1.table_row_lab(df), res.x, rtol=1e-3, atol=1e-3), df


def test_lab_table_parallel_and_accuracy_at_your_df():
    """Same rows on 2 processes; at df = 98..198 (the original pairs 50..100) the lab table's p
    (lab formula) is within 3 % of scipy at p = 0.5 .. 0.001."""
    assert (c1.table_rows(108, workers=2, method="lab", start=98)
            == c1.table_rows(108, workers=1, method="lab", start=98))
    tab = [(d,) + c1.table_row_lab(d) for d in (98, 118, 138, 158, 178, 198)]
    for r in c1.accuracy(tab, formula="lab"):
        for p in ("0.5", "0.2", "0.1", "0.05", "0.01", "0.001"):
            assert r[f"rel_err_{p}"] < 0.03, (r["df"], p, r[f"rel_err_{p}"])


def test_formula_must_match_the_table():
    import run_setup_pro as R
    for tm, pf in (("lab", "upper"), ("tailopt", "lab")):
        with pytest.raises(R.SettingError):
            R.build_config({"TABLE_METHOD": tm, "P_FORMULA": pf}, ".")
    assert R.build_config({"TABLE_METHOD": "lab"}, ".").p_formula == "lab"
    assert R.build_config({"TABLE_METHOD": "tailopt"}, ".").p_formula == "upper"
