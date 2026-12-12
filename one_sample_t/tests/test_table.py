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
    """One row computed exactly as the original make_unique_tuple_keys_values."""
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
    """For large |t| the upper formula is near the t-test p and the `lab` formula about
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
