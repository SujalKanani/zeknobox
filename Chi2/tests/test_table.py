"""The lookup table (the original method), the C1 one-hot circuit and C2 in float."""
import numpy as np
import pytest
from scipy import stats

import circuit_c1 as c1
import circuit_c2 as c2


@pytest.fixture(scope="module")
def table():
    return c1.table_rows(12, workers=1)


def test_table_is_deterministic_and_parallel_equal(table):
    assert c1.table_rows(12, workers=1) == table
    assert c1.table_rows(12, workers=2) == table          # spawn pool: same numbers


def test_table_accuracy(table):
    """Two-sided p of the table vs scipy at upper-tail p 0.1 and 0.05: within a few %
    (df >= 3); df 1-2 are the worst rows of a Box-Cox normal approximation."""
    for r in c1.accuracy(table):
        if r["df"] >= 3:
            assert r["rel_err_0.1"] < 0.05 and r["rel_err_0.05"] < 0.05, r


def test_c1_selects_the_row_and_viol_is_zero(table):
    torch = pytest.importorskip("torch")
    m = c1.LambdaLookupMask(table)
    for df in (1, 5, 12):
        k = torch.tensor([[float(df), 0.1, 0.2, 0.3]])
        o = torch.tensor([c1.one_hot(df, 12)])
        a, viol = m(k, o)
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


def test_c2_float_equals_table_model(table):
    torch = pytest.importorskip("torch")
    for df in (3, 8, 12):
        _, lam, mu, sig = table[df - 1]
        mod = c2.C2PValue(0.01, 200.0, c2.taylor_order(abs(lam) * np.log(200.0) + 1))
        for pu in (0.5, 0.1, 0.01):
            x = stats.chi2.isf(pu, df)
            p = float(mod(torch.tensor([[lam, mu, sig, 0.0, 0.0, 0.0]], dtype=torch.float32),
                          torch.tensor([[x, 0.0, 0.0, 0.0]], dtype=torch.float32)))
            assert p == pytest.approx(float(c1.p_two_sided(x, lam, mu, sig)), abs=2e-5)
