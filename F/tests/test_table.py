"""The lookup table (the original method), the C1 one-hot circuit and C2 in float."""
import numpy as np
import pytest
from scipy import stats

import circuit_c1 as c1
import circuit_c2 as c2

N1, N2 = 4, 4          # square: every cell's swapped cell is in the table


@pytest.fixture(scope="module")
def table():
    return np.asarray(c1.table_cells(c1.all_cells(N1, N2), workers=1))


def test_table_order_and_parallel_equal(table):
    assert [tuple(map(int, r[:2])) for r in table] == c1.all_cells(N1, N2)   # df1 outer
    cells = [(2, 3), (4, 1), (1, 2)] * 3                      # >= 8 cells: uses the pool
    for r in c1.table_cells(cells, workers=2):
        k = (int(r[0]) - 1) * N2 + int(r[1]) - 1
        assert tuple(r) == tuple(table[k])                   # spawn pool: same numbers


def test_table_accuracy_upper_tail():
    """Two-sided p of the table vs scipy at upper-tail p 0.1 and 0.05 (the tail the table
    was fitted to): within 5 % for df1, df2 >= 5 off the small diagonal."""
    tab = c1.table_cells([(5, 8), (10, 20), (30, 25), (30, 30)], workers=1)
    for r in c1.accuracy(tab):
        assert r["rel_err_0.1"] < 0.05 and r["rel_err_0.05"] < 0.05, r


def test_diagonal_is_fitted():
    """README, table problem 1: on the diagonal df1 = df2 the method keeps lambda ~ 0 and
    mu ~ 0. At (5, 5) the two-sided p is off by ~28 % at p 0.1 and ~38 % at 0.05. This
    test records the known problem; it fails if the table method is ever fixed."""
    # fixed: a cell stuck at lambda ~ 0 is fitted again (circuit_c1.STUCK_LAM) and the
    # two-sided p uses the swapped cell for the lower tail (both sides within 2 %)
    (r,) = c1.accuracy(c1.table_cells([(5, 5)], workers=1))
    assert abs(r["lam"]) > 0.05, r
    for k in ("rel_err_0.1", "rel_err_0.05", "rel_err_0.01", "rel_err_lower_0.05",
              "rel_err_lower_0.01"):
        assert r[k] < 0.02, (k, r)


def test_lower_tail_off_diagonal_from_swapped_cell():
    tab = c1.table_cells([(10, 20), (20, 10)], workers=1)
    for r in c1.accuracy(tab):
        assert r["rel_err_lower_0.05"] < 0.02 and r["rel_err_lower_0.01"] < 0.03, r


def test_c1_selects_the_row_and_viol_is_zero(table):
    torch = pytest.importorskip("torch")
    m = c1.FLambdaLookupMask(table, N1, N2)
    for d1, d2 in [(1, 1), (3, 2), (4, 3)]:
        k = torch.tensor([[float(d1), float(d2), 0.1, 0.2, 0.3]])
        a, viol = m(k, torch.tensor([c1.one_hot(d1, N1)]), torch.tensor([c1.one_hot(d2, N2)]))
        assert float(viol) == 0.0
        row = table[(d1 - 1) * N2 + d2 - 1]
        sw = table[(d2 - 1) * N2 + d1 - 1]                     # swapped cell (d2, d1)
        assert a[0, :3].tolist() == pytest.approx(list(row[2:]), rel=1e-6)
        assert a[0, 3:6].tolist() == pytest.approx(list(sw[2:]), rel=1e-6)
        assert a[0, 6:].tolist() == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.parametrize("bad", ["wrong_df1", "wrong_df2", "two_rows", "half"])
def test_c1_viol_catches_bad_masks(table, bad):
    torch = pytest.importorskip("torch")
    m = c1.FLambdaLookupMask(table, N1, N2)
    o1, o2 = c1.one_hot(3, N1), c1.one_hot(2, N2)
    if bad == "wrong_df1":
        o1 = c1.one_hot(4, N1)
    elif bad == "wrong_df2":
        o2 = c1.one_hot(1, N2)
    elif bad == "two_rows":
        o1 = [a + b for a, b in zip(c1.one_hot(2, N1), c1.one_hot(4, N1))]
    else:
        o2 = [0.5 * v for v in o2]
    _, viol = m(torch.tensor([[3.0, 2.0, 0, 0, 0]]), torch.tensor([o1]), torch.tensor([o2]))
    assert float(viol) > 0.2


def test_c2_float_equals_table_model():
    torch = pytest.importorskip("torch")
    tab = c1.table_cells([(9, 9), (30, 20), (20, 30), (49, 49)], workers=1)
    t = {(int(r[0]), int(r[1])): list(r[2:]) for r in tab}
    for (d1, d2), row in t.items():
        sw = t[(d2, d1)]
        mod = c2.C2PValue(1 / 64, 64.0, c2.taylor_order(0.5 * np.log(64.0) + 1))
        for x in (stats.f.isf(0.05, d1, d2), stats.f.ppf(0.05, d1, d2), 1.0):
            p = float(mod(torch.tensor([row + sw + [0.0, 0.0, 0.0]], dtype=torch.float32),
                          torch.tensor([[x, 0.0, 0.0, 0.0]], dtype=torch.float32)))
            assert p == pytest.approx(float(c1.p_swap(x, row, sw)), abs=2e-5)
