"""The original implementation's C0 code is unchanged in this package.

The original files are not shipped. Before they were removed:
- the syntax tree (ast.dump: comments and layout ignored) of every top-level class and
  function that the original C0 file and this package's C0 file share was hashed (sha256) into
  lab_c0_fingerprint.json, with the original file's own sha256;
- the original table method (circuit_c1.py, make_unique_tuple_keys_values) was run for
  df 1..8 and its rows (float32, as the original saved them) were stored there too.
This test checks that the package C0 still has exactly those syntax trees, and that the
package's Monte Carlo table (circuit_c1.table_row) stays close to the original rows."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FP = json.loads((Path(__file__).parent / "lab_c0_fingerprint.json").read_text())


def _nodes(path):
    tree = ast.parse(Path(path).read_text())
    return {n.name: hashlib.sha256(ast.dump(n).encode()).hexdigest() for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))}


@pytest.mark.parametrize("pkg_file", sorted(FP["files"]))
def test_c0_matches_lab_fingerprint(pkg_file):
    want = FP["files"][pkg_file]["nodes"]
    have = _nodes(ROOT / pkg_file)
    assert want, "no shared class or function was recorded"
    assert {k: have.get(k) for k in want} == want


def test_monte_carlo_table_is_close_to_the_lab_rows():
    """The table is now Monte Carlo start + tail refit (no whole-distribution quantile
    grid). The refit fixes the optimum, so the rows stay close to the original rows."""
    pytest.importorskip("scipy")
    import circuit_c1 as c1
    for df, lab in FP["lab_table"]["rows"].items():
        mine = np.array(c1.table_row(int(df)), dtype=float)
        assert np.allclose(mine, lab, rtol=1e-3, atol=1e-3), (df, mine, lab)


def test_monte_carlo_table_is_reproducible():
    pytest.importorskip("scipy")
    import circuit_c1 as c1
    assert c1.table_row(5, n_mc=20_000, seed=1) == c1.table_row(5, n_mc=20_000, seed=1)
