"""The original implementation's C0 code is unchanged in this package.

The original files are not included in this repository. Before they were removed:
- the syntax tree (ast.dump: comments and layout ignored) of every top-level class and
  function that the original C0 file and this package's C0 file share was hashed (sha256) into
  lab_c0_fingerprint.json, with the original file's own sha256;
- the original Monte Carlo table (circuit_c1.py, make_lookup_table, seed 0) was run
  for df 1..8 and its rows (float32, as the original saved them) were stored there too.
This test checks that the package C0 still has exactly those syntax trees and that the
package's mc table (circuit_c1.table_row with row_seeds) still gives the original rows."""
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


def test_table_method_gives_the_lab_rows():
    pytest.importorskip("scipy")
    import circuit_c1 as c1
    seeds = c1.row_seeds(len(FP["lab_table"]["rows"]), 0)
    for df, lab in FP["lab_table"]["rows"].items():
        mine = np.array(c1.table_row(int(df), seeds[int(df) - 1]), dtype=float)
        assert np.allclose(mine, lab, rtol=2e-7, atol=0), df     # float32 rounding only
