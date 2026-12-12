"""commit's data hash (felt_hash) must equal the hash C0 publishes. ezkl reads inputs as
float32, so a value whose float64 lands within ~1e-7 of a half grid step rounds the other
way in the witness. Example from a Welch test run (30.5357657999989 at scale 12:
float64 x 4096 = 125074.497 -> 125074, float32 -> 125074.5 -> 125075)."""
import numpy as np
import pytest

import run_setup_pro as R

ez = pytest.importorskip("ezkl")


def test_felt_hash_uses_the_float32_value_like_the_witness():
    v = 30.5357657999989
    f32 = ez.poseidon_hash([ez.float_to_felt(float(np.float32(v)), 12)])[0].lower()
    f64 = ez.poseidon_hash([ez.float_to_felt(v, 12)])[0].lower()
    assert f32 != f64                      # the case is real
    assert R.felt_hash([v], 12) == f32     # and commit hashes what C0 hashes
