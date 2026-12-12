"""The reference (run_setup_pro.reference) against scipy, the original cohort draw, the C0
circuit (PyTorch, float) against the reference, and the shipped dataset store."""
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ["penguins", "iot_ornl_sumsq", "iot_hai_sumsq"]   # active datasets in the store
S2 = {"processed_data": 5e-3, "penguins": 0.5}               # sigma0^2 of H0 (IoT: 1)


def _values(name):
    ds = R.load_dataset(ROOT / "datasets", name)
    return ds, next(iter(ds.samples.values()))


@pytest.mark.parametrize("name", SHIPPED)
def test_reference_matches_scipy(name):
    _, x = _values(name)
    s2 = S2.get(name, 1.0)
    ref = R.reference(x, s2)["chi2"]
    stat = (len(x) - 1) * np.var(x, ddof=1) / s2
    assert ref["F"] == pytest.approx(stat, rel=1e-12)
    assert ref["df"] == len(x) - 1
    assert ref["p_upper"] == pytest.approx(stats.chi2.sf(stat, len(x) - 1), rel=1e-12)
    cdf = stats.chi2.cdf(stat, len(x) - 1)
    assert ref["p_two_sided"] == pytest.approx(2 * min(cdf, 1 - cdf), rel=1e-12)


def test_draw_equals_lab_create_cohort():
    """pandas Series.sample(n, random_state=110), as the original create_cohort."""
    pd = pytest.importorskip("pandas")
    _, x = _values("processed_data")
    for n in (50, 128):
        lab = pd.Series(x).sample(n=n, random_state=110).tolist()
        assert R.draw(x, n, 110) == lab


def test_iot_samples_are_k_plus_one_values():
    """IoT: one sample per CSV row, zbar (k values) as k + 1 values (Helmert embedding),
    so df = k."""
    for name, k in (("iot_ornl_sumsq", 4), ("iot_hai_sumsq", 5)):
        ds = R.load_dataset(ROOT / "datasets", name)
        assert len(ds.samples) > 1
        assert {len(v) for v in ds.samples.values()} == {k + 1}


@pytest.mark.parametrize("name", SHIPPED)
def test_c0_circuit_float_equals_reference(name):
    """The original C0 math (float PyTorch, inside C0Link) gives the reference chi2 and df; the
    gate is 0; f_ref and k_ref carry the nonce; the salt after the data is ignored."""
    torch = pytest.importorskip("torch")
    _, x = _values(name)
    x = x[:64]
    s2 = S2.get(name, 1.0)
    ref = R.reference(x, s2)["chi2"]
    n_max = 80
    mod = R.load_c0(n_max)
    link = R.C0Link(mod.MODEL_CLASS(), n_max, x_cap=1e9)
    inp = [torch.tensor([v], dtype=torch.float32)
           for v in R.c0_input(x, s2, n_max, [0.25, -0.5, 0.75], [7.0, -3.0, 5.0])]
    with torch.no_grad():
        f_ref, k_ref, gate, chi2 = link(*inp)
    assert float(gate) == pytest.approx(0.0, abs=1e-6)
    assert float(chi2) == pytest.approx(ref["F"], rel=1e-4)
    assert f_ref[0, 1:].tolist() == [0.25, -0.5, 0.75]
    assert round(float(k_ref[0, 0])) == ref["df"]
    assert k_ref[0, 1:].tolist() == [0.25, -0.5, 0.75]


def test_c0_gate_catches_padding_and_bad_n():
    torch = pytest.importorskip("torch")
    _, x = _values("processed_data")
    n_max = 32
    mod = R.load_c0(n_max)
    link = R.C0Link(mod.MODEL_CLASS(), n_max, x_cap=1e9)

    def gate(values, n):
        d, s, _, nn_ = R.c0_input(values, 5e-3, n_max, [0.1, 0.2, 0.3], [7.0, -3.0, 5.0])
        inp = [torch.tensor([v], dtype=torch.float32) for v in (d, s, [float(n)], nn_)]
        with torch.no_grad():
            return float(link(*inp)[2])

    assert gate(x[:10], 10) == pytest.approx(0.0, abs=1e-6)
    assert gate(x[:10], 8) > 0.1          # values hidden in the padding
    assert gate(x[:10], 9.5) > 0.1        # n not a whole number
    assert gate(x[:1], 1) > 0.1           # n < 2


def test_store_checks_pass():
    for e in R.list_datasets(ROOT / "datasets"):
        if e.get("status") == "withdrawn":
            continue
        ds = R.load_dataset(ROOT / "datasets", f"{e['name']}@{e['version']}")
        assert ds.n > 0 and len(ds.sha256) == 64
