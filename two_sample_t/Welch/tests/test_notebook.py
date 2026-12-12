"""The reference create_cohort (Guideline.ipynb): np.random.seed(seed), then
group1.sample(n) and group2.sample(n) from that ONE stream. The notebook prints, for
create_cohort(n=50, seed=110): var1 8.0555e-07, var2 5.1768e-07, F 1.5561, two-sided
p 0.1251, t 3.2490 (pooled, since p_F > 0.05) with p 0.0016."""
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import run_setup_pro as R

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "examples" / "raw" / "processed_data.csv"
def _draws(n):
    cfg = R.build_config({"DATASET_NAME": "processed_data", "PAIRS": f"{n},{n}",
                          "SAMPLE_SEED": "110"}, ROOT)
    ds = R.load_dataset(ROOT / "datasets", "processed_data")
    (_, a, b), = R.tests_of(ds, cfg)
    return np.asarray(a, float), np.asarray(b, float)


def test_notebook_numbers_n50():
    a, b = _draws(50)
    F = np.var(a, ddof=1) / np.var(b, ddof=1)
    p = 2 * min(stats.f.cdf(F, 49, 49), stats.f.sf(F, 49, 49))
    t, pt = stats.ttest_ind(a, b, equal_var=True)
    assert (round(F, 4), round(p, 4)) == (1.5561, 0.1251)
    assert (round(t, 4), round(pt, 4)) == (3.249, 0.0016)


@pytest.mark.parametrize("n", [10, 25, 50])
def test_draw_equals_reference_create_cohort(n):
    pd = pytest.importorskip("pandas")
    data = pd.read_csv(RAW)
    np.random.seed(110)
    g1 = data.loc[data.DIAGNOSIS == "MCI", "Hipp_to_ICV"].sample(n).to_numpy(float)
    g2 = data.loc[data.DIAGNOSIS == "MCI_to_Dementia", "Hipp_to_ICV"].sample(n).to_numpy(float)
    a, b = _draws(n)
    mult = a[0] / g1[0]                       # the store holds VALUE_MULT x raw
    assert round(mult) in (100, 10000)
    assert np.allclose(a, g1 * mult, rtol=1e-12) and np.allclose(b, g2 * mult, rtol=1e-12)

