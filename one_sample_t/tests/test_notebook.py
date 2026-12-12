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
def test_mu0_is_the_second_draw_of_the_stream():
    """One-sample t: the tested group (MCI) is drawn first and the MU0 group
    (MCI_to_Dementia) second, from the same stream; mu0 = mean of that second draw."""
    pd = pytest.importorskip("pandas")
    data = pd.read_csv(RAW)
    cfg = R.build_config({"DATASET_NAME": "processed_data", "SIZES": "50", "A_LEVEL": "MCI",
                          "MU0": "mean:MCI_to_Dementia", "SAMPLE_SEED": "110"}, ROOT)
    ds = R.load_dataset(ROOT / "datasets", "processed_data")
    (_, x, mu0), = R.tests_of(ds, cfg)
    np.random.seed(110)
    g1 = data.loc[data.DIAGNOSIS == "MCI", "Hipp_to_ICV"].sample(50).to_numpy(float)
    g2 = data.loc[data.DIAGNOSIS == "MCI_to_Dementia", "Hipp_to_ICV"].sample(50).to_numpy(float)
    assert np.allclose(x, g1 * 100, rtol=1e-12)
    assert R.mu0_exact(ds, cfg, 50) == pytest.approx(g2.mean() * 100, rel=1e-12)
    assert np.var(g1, ddof=1) == pytest.approx(8.0555e-07, rel=1e-4)    # notebook var1
    assert np.var(g2, ddof=1) == pytest.approx(5.1768e-07, rel=1e-4)    # notebook var2

