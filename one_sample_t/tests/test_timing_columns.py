"""timings.csv / timings.xlsx carry the scale of every circuit: scale_c0 comes right before
scale_c1 / scale_c2 (input_scale, the original timing file's first column, is C0's scale too)."""
import run_setup_pro as R


def test_scale_c0_before_the_other_scales():
    cols = list(R.TIMING_COLS)
    i = cols.index("scale_c0")
    rest = [c for c in ("scale_c1", "scale_c2") if c in cols]
    assert rest and cols[i + 1:i + 1 + len(rest)] == rest
    assert "input_scale" in cols


def test_profiled_time_excludes_the_sampler_sleep():
    """Witness and verify are timed with _profiled; its memory sampler sleeps 0.2 s, and
    that wait was once added to every time (a 1 ms call was recorded as ~0.2 s)."""
    import time
    out, wall, cpu, m, v = R._profiled(lambda: time.sleep(0.001) or 7)
    assert out == 7 and wall < 0.1 and m > 0
