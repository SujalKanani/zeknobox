import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The ADNI dataset (processed_data) may not be redistributed, so it is not in the public
# repository. Tests that need it are skipped until it is registered with the data step.
import pytest

_ADNI = Path(__file__).resolve().parents[1] / "datasets" / "standard" / "processed_data"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    rep = out.get_result()
    if rep.failed and not _ADNI.exists() and "processed_data" in str(rep.longrepr):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0,
                        "Skipped: needs the ADNI dataset processed_data (not redistributable)")
