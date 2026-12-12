"""Letter columns (A, value): the old key group= is read as A, and a store made before
the letter columns (header group, value) stays readable; the next data step adds a
revision v1_r2 with the letter columns and keeps v1."""
import json
import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_datasets_f as S  # noqa: E402

OLD = "group"


def _settings(name, raw, cmap="A=DIAG value=val"):
    return {"DATASET_NAME": name, "RAW_FILE": str(raw), "RAW_SHEET": "", "COLUMN_MAP": cmap}


def _raw(tmp_path):
    raw = tmp_path / "r.csv"
    raw.write_text("DIAG,val\nx,1.5\nx,2\ny,3\ny,4.25\n")
    return raw


def _make_legacy(store_dir, name, version):
    """Turn a letter-column version into what the old code wrote."""
    folder = store_dir / "standard" / name / version
    wb = openpyxl.load_workbook(folder / "data.xlsx")
    wb["data"]["A1"] = OLD
    wb.save(folder / "data.xlsx")
    meta = json.loads((folder / "dataset.json").read_text())
    rows = S.read_data_xlsx(folder / "data.xlsx")
    meta["columns"] = [OLD, "value"]
    meta["column_map"] = {(OLD if k == "A" else k): v for k, v in meta["column_map"].items()}
    meta["data_sha256"] = S.data_checksum(rows, (OLD, "value"))
    (folder / "dataset.json").write_text(json.dumps(meta, indent=1))
    reg = json.loads((store_dir / "registry.json").read_text())
    for e in reg["entries"]:
        if e["name"] == name and e["version"] == version:
            e["column_map"], e["data_sha256"] = meta["column_map"], meta["data_sha256"]
    (store_dir / "registry.json").write_text(json.dumps(reg, indent=1))


def test_columns_are_letters():
    assert S.COLUMNS == ("A", "value")
    assert S.parse_map(f"{OLD}=DIAG value=val")["A"] == "DIAG"
    assert S.parse_map("A=DIAG value=val")["A"] == "DIAG"


def test_new_store_has_letter_header(tmp_path):
    store_dir = tmp_path / "ds"
    assert S.data_step(store_dir, _settings("d", _raw(tmp_path)), tmp_path, lambda m: None) == "d@v1"
    ws = openpyxl.load_workbook(store_dir / "standard" / "d" / "v1" / "data.xlsx")["data"]
    assert [ws["A1"].value, ws["B1"].value] == ["A", "value"]


def test_old_store_readable_and_upgraded(tmp_path):
    store_dir = tmp_path / "ds"
    S.data_step(store_dir, _settings("d", _raw(tmp_path)), tmp_path, lambda m: None)
    _make_legacy(store_dir, "d", "v1")
    st = S.Store(store_dir)
    _, meta, old_rows = st.load("d@v1")                 # old header still loads
    assert meta["columns"] == [OLD, "value"]
    assert st.check(log=lambda m: None) == []           # and passes the rebuild check
    log = []
    S.data_step(store_dir, {"DATASET_NAME": ""}, tmp_path, log.append)
    assert any("adding a revision with A, value" in m for m in log)
    assert [e["version"] for e in st.entries("d")] == ["v1", "v1_r2"]   # v1 kept
    _, meta2, new_rows = st.load("d@v1_r2")
    assert meta2["columns"] == ["A", "value"] and new_rows == old_rows
    assert S.Store(store_dir).check(log=lambda m: None) == []
    log.clear()
    S.data_step(store_dir, {"DATASET_NAME": ""}, tmp_path, log.append)  # nothing more to add
    assert not any("adding a revision" in m for m in log)


def test_settings_and_results_use_letters():
    """A_LEVELS replaces SAMPLE_GROUPS (the old name is still read); results.csv uses letter columns."""
    import run_setup_pro as R
    assert "A_LEVELS" in R.DEFAULTS and "SAMPLE_GROUPS" not in R.DEFAULTS
    new = R.build_config({"A_LEVELS": "MCI MCI_to_Dementia"}, ".")
    old = R.build_config({"SAMPLE_GROUPS": "MCI MCI_to_Dementia"}, ".")
    assert getattr(new, "groups") == getattr(old, "groups")
    assert all(c in R.RESULT_COLS for c in ["A_1", "A_2"])
    assert not any(c in R.RESULT_COLS for c in ["group_1", "group_2"])
