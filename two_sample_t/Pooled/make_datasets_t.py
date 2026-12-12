#!/usr/bin/env python3
"""Dataset store for the TWO-SAMPLE (POOLED) t TEST ZKP pipeline: raw and standard data,
versioned and traceable. Data in Excel, records in JSON. Called by the
bash file (the `data` step); not meant to be run by hand.

    datasets/
      registry.json                     every standard version: name, version, raw
                                        version, raw sha256, data sha256, rows, created,
                                        status (active | withdrawn)
      registry.xlsx                     the same as a table (a view, rewritten each time)
      raw/<name>/v1/<original file>     the file as received, never edited
      raw/<name>/v1/raw.json            source, received, received_by, licence; per file:
                                        name, size, sha256 of the bytes
      standard/<name>/v1/data.xlsx      sheet data: A, value (one row per
                                        observation; A_LEVEL is the tested level of A,
                                        MU0 may name another group);
                                        sheet log: renamed / filtered / dropped rows
      standard/<name>/v1/dataset.json   from_raw (path + sha256), column mapping, sheet,
                                        rows read / kept / dropped, converter sha256,
                                        data_sha256, created

data step (bash settings DATASET_NAME, RAW_FILE, RAW_SHEET, COLUMN_MAP, ROW_FILTER,
VALUE_MULT, SOURCE, RECEIVED_BY, LICENCE):
  1. RAW_FILE given: its sha256 already stored under DATASET_NAME -> reuse that raw
     version; otherwise copy it into the next raw/<name>/vN and write raw.json.
  2. standard/<name>/vN missing -> convert with COLUMN_MAP (+ ROW_FILTER, VALUE_MULT),
     write data.xlsx + dataset.json. The same raw file with another mapping / sheet -> a
     revision vN_r2, vN_r3 ... (older ones are kept).
  3. check: raw sha256, data checksum, and the standard data rebuilt from the raw
     file must equal data.xlsx, for every active version.
  4. registry.xlsx rewritten from registry.json.

Checksum of standard data = sha256 of the data sheet's cell values (header + rows as
text), not of the xlsx bytes, which change on every save. Nothing is ever
overwritten or deleted: a correction is a new version; removal = status withdrawn.

Columns: `A` and `value`. The ADNI processed_data.csv:
COLUMN_MAP="A=DIAGNOSIS value=Hipp_to_ICV", VALUE_MULT=100 (as the original
create_cohort): groups MCI (the tested sample) and MCI_to_Dementia (its mean is mu0).

Letter columns: the factor column is `A` (which group / sample a row belongs to),
then `value`. COLUMN_MAP maps the letters to the raw columns (A=DIAGNOSIS
value=Hipp_to_ICV); the old key group= is still accepted. Stores made before the
letter columns (data sheet header group, value) stay readable and keep their checksum
(computed with their own header); the next data step adds a revision vN_r2 with the
letter columns from the same raw version and mapping. Nothing is overwritten.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

TEST = "ttestpooled"
COLUMNS = ("A", "value")             # standard columns: factor letter A, then value
LEGACY_COLUMNS = (("group", "value"),)  # header of stores made before the letter columns
LEGACY_KEYS = ("group",)             # old COLUMN_MAP key, read as A
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
VERSION_RE = re.compile(r"v(\d+)(?:_r(\d+))?")
HERE = Path(__file__).resolve().parent


class StoreError(Exception):
    """A problem with a dataset or the store (exit code 11 in the runner)."""


BUILTIN = {}       # no built-in data: the raw files are in examples/raw/


# =========================================================================== #
# Helpers
# =========================================================================== #
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def _cell_str(v):
    """A raw cell as text: integers without '.0', other numbers as written."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v).strip()


def data_checksum(rows, columns=COLUMNS):
    """sha256 of the standard data's values: header + one line per row
    (A as text, value as repr(float)), tab separated. `columns` = the header the
    version was made with (old versions keep theirs, see LEGACY_COLUMNS)."""
    lines = ["\t".join(columns)]
    for g, v in rows:
        lines.append(f"{g}\t{float(v)!r}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()

def letter_map(mapping):
    """A COLUMN_MAP dict with the old key (LEGACY_KEYS) renamed to A."""
    return {("A" if k in LEGACY_KEYS else k): v for k, v in mapping.items()}


def columns_of(meta):
    """The header a standard version was made with (dataset.json 'columns')."""
    return tuple(meta.get("columns") or COLUMNS)



def parse_map(text, row_filter="", value_mult=""):
    """COLUMN_MAP 'A=DIAGNOSIS value=Hipp_to_ICV' (spaces or commas) -> dict, plus
    ROW_FILTER 'DIAGNOSIS=MCI|MCI_to_Dementia' (raw_column=value, '|' = any of these
    values; several conditions joined by ';', all must hold) and VALUE_MULT (every value
    is multiplied by it). A may be left out when the raw file has a column named
    'A' (or the old 'group'). The old key group= is read as A."""
    out = {"A": "", "value": "value"}
    for part in re.split(r"[,\s]+", (text or "").strip()):
        if not part:
            continue
        if "=" not in part:
            raise StoreError(f"COLUMN_MAP: '{part}' is not COLUMN=raw_column")
        k, v = part.split("=", 1)
        k = "A" if k in LEGACY_KEYS else k      # old name, still accepted
        if k not in COLUMNS:
            raise StoreError(f"COLUMN_MAP: '{k}' is not one of {', '.join(COLUMNS)}")
        out[k] = v
    flt = []
    for part in [x.strip() for x in (row_filter or "").split(";") if x.strip()]:
        if "=" not in part:
            raise StoreError(f"ROW_FILTER: '{part}' is not raw_column=value")
        flt.append(part)
    out["filter"] = ";".join(flt)
    mult = str(value_mult or "").strip()
    if mult:
        try:
            m = float(mult)
            if not math.isfinite(m) or m == 0:
                raise ValueError
        except ValueError:
            raise StoreError(f"VALUE_MULT='{value_mult}' must be a non-zero number")
        out["mult"] = repr(m) if m != 1 else ""
    else:
        out["mult"] = ""
    return out


# =========================================================================== #
# Reading raw files and converting them to the standard form
# =========================================================================== #
def read_raw_table(path, sheet=""):
    """(sheet name used, header, rows) of a .xlsx / .xlsm / .csv file. The header is
    the first row with any value; rows keep their raw row number."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if sheet:
            if sheet not in wb.sheetnames:
                raise StoreError(f"{path.name}: no sheet '{sheet}' (sheets: {', '.join(wb.sheetnames)})")
            ws = wb[sheet]
        else:
            ws = wb.worksheets[0]
        used = ws.title
        raw = [[_cell_str(c) for c in r] for r in ws.iter_rows(values_only=True)]
        wb.close()
    elif path.suffix.lower() == ".csv":
        used = ""
        with open(path, newline="", encoding="utf-8-sig") as f:
            raw = [[c.strip() for c in r] for r in csv.reader(f)]
    else:
        raise StoreError(f"{path.name}: only .xlsx, .xlsm and .csv files can be read")
    start = next((i for i, r in enumerate(raw) if any(r)), None)
    if start is None:
        raise StoreError(f"{path.name}: the sheet is empty")
    header = raw[start]
    rows = [(start + 2 + i, r) for i, r in enumerate(raw[start + 1:])]  # spreadsheet row numbers
    return used, header, rows


def convert(header, rows, mapping):
    """Raw rows -> standard rows [A, value] plus a log. ROW_FILTER keeps the rows
    whose raw columns equal the given values (others are logged as filtered); VALUE_MULT
    multiplies every value. Blank rows and rows with an empty field are dropped (logged
    with the reason); a value that is not a number stops the conversion."""
    hmap = {h.strip(): i for i, h in enumerate(header) if h.strip()}

    def col(src, what):
        if src not in hmap:
            raise StoreError(f"raw column '{src}' ({what}) not found; the header is "
                             f"{[h for h in header if h]}")
        return hmap[src]
    i_val = col(mapping["value"], "for value")
    legacy = "group" in mapping              # entry made before the letter columns
    a_map = mapping.get("group" if legacy else "A", "")
    auto = ("group",) if legacy else ("A", "group")   # raw column used when A is not mapped
    s_src = a_map or next((n for n in auto if n in hmap), "")
    if not s_src:
        raise StoreError("no A column: set COLUMN_MAP A=<raw column> (the column "
                         "that says which sample a row belongs to)")
    i_smp = col(s_src, "for A")
    filters = []
    for part in [x for x in mapping.get("filter", "").split(";") if x]:
        k, v = part.split("=", 1)
        filters.append((col(k.strip(), "in ROW_FILTER"), tuple(x.strip() for x in v.split("|")), k.strip()))
    mult = float(mapping["mult"]) if mapping.get("mult") else 1.0
    out, log, errors = [], [], []
    if mapping["value"] != "value":
        log.append(["header", "renamed", f"raw column '{mapping['value']}' -> value"])
    if s_src != "A":
        log.append(["header", "renamed", f"raw column '{s_src}' -> A"])
    if filters:
        log.append(["header", "filter", "keep rows with " + " and ".join(
            f"{k} in {{{', '.join(v)}}}" for _, v, k in filters)])
    if mult != 1.0:
        log.append(["header", "multiply", f"value = raw value x {mult:g}"])
    for rownum, r in rows:
        cell = lambda i: r[i].strip() if i < len(r) else ""
        if not any(r):
            continue
        if any(cell(i) not in v for i, v, _ in filters):
            log.append([rownum, "filtered", "ROW_FILTER"])
            continue
        raw_v = cell(i_val)
        smp = cell(i_smp)
        empty = [c for c, v in (("A", smp), ("value", raw_v)) if v == ""]
        if empty:
            log.append([rownum, "dropped", f"empty {', '.join(empty)}"])
            continue
        try:
            y = float(raw_v)
            if not math.isfinite(y):
                raise ValueError
            # 15 significant digits: the value Excel (openpyxl) writes and reads back
            # exactly, so data.xlsx keeps the checksum (17-digit csv values did not)
            y = float(f"{y * mult:.15g}")
        except ValueError:
            errors.append(f"row {rownum}, column {mapping['value']}: '{raw_v}' is not a number")
            continue
        out.append([smp, y])
    if errors:
        raise StoreError("raw data errors:\n  - " + "\n  - ".join(errors[:30]))
    if not out:
        raise StoreError("no observations after conversion (check COLUMN_MAP and ROW_FILTER)")
    return out, log


def write_data_xlsx(path, rows, log):
    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "data"
    ws.append(list(COLUMNS))
    for g, v in rows:
        ws.append([g, float(v)])
    ws.freeze_panes = "A2"
    wl = wb.create_sheet("log")
    wl.append(["raw row", "action", "reason"])
    for r in log:
        wl.append(r)
    for sh in (ws, wl):
        for cell in sh[1]:
            cell.font = Font(bold=True)
    tmp = Path(str(path) + ".tmp.xlsx")
    wb.save(tmp)
    os.replace(tmp, path)


def read_data_xlsx(path):
    """Standard rows [A, value] from data.xlsx (sheet data)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if "data" not in wb.sheetnames:
        raise StoreError(f"{path}: no sheet 'data'")
    rows = list(wb["data"].iter_rows(values_only=True))
    wb.close()
    head = tuple(_cell_str(c) for c in rows[0][:2]) if rows else ()
    if head not in (COLUMNS,) + LEGACY_COLUMNS:
        raise StoreError(f"{path}: the data sheet header must be {', '.join(COLUMNS)}")
    out = []
    for n, r in enumerate(rows[1:], start=2):
        if r is None or all(c is None for c in r):
            continue
        g, v = (list(r) + [None] * 2)[:2]
        try:
            y = float(v)
        except (TypeError, ValueError):
            raise StoreError(f"{path}: row {n}, value '{v}' is not a number")
        out.append([_cell_str(g), y])
    return out


# =========================================================================== #
# The store
# =========================================================================== #
class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.std = self.root / "standard"
        self.registry_p = self.root / "registry.json"

    # ---- registry ----
    def registry(self):
        if self.registry_p.is_file():
            return read_json(self.registry_p)
        return {"test": TEST, "entries": []}

    def _save_registry(self, reg):
        write_json(self.registry_p, reg)

    def entries(self, name=None, active_only=True):
        out = [e for e in self.registry()["entries"]
               if (name is None or e["name"] == name)
               and (not active_only or e.get("status", "active") == "active")]
        return sorted(out, key=lambda e: (e["name"], _vkey(e["version"])))

    # ---- raw ----
    def raw_versions(self, name):
        d = self.raw / name
        if not d.is_dir():
            return []
        return sorted((p.name for p in d.iterdir() if p.is_dir() and VERSION_RE.fullmatch(p.name)),
                      key=_vkey)

    def register_raw(self, name, raw_file, source, received_by, licence, log, given=None):
        """Copy raw_file into raw/<name>/vN unless its sha256 is already there."""
        _check_name(name)
        src = Path(raw_file)
        if not src.is_file():
            raise StoreError(f"RAW_FILE {src} not found")
        sha = sha256_file(src)
        for v in self.raw_versions(name):
            meta = read_json(self.raw / name / v / "raw.json")
            if any(f["sha256"] == sha for f in meta["files"]):
                log(f"  raw: {src.name} is already registered as {name}/{v} (same sha256); reusing it")
                return v
        for e in self.entries(active_only=False):
            if e["raw_sha256"] == sha and e["name"] != name:
                log(f"  WARNING: {src.name} has the same sha256 as {e['name']}/{e['raw_version']} "
                    f"({e['raw_file']}); registering it under '{name}' as well. Check DATASET_NAME "
                    f"and RAW_FILE.")
                break
        v = f"v{len(self.raw_versions(name)) + 1}"
        folder = self.raw / name / v
        folder.mkdir(parents=True)
        dst = folder / src.name
        shutil.copy2(src, dst)
        if sha256_file(dst) != sha:
            raise StoreError(f"copy of {src} changed while copying")
        try:
            os.chmod(dst, 0o444)                     # raw files are never edited
        except OSError:
            pass
        write_json(folder / "raw.json", {
            "name": name, "version": v, "test": TEST, "source": source,
            "received": now(), "received_by": received_by, "licence": licence,
            "original_path": given or str(src),
            "files": [{"name": dst.name, "size": dst.stat().st_size, "sha256": sha}]})
        log(f"  raw: registered {src.name} as {name}/{v} (sha256 {sha[:12]})")
        return v

    # ---- standard ----
    def standardize(self, name, raw_version, sheet, mapping, log):
        """Standard version for this raw version, sheet and mapping (reuse if made)."""
        rmeta = read_json(self.raw / name / raw_version / "raw.json")
        rfile = self.raw / name / raw_version / rmeta["files"][0]["name"]
        used, header, rows = read_raw_table(rfile, sheet)
        for e in self.entries(name, active_only=False):
            if (e["raw_version"] == raw_version and e["column_map"] == mapping
                    and e["sheet"] == used):
                log(f"  standard: {name}/{e['version']} already made from {name}/{raw_version} "
                    f"with this mapping; reusing it")
                return e["version"]
        std_rows, conv_log = convert(header, rows, mapping)
        taken = {e["version"] for e in self.entries(name, active_only=False)}
        version, r = raw_version, 1
        while version in taken:
            r += 1
            version = f"{raw_version}_r{r}"
        folder = self.std / name / version
        folder.mkdir(parents=True)
        write_data_xlsx(folder / "data.xlsx", std_rows, conv_log)
        dsha = data_checksum(std_rows)
        dropped = sum(1 for x in conv_log if x[1] == "dropped")
        filtered = sum(1 for x in conv_log if x[1] == "filtered")
        meta = {"name": name, "version": version, "test": TEST, "columns": list(COLUMNS),
                "from_raw": {"path": f"raw/{name}/{raw_version}/{rfile.name}",
                             "version": raw_version, "sha256": rmeta["files"][0]["sha256"]},
                "sheet": used, "column_map": mapping,
                "rows": {"read": sum(1 for _, r_ in rows if any(r_)), "kept": len(std_rows),
                         "filtered": filtered, "dropped": dropped},
                "converter": {"file": Path(__file__).name, "sha256": sha256_file(__file__)},
                "data_sha256": dsha, "created": now()}
        write_json(folder / "dataset.json", meta)
        reg = self.registry()
        reg["entries"].append({"name": name, "version": version, "test": TEST,
                               "raw_version": raw_version, "raw_file": rfile.name,
                               "raw_sha256": meta["from_raw"]["sha256"], "sheet": used,
                               "column_map": mapping, "data_sha256": dsha,
                               "rows": len(std_rows), "dropped": dropped,
                               "created": meta["created"], "status": "active"})
        self._save_registry(reg)
        log(f"  standard: made {name}/{version}: {len(std_rows)} rows"
            + (f", {dropped} dropped (see the log sheet)" if dropped else "")
            + f", data sha256 {dsha[:12]}")
        return version

    # ---- resolving and loading ----
    def resolve(self, spec):
        """'name' (newest active version) or 'name@v1' -> registry entry."""
        name, _, ver = spec.partition("@")
        _check_name(name)
        ents = self.entries(name)
        if not ents:
            avail = sorted({e["name"] for e in self.entries()}) or ["none"]
            raise StoreError(f"dataset '{name}' is not registered (registered: {', '.join(avail)}); "
                             f"set DATASET_NAME and RAW_FILE and run the data step")
        if not ver or ver == "latest":
            return ents[-1]
        for e in ents:
            if e["version"] == ver:
                return e
        raise StoreError(f"dataset '{name}' has no active version {ver} "
                         f"(active: {', '.join(e['version'] for e in ents)})")

    def load(self, spec):
        """(entry, dataset.json, rows) of a standard version, after its checks."""
        e = self.resolve(spec)
        folder = self.std / e["name"] / e["version"]
        meta = read_json(folder / "dataset.json")
        rows = read_data_xlsx(folder / "data.xlsx")
        if data_checksum(rows, columns_of(meta)) != meta["data_sha256"]:
            raise StoreError(f"{e['name']}/{e['version']}: data.xlsx does not match its "
                             f"checksum in dataset.json (the standard data was edited); "
                             f"standard data is only written by the data step")
        return e, meta, rows

    # ---- checks ----
    def check(self, names=None, log=print):
        """Every active version (or those of `names`): raw sha256, data checksum, and
        the standard data rebuilt from raw. Returns a list of problems."""
        problems = []
        for e in self.entries():
            if names and e["name"] not in names:
                continue
            tag = f"{e['name']}/{e['version']}"
            rdir = self.raw / e["name"] / e["raw_version"]
            rfile = rdir / e["raw_file"]
            if not rfile.is_file():
                problems.append(f"{tag}: raw file {rfile} is missing")
                continue
            if sha256_file(rfile) != e["raw_sha256"]:
                problems.append(f"{tag}: raw file {rfile.name} changed (sha256 differs); raw "
                                f"files are never edited: register a correction as a new version")
                continue
            try:
                _, meta, rows = self.load(f"{e['name']}@{e['version']}")
                _, header, raw_rows = read_raw_table(rfile, e["sheet"])
                rebuilt, _ = convert(header, raw_rows, e["column_map"])
            except StoreError as err:
                problems.append(f"{tag}: {err}")
                continue
            if data_checksum(rebuilt, columns_of(meta)) != meta["data_sha256"]:
                problems.append(f"{tag}: the standard data rebuilt from the raw file differs "
                                f"from data.xlsx")
                continue
            log(f"  {tag}: raw sha256 {e['raw_sha256'][:12]}, data sha256 "
                f"{e['data_sha256'][:12]}, {e['rows']} rows  OK")
        return problems

    def withdraw(self, spec, reason):
        """Mark one version withdrawn (it stays on disk and in the registry; 'latest'
        and `check` skip it). A correction is a new version, never an edit."""
        name, _, ver = spec.partition("@")
        reg = self.registry()
        hits = [e for e in reg["entries"] if e["name"] == name and e["version"] == ver]
        if len(hits) != 1:
            raise StoreError(f"{spec}: no such registered version")
        hits[0]["status"] = "withdrawn"
        hits[0]["note"] = str(reason)
        hits[0]["withdrawn"] = now()
        self._save_registry(reg)
        self.write_registry_xlsx()

    def write_registry_xlsx(self):
        import openpyxl
        from openpyxl.styles import Font
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "registry"
        cols = ["name", "version", "status", "rows", "dropped", "raw_version", "raw_file",
                "sheet", "column_map", "raw_sha256", "data_sha256", "created", "note"]
        ws.append(cols)
        for e in self.entries(active_only=False):
            ws.append([" ".join(f"{k}={v}" for k, v in e[c].items()) if c == "column_map"
                       else e.get(c) for c in cols])
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "A2"
        ws["O1"] = "view of registry.json, rewritten by every data step; do not edit"
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "registry.tmp.xlsx"
        wb.save(tmp)
        os.replace(tmp, self.root / "registry.xlsx")


def _vkey(v):
    m = VERSION_RE.fullmatch(v)
    return (int(m.group(1)), int(m.group(2) or 1)) if m else (10 ** 9, 0)


def _check_name(name):
    if not NAME_RE.fullmatch(name or ""):
        raise StoreError(f"dataset name '{name}' must match {NAME_RE.pattern}")


# =========================================================================== #
# The data step (called by the runner)
# =========================================================================== #
RAW_EXTS = (".xlsx", ".xlsm", ".csv")


def find_dropped(store, name):
    """A file dropped straight into datasets/raw/ (the inbox): raw/<name>.xlsx|.xlsm|.csv,
    or raw/<name>/<one file> that is not yet inside a version folder."""
    hits = [store.raw / f"{name}{e}" for e in RAW_EXTS if (store.raw / f"{name}{e}").is_file()]
    loose = store.raw / name
    if loose.is_dir():
        hits += [f for f in sorted(loose.iterdir())
                 if f.is_file() and f.suffix.lower() in RAW_EXTS]
    return hits


def resolve_raw_file(store, raw_file, root):
    """RAW_FILE as given: absolute, relative to the project, or a file name in datasets/raw/."""
    p = Path(raw_file)
    if p.is_absolute():
        return p
    for cand in (Path(root) / p, store.raw / p):
        if cand.is_file():
            return cand
    return Path(root) / p



def upgrade_legacy(store, log=print):
    """Datasets whose newest active version has the old header (LEGACY_COLUMNS) get a
    revision vN_r2 (or the next free one) with the letter columns, made from the same raw
    version, sheet and mapping. The old version stays on disk and active."""
    for name in sorted({e["name"] for e in store.entries()}):
        newest = store.entries(name)[-1]
        meta = read_json(store.std / name / newest["version"] / "dataset.json")
        if columns_of(meta) == COLUMNS:
            continue
        log(f"  standard: {name}/{newest['version']} has the old columns "
            f"{', '.join(columns_of(meta))}; adding a revision with {', '.join(COLUMNS)}")
        store.standardize(name, newest["raw_version"], newest["sheet"],
                          letter_map(newest["column_map"]), log)


def data_step(datasets_dir, s, root, log=print):
    """s: the bash settings (DATASET_NAME, RAW_FILE, RAW_SHEET, COLUMN_MAP, ROW_FILTER,
    VALUE_MULT, SOURCE, RECEIVED_BY, LICENCE). Returns the spec 'name@version' made or reused, or None.

    Which raw file (first that applies):
      1. RAW_FILE set: that file (absolute, relative to the project, or a name in
         datasets/raw/);
      2. a file dropped into datasets/raw/ named after DATASET_NAME
         (raw/<name>.xlsx|.xlsm|.csv or raw/<name>/<file>);
      3. the newest raw version already registered under DATASET_NAME.
    A file whose bytes are already registered is reused, a changed file becomes the
    next version; nothing is overwritten."""
    store = Store(datasets_dir)
    name = s.get("DATASET_NAME", "").strip()
    spec = None
    if name:
        _check_name(name)
        raw_file = s.get("RAW_FILE", "").strip()
        dropped = [] if raw_file else find_dropped(store, name)
        if len(dropped) > 1:
            raise StoreError(f"several files for '{name}' in {store.raw}: "
                             f"{', '.join(f.name for f in dropped)}; keep one, or set RAW_FILE")
        if raw_file or dropped:
            p = resolve_raw_file(store, raw_file, root) if raw_file else dropped[0]
            if dropped:
                log(f"  raw: found {p.relative_to(store.root)} for DATASET_NAME={name}")
            raw_v = store.register_raw(name, p, s.get("SOURCE", ""), s.get("RECEIVED_BY", ""),
                                       s.get("LICENCE", ""), log,
                                       given=raw_file or str(p.relative_to(store.root)))
        else:
            vs = store.raw_versions(name)
            if not vs:
                raise StoreError(
                    f"no raw data for DATASET_NAME={name}: put the file in {store.raw} as "
                    f"{name}.xlsx (or .xlsm / .csv), or set RAW_FILE to its path")
            active = {e["raw_version"] for e in store.entries(name)}
            usable = [v for v in vs if v in active] or vs
            raw_v = usable[-1]
            log(f"  raw: RAW_FILE empty, using the newest raw version with an active "
                f"standard version: {name}/{raw_v}")
        version = store.standardize(name, raw_v, s.get("RAW_SHEET", "").strip(),
                                    parse_map(s.get("COLUMN_MAP", ""), s.get("ROW_FILTER", ""),
                                              s.get("VALUE_MULT", "")), log)
        spec = f"{name}@{version}"
    else:
        log("  DATASET_NAME is empty: nothing to register; checking the store")
    upgrade_legacy(store, log)
    problems = store.check(log=log)
    store.write_registry_xlsx()
    if problems:
        raise StoreError("dataset store check failed:\n  - " + "\n  - ".join(problems))
    log(f"  registry: {store.root / 'registry.xlsx'}")
    return spec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--withdraw", metavar="NAME@VERSION",
                    help="mark a registered version withdrawn (kept on disk)")
    ap.add_argument("--reason", default="", help="why (stored in the registry)")
    ap.add_argument("--store", default=str(HERE / "datasets"), help="the datasets folder")
    a = ap.parse_args()
    if a.withdraw:
        Store(a.store).withdraw(a.withdraw, a.reason or "withdrawn")
        print(f"  {a.withdraw}: withdrawn")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
