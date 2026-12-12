#!/usr/bin/env python3
"""Two-sample t test (pooled, Student) ZKP runner -- p-value method: Lookup table.

Test (two samples, equal variances, the original circuit_c0_pooled.py):
    sp² = ((n1-1) s1² + (n2-1) s2²) / (n1+n2-2)
    |t| = |x̄1 - x̄2| / (sp sqrt(1/n1 + 1/n2)),   df = n1 + n2 - 2
    p = P(|T_df| > |t|) (two-sided)
Chain per test (EZKL, PyTorch -> ONNX -> halo2/KZG):
  C0  circuit_c0_pooled.py two samples, n1, n2 -> |t|, df, gate; the wrapper C0Link also
                           publishes s_ref = hash(sgn t), sgn t = sign of mean(A_1) -
                           mean(A_2) in {-1, 0, +1} (no nonce)
  C1  circuit_c1.py        df -> Box-Cox lambda, mu, sigma of |t(df)| (one-hot row of the
                           committed lookup table, df = 1..N_LOOKUP)
  C2  circuit_c2.py        |t|, lambda, mu, sigma -> p = THE TWO-SIDED t p P(|T| >= |t|)
                           (whatever TABLE_METHOD / P_FORMULA: each table is fitted to its
                           own formula of the two-sided p)
C0 -> C1 -> C2 are linked by Poseidon hashes of the shared tensors (+ nonce); sign
checks them from the VERIFIED proofs, and checks that s_ref is hash(-1), hash(0) or
hash(+1).
Tails (TAILS; one results.csv row per test and tail; only ONE C2, nothing proved per tail):
  two    p_two = the verified C2 p
  upper  P(T >= t) (H1: mean A_1 > mean A_2) = p_two/2 if sgn = +1, 1 - p_two/2 if -1,
         0.5 if 0, from the VERIFIED p_two and the VERIFIED sign (plain Python)
  lower  P(T <= t) (H1: mean A_1 < mean A_2) = 1 - upper
Reference: scipy ttest_ind(equal_var=True, alternative = two-sided / greater / less).

Commands (called by t_test_pooled.sh, never by hand):
  python run_setup_pro.py data build run sign --set KEY=VALUE ...
  python run_setup_pro.py check | list | srs | verify [--run RUN_ID]
Steps:
  data   register RAW_FILE as DATASET_NAME (raw + standard version, Excel + JSON
         records) and check the dataset store (make_datasets_t.py)
  build  lookup table (TABLE_METHOD lab, tailopt or the Monte Carlo mc; all cores; shared in TABLE_DIR, reused
         when present), accuracy; compile C0, C1, C2 with the configured SCALE, LOGROWS, DECOMP
  run    validate datasets, input.json, witnesses, mock, gates, scipy reference
  sign   prove + verify every circuit, hash consistency, the p of every tail from the
         verified proofs, negative controls
Exit codes: 0 ok, 2 option, 10 setting, 11 dataset/design, 12 not built,
            13 witness/gate, 14 prove, 15 verify/hash check.
"""
import argparse
import asyncio
import csv
import hashlib
import hmac
import importlib
import inspect
import json
import math
import os
import re
import secrets
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from scipy.stats import t as tdist
from scipy.stats import ttest_ind
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import circuit_c1 as c1t                   # noqa: E402  (lookup table + C1)
import circuit_c2 as c2m                   # noqa: E402
import make_datasets_t as store_mod        # noqa: E402  (dataset store)

BASH = "t_test_pooled.sh"


def load_c0(n1_max, n2_max, n_lookup):
    """Import circuit_c0_pooled at capacity N1_MAX x N2_MAX, N_LOOKUP (env vars read at
    import)."""
    os.environ["N1_MAX"] = str(n1_max)
    os.environ["N2_MAX"] = str(n2_max)
    os.environ["N_LOOKUP"] = str(n_lookup)
    name = "circuit_c0_pooled"
    if name in sys.modules:
        return importlib.reload(sys.modules[name])
    return importlib.import_module(name)


# ===========================================================================
# Errors and exit codes
# ===========================================================================
EXIT_OK, EXIT_OPTION, EXIT_SETTING, EXIT_DATA, EXIT_NOT_BUILT = 0, 2, 10, 11, 12
EXIT_WITNESS, EXIT_PROVE, EXIT_VERIFY = 13, 14, 15


class LabError(Exception):
    code = 1

    def __init__(self, msg, code=None):
        super().__init__(msg)
        if code is not None:
            self.code = code


class OptionError(LabError):    code = EXIT_OPTION
class SettingError(LabError):   code = EXIT_SETTING
class DataError(LabError):      code = EXIT_DATA
class NotBuiltError(LabError):  code = EXIT_NOT_BUILT
class WitnessError(LabError):   code = EXIT_WITNESS
class ProveError(LabError):     code = EXIT_PROVE
class VerifyError(LabError):    code = EXIT_VERIFY


# ===========================================================================
# Settings (from the bash file)
# ===========================================================================
EFFECTS = ("t",)           # one statistic per test
NE = 1
# p-value tails reported per test (TAILS). Only ONE C2 exists (the two-sided p); upper
# and lower come from the verified two-sided p and C0's verified sign of t.
TAIL_NAMES = ("upper", "lower", "two")

DEFAULTS = {
    # paths (relative to the project folder)
    "DATASETS_DIR": "datasets", "ARTIFACTS_DIR": "artifacts", "RUNS_DIR": "runs",
    "TABLE_DIR": "lookup_tables", "SRS_DIR": "artifacts/srs",
    # data (the dataset store)
    "DATASET_NAME": "", "RAW_FILE": "", "RAW_SHEET": "", "COLUMN_MAP": "",
    "ROW_FILTER": "", "VALUE_MULT": "",
    "SOURCE": "", "RECEIVED_BY": "", "LICENCE": "", "DATASET_VERSION": "latest",
    # build
    "N1_MAX": "1024", "N2_MAX": "1024", "N_LOOKUP": "2048", "N_MC": "100000", "TAIL_POINTS": "all",
    "TABLE_SEED": "0", "TABLE_METHOD": "lab", "REUSE_TABLE": "yes", "TABLE_WORKERS": "auto", "P_FORMULA": "auto",
    "SCALE_C0": "14", "SCALE_C1": "14", "SCALE_C2": "10",
    "X_MAX": "auto", "X_MIN": "auto",
    "DECOMP_C0": "16 5", "DECOMP_C1": "14 2", "DECOMP_C2": "16 5",
    # circuit size, set by the circuit creator (manual calibration, no ezkl calibrate)
    "LOGROWS_C0": "17", "LOGROWS_C1": "17", "LOGROWS_C2": "18",
    "CIRCUIT_TEST": "no",
    "HEARTBEAT": "60", "DEV_SRS": "no", "SRS_MIN": "17", "SRS_MAX": "22",
    # run
    "DATASETS": "", "A_LEVELS": "", "PAIRS": "all", "TAILS": "upper lower two",
    "SAMPLE_SEED": "110", "SEED": "12345", "MOCK": "yes", "RUN_LABEL": "",
    # sign
    "NEGATIVE_CONTROL": "yes", "ISOLATE_PROOFS": "yes", "RUN_ID": "",
    # security (nonce, salted data hashes, pinned keys, data commitment)
    "NONCE": "secret", "SALT_KEY": "private/salt.key", "PINNED_VK": "",
    "DATA_COMMITMENT": "",
}


@dataclass(frozen=True)
class Config:
    root: Path
    datasets_dir: Path
    artifacts_dir: Path
    runs_dir: Path
    table_dir: Path
    srs_dir: Path
    n1_max: int                # C0 capacity of sample 1
    n2_max: int                # C0 capacity of sample 2
    n_lookup: int              # rows of the lookup table (df = 1..N_LOOKUP)
    table_method: str          # lab (the original make_lookup_table) | tailopt | mc
    n_mc: int                  # Monte Carlo draws per table row (original: 50,000)
    table_seed: int            # seed of the table's random stream (original: 0)
    p_formula: str             # lab (1 - |erf(z / sqrt 2)|) | upper (1 - Phi(z))
    reuse_table: bool
    table_workers: int
    heartbeat: int
    scale: int                 # C0's scale (SCALE_C0)
    scale_c1: int
    scale_c2: int
    x_max: float               # C2 clip range for |t| (and C0's cap of the linked |t|)
    x_min: float
    decomp: dict
    logrows: dict              # {"C0": k, "C1": k, "C2": k}
    circuit_test: bool
    dev_srs: bool
    srs_min: int
    srs_max: int
    datasets: tuple
    groups: tuple              # A_LEVELS; () = the two levels of A in natural order
    pairs: tuple               # () = all values of both groups; else ((n1, n2), ...)
    sample_seed: int
    seed: int
    mock: bool
    run_label: str
    negative_control: bool
    isolate_proofs: bool
    run_id: str
    tails: tuple = TAIL_NAMES  # TAILS: p rows reported per test (upper, lower, two)
    nonce: str = "secret"     # NONCE: secret (random, private) or seed (tests only)
    salt_key: Path = None      # SALT_KEY: the prover's secret salt key file
    pinned_vk: Path = None     # PINNED_VK: vk sha256 list the verifier trusts
    data_commitment: Path = None   # DATA_COMMITMENT: committed salted data hashes
    raw: dict = field(default_factory=dict)

    def as_record(self):
        d = asdict(self)
        for k in ("root", "datasets_dir", "artifacts_dir", "runs_dir", "table_dir", "srs_dir"):
            d[k] = str(d[k])
        for k in ("salt_key", "pinned_vk", "data_commitment"):
            d[k] = None if d[k] is None else str(d[k])
        return d

    def notes(self):
        out = []
        if self.dev_srs:
            out.append("DEV_SRS=yes: locally generated SRS -- INSECURE, for tests only.")
        out.append(f"Lookup table ({self.table_method}): lambda, mu, sigma per df of "
                   "|t(df)|; see artifacts/table/*/table_accuracy_*.csv.")
        if self.table_method == "lab" and self.n_lookup > 30:
            out.append("TABLE_METHOD=lab (fitted to the original C2 formula): accurate for df >= ~30; at df <= 30 "
                       "its p is up to 10-50 % off (TABLE_METHOD=tailopt: < 10 %).")
        out.append("tails reported: " + " ".join(self.tails) + ". two = the verified C2 p "
                   "(two-sided); upper / lower come from the verified two-sided C2 p and "
                   "C0's verified hashed sign of t (C0Link s_ref) in plain Python: no extra "
                   "proof.")
        return out


def _yes(v):
    return str(v).strip().lower() in ("yes", "y", "true", "1", "on")


def _tails(text, key, problems, allow_empty=False):
    """TAILS: tail names, in TAIL_NAMES order, no repeats."""
    got = str(text).split()
    bad = [t for t in got if t not in TAIL_NAMES]
    if bad:
        problems.append(f"{key}: {' '.join(bad)} not a tail (use: {' '.join(TAIL_NAMES)})")
    if not got and not allow_empty:
        problems.append(f"{key} is empty (use one or more of: {' '.join(TAIL_NAMES)})")
    return tuple(t for t in TAIL_NAMES if t in got)


# Old setting names (before the letter columns), still read: old name -> new name
RENAMED = {"SAMPLE_GROUPS": "A_LEVELS"}


def build_config(settings, root):
    s = dict(DEFAULTS)
    s.update({k: v for k, v in settings.items() if v is not None})
    for old, new in RENAMED.items():       # old names still read
        if old in settings and new not in settings and settings[old] is not None:
            s[new] = settings[old]
    if not str(s.get("SRS_DIR", "")).strip():
        s["SRS_DIR"] = DEFAULTS["SRS_DIR"]       # the bash file normally fills it
    unknown = sorted(set(settings) - set(DEFAULTS) - set(RENAMED))
    problems = [f"unknown setting {k}" for k in unknown]
    root = Path(root).resolve()

    def num(key, kind=int, lo=None, hi=None, raw=None):
        raw = str(s[key] if raw is None else raw).strip()
        try:
            v = kind(raw)
        except ValueError:
            problems.append(f"{key}={raw!r} is not a{'n integer' if kind is int else ' number'}")
            return kind(0)
        if lo is not None and v < lo:
            problems.append(f"{key}={v} must be >= {lo}")
        if hi is not None and v > hi:
            problems.append(f"{key}={v} must be <= {hi}")
        return v

    def path(key, shared=False):
        p = Path(s[key])
        p = (root / p) if not p.is_absolute() else p
        p = p.resolve()
        if not shared and root not in p.parents and p != root:
            problems.append(f"{key}={s[key]} is outside the project folder {root}")
        return p

    n1_max = num("N1_MAX", int, 3, 4096)
    n2_max = num("N2_MAX", int, 3, 4096)
    n_lookup = num("N_LOOKUP", int, 2, 1 << 16)
    if n_lookup < n1_max + n2_max - 1:
        # C0 clamps the key k_in to N_LOOKUP - 1, so the largest df (n1 + n2 - 2)
        # must stay below N_LOOKUP (original: 198 < 200)
        problems.append(f"N_LOOKUP={n_lookup} must be >= N1_MAX + N2_MAX - 1 = "
                        f"{n1_max + n2_max - 1}: C0 clamps df at N_LOOKUP - 1")
    scale = num("SCALE_C0", int, 6, 22)
    # Each circuit may have its own scale. A link passes the sender's field elements
    # unchanged (so the hashes match) and the receiver rescales them inside the circuit.
    scale_c1 = scale if s["SCALE_C1"].strip() == "auto" else num("SCALE_C1", int, 6, 22)
    scale_c2 = scale if s["SCALE_C2"].strip() == "auto" else num("SCALE_C2", int, 6, 22)
    s_hi, s_lo = max(scale, scale_c2), min(scale, scale_c2)
    # C2 reads its input as float32: |t| * 2^scale must stay below 2^24
    x_cap = (2 ** 24 - 1) / 2 ** s_hi
    if s["X_MAX"].strip() == "auto":
        # |t| > 100 has p < 1e-4 for df >= 2; below 2^24 / 2^scale (at scale 18: 63)
        x_max = float(min(100, math.floor(x_cap)))
    else:
        x_max = num("X_MAX", float, 1.0)
        if x_max >= x_cap:
            problems.append(f"X_MAX={x_max} at scale {s_hi} exceeds 2^24 (ezkl parses inputs "
                            f"as float32); X_MAX must be < {x_cap:.0f}")
    x_min = (max(1e-3, 4 * 2.0 ** -s_lo) if s["X_MIN"].strip() == "auto"
             else num("X_MIN", float, 2.0 ** -s_lo))
    table_method = s["TABLE_METHOD"].strip().lower()
    if table_method not in ("lab", "tailopt", "mc"):
        problems.append(f"TABLE_METHOD={s['TABLE_METHOD']!r}: use lab, tailopt or mc")
    p_formula = s["P_FORMULA"].strip().lower()
    if p_formula == "auto":
        # each table is fitted to one C2 formula
        p_formula = {"lab": "lab", "tailopt": "upper"}.get(table_method, "upper")
    if p_formula not in ("upper", "lab"):
        problems.append(f"P_FORMULA={s['P_FORMULA']!r}: use auto, lab or upper")
    elif table_method == "lab" and p_formula != "lab":
        problems.append("TABLE_METHOD=lab is fitted to P_FORMULA=lab (the original C2 formula); "
                        "use P_FORMULA=auto or lab, or TABLE_METHOD=tailopt with upper")
    elif table_method == "tailopt" and p_formula != "upper":
        problems.append("TABLE_METHOD=tailopt is fitted to P_FORMULA=upper; use auto or "
                        "upper, or TABLE_METHOD=lab with P_FORMULA=lab")

    tw = s["TABLE_WORKERS"].strip()
    workers = (os.cpu_count() or 1) if tw == "auto" else num("TABLE_WORKERS", int, 1, 4096)

    decomp = {}
    for key in ("DECOMP_C0", "DECOMP_C1", "DECOMP_C2"):
        parts = s[key].split()
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            problems.append(f"{key}='{s[key]}' must be '<log2 base> <legs>', e.g. '16 5'")
            decomp[key[-2:]] = (16, 4)
        else:
            decomp[key[-2:]] = (int(parts[0]), int(parts[1]))
    logrows = {}
    for circ in ("C0", "C1", "C2"):
        logrows[circ] = num(f"LOGROWS_{circ}", int, 10, 28)

    datasets = tuple(s["DATASETS"].split())
    if not datasets and s["DATASET_NAME"].strip():
        ver = s["DATASET_VERSION"].strip() or "latest"
        datasets = (s["DATASET_NAME"].strip() + ("" if ver == "latest" else f"@{ver}"),)
    for d in datasets:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(@(v\d+(_r\d+)?|latest))?", d):
            problems.append(f"DATASETS: '{d}' is not 'name' or 'name@v1'")
    if s["DATASET_NAME"].strip() and not NAME_RE.fullmatch(s["DATASET_NAME"].strip()):
        problems.append(f"DATASET_NAME='{s['DATASET_NAME']}' must match {NAME_RE.pattern}")
    try:
        store_mod.parse_map(s["COLUMN_MAP"], s["ROW_FILTER"], s["VALUE_MULT"])
    except store_mod.StoreError as e:
        problems.append(str(e))

    groups = tuple(s["A_LEVELS"].split())
    if groups and len(groups) != 2:
        problems.append(f"A_LEVELS='{s['A_LEVELS']}' must name two levels of A (sample 1, sample 2)")

    # PAIRS = "10,10 15,15 50,50" (n1,n2 per test) or "all"
    pairs = []
    if s["PAIRS"].strip() not in ("", "all"):
        for part in s["PAIRS"].split():
            m = re.fullmatch(r"(\d+)[,x:](\d+)", part)
            if not m:
                problems.append(f"PAIRS: '{part}' is not n1,n2 (e.g. 10,10)")
                continue
            a_, b_ = int(m.group(1)), int(m.group(2))
            if not (2 <= a_ <= n1_max and 2 <= b_ <= n2_max):
                problems.append(f"PAIRS: {part}: n1 must be in [2, N1_MAX={n1_max}] and "
                                f"n2 in [2, N2_MAX={n2_max}]")
            pairs.append((a_, b_))
    label = s["RUN_LABEL"].strip()
    if label and not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        problems.append(f"RUN_LABEL='{label}' may only contain letters, digits, _ and -")
    run_id = s["RUN_ID"].strip()
    if run_id and not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        problems.append(f"RUN_ID='{run_id}' is not a run folder name")

    nonce_mode = s["NONCE"].strip().lower()
    if nonce_mode not in ("secret", "seed"):
        problems.append(f"NONCE={s['NONCE']!r} must be secret or seed")

    def opt_path(key):
        v = str(s[key]).strip()
        if not v:
            return None
        q = Path(v)
        return (root / q if not q.is_absolute() else q).resolve()
    sec = {"nonce": nonce_mode,
           "salt_key": opt_path("SALT_KEY") or (root / "private" / "salt.key"),
           "pinned_vk": opt_path("PINNED_VK"),
           "data_commitment": opt_path("DATA_COMMITMENT")}

    cfg = Config(
        **sec,
        root=root, datasets_dir=path("DATASETS_DIR"), artifacts_dir=path("ARTIFACTS_DIR"),
        runs_dir=path("RUNS_DIR"), table_dir=path("TABLE_DIR", shared=True),
        srs_dir=path("SRS_DIR", shared=True), n1_max=n1_max, n2_max=n2_max,
        n_lookup=n_lookup, table_method=table_method, n_mc=num("N_MC", int, 100), table_seed=num("TABLE_SEED", int, 0),
        p_formula=p_formula, reuse_table=_yes(s["REUSE_TABLE"]), table_workers=workers,
        heartbeat=num("HEARTBEAT", int, 0, 86400), scale=scale,
        scale_c1=scale_c1, scale_c2=scale_c2, x_max=x_max, x_min=x_min, decomp=decomp,
        logrows=logrows, circuit_test=_yes(s["CIRCUIT_TEST"]), dev_srs=_yes(s["DEV_SRS"]),
        srs_min=num("SRS_MIN", int, 1, 28), srs_max=num("SRS_MAX", int, 1, 28),
        datasets=datasets, groups=groups, pairs=tuple(pairs),
        sample_seed=num("SAMPLE_SEED", int, 0), seed=num("SEED", int, 0),
        mock=_yes(s["MOCK"]), run_label=label,
        negative_control=_yes(s["NEGATIVE_CONTROL"]),
        isolate_proofs=_yes(s["ISOLATE_PROOFS"]), run_id=run_id,
        tails=_tails(s["TAILS"], "TAILS", problems), raw=s)
    if problems:
        raise SettingError("setting problems:\n  - " + "\n  - ".join(problems))
    return cfg


# ===========================================================================
# Datasets: the store (make_datasets_t.py) -- standard/<name>/<v>/data.xlsx
# ===========================================================================

TEST = store_mod.TEST
COLUMNS = store_mod.COLUMNS
NAME_RE = store_mod.NAME_RE
sha256_file = store_mod.sha256_file


def natural_key(s):
    """Group order: numbers by value, then text naturally (s2 < s10)."""
    try:
        return (0, float(str(s)), "")
    except ValueError:
        return (1, 0.0, [int(t) if t.isdigit() else t.lower()
                         for t in re.split(r"(\d+)", str(s))])


@dataclass
class Dataset:
    name: str            # registered name
    version: str         # standard version (v1, v1_r2, ...)
    path: Path           # standard/<name>/<version>/data.xlsx
    sha256: str          # data sha256 (cell values of the data sheet)
    raw_sha256: str      # sha256 of the raw file it was made from
    meta: dict           # dataset.json
    groups: dict         # {group: [values in file order]}, groups in natural order

    @property
    def n(self):
        return sum(len(v) for v in self.groups.values())

    @property
    def tag(self):
        return f"{self.name}@{self.version}"


def list_datasets(datasets_dir):
    """Registry entries (all statuses) of the store."""
    return store_mod.Store(datasets_dir).entries(active_only=False)


def load_dataset(datasets_dir, spec):
    """spec = 'name' (newest active version) or 'name@v1'."""
    try:
        e, meta, rows = store_mod.Store(datasets_dir).load(spec)
    except store_mod.StoreError as err:
        raise DataError(str(err))
    grp = {}
    for g, y in rows:
        grp.setdefault(g, []).append(float(y))
    ordered = {g: grp[g] for g in sorted(grp, key=natural_key)}
    path = Path(datasets_dir) / "standard" / e["name"] / e["version"] / "data.xlsx"
    return Dataset(e["name"], e["version"], path, meta["data_sha256"],
                   meta["from_raw"]["sha256"], meta, ordered)


def draw(values, n, seed):
    """n of the values without replacement, as the original create_cohort:
    pandas Series.sample(n=n, random_state=seed) == RandomState(seed).choice(len, n,
    replace=False) applied to the rows in file order."""
    idx = np.random.RandomState(seed).choice(len(values), size=n, replace=False)
    return [values[i] for i in idx]


def two_groups(ds, cfg):
    """(name 1, name 2): A_LEVELS, or the dataset's two levels of A in natural order."""
    if cfg.groups:
        miss = [g for g in cfg.groups if g not in ds.groups]
        if miss:
            raise DataError(f"{ds.tag}: A_LEVELS {' '.join(miss)} not in the data (levels of A: "
                            f"{', '.join(list(ds.groups)[:10])})")
        return cfg.groups
    if len(ds.groups) != 2:
        raise DataError(f"{ds.tag}: {len(ds.groups)} levels of A ({', '.join(list(ds.groups)[:10])}); "
                        f"set A_LEVELS=\"<level 1> <level 2>\" in the bash file")
    return tuple(ds.groups)


def pair_draw(v1, v2, n1, n2, seed):
    """The original create_cohort: np.random.seed(seed), then group1.sample(n=n1) and
    group2.sample(n=n2) WITHOUT random_state, so both draws come from the one global
    stream, group 1 first. pandas sample = RandomState.choice(len, n, replace=False);
    tests/test_reference.py checks that this equals the original code."""
    rs = np.random.RandomState(seed)
    i1 = rs.choice(len(v1), n1, replace=False)
    i2 = rs.choice(len(v2), n2, replace=False)
    return [float(v1[i]) for i in i1], [float(v2[i]) for i in i2]


def tests_of(ds, cfg):
    """[(test id, values 1, values 2)]: one test per PAIRS entry (n1 of group 1, then n2
    of group 2, from one stream seeded with SAMPLE_SEED, as the original create_cohort), or all
    values of both groups (PAIRS=all)."""
    g1, g2 = two_groups(ds, cfg)
    v1, v2 = ds.groups[g1], ds.groups[g2]
    if not cfg.pairs:
        return [(f"n{len(v1)}x{len(v2)}", list(v1), list(v2))]
    out = []
    for n1, n2 in cfg.pairs:
        for g, n, v in ((g1, n1, v1), (g2, n2, v2)):
            if n > len(v):
                raise DataError(f"{ds.tag}: PAIRS {n1},{n2}: group {g} has only {len(v)} values")
        out.append((f"n{n1}x{n2}",) + tuple(pair_draw(v1, v2, n1, n2, cfg.sample_seed)))
    return out


def design_problems(ds, cfg):
    """Everything the compiled circuits cannot hold. Never truncates."""
    p = []
    try:
        g1, g2 = two_groups(ds, cfg)
    except DataError as e:
        return [str(e)]
    for g, cap, key in ((g1, cfg.n1_max, "N1_MAX"), (g2, cfg.n2_max, "N2_MAX")):
        vals = ds.groups[g]
        if len(vals) < 2:
            p.append(f"group '{g}' has {len(vals)} value(s); at least 2 are needed")
        if len(vals) > cap and not cfg.pairs:
            p.append(f"group '{g}' has {len(vals)} values but {key}={cap} (data are never "
                     f"truncated; set PAIRS, or raise {key} and rebuild)")
    return p


# ===========================================================================
# Reference statistics (checked against scipy in tests/)
# ===========================================================================
def reference(x1, x2):
    """scipy ttest_ind(equal_var=True) (= the original p_scipy): |t|, df = n1 + n2 - 2, the
    two-sided p and the one-sided p_upper = P(T > |t|) (in "t"); and per tail ("p"):
    upper = ttest_ind(alternative="greater") (H1: mean A_1 > mean A_2), lower =
    alternative="less", two = the two-sided p; t_signed and sign = sgn(mean A_1 -
    mean A_2), the sign C0Link publishes."""
    a, b = np.asarray(x1, float), np.asarray(x2, float)
    res = ttest_ind(a, b, equal_var=True)
    t_signed = float(res.statistic)
    df = len(x1) + len(x2) - 2
    p_tail = {"upper": float(ttest_ind(a, b, equal_var=True, alternative="greater").pvalue),
              "lower": float(ttest_ind(a, b, equal_var=True, alternative="less").pvalue),
              "two": float(res.pvalue)}
    return {"N": len(x1) + len(x2), "n1": len(x1), "n2": len(x2),
            "t": {"F": abs(t_signed), "t_signed": t_signed, "df": df,
                  "p_two_sided": float(res.pvalue),
                  "p_upper": float(tdist.sf(abs(t_signed), df))}, "df_E": 0,
            "t_signed": t_signed, "sign": int(np.sign(a.mean() - b.mean())), "p": p_tail}


def c0_input(x1, x2, n1_max, n2_max, nonce, salt1, salt2):
    """input.json payload for C0 (the original input order): sample 1 padded to N1_MAX + its
    SALT_LEN secret salt elements, n1, sample 2 padded to N2_MAX + its salt, n2; then the
    nonce. The salts make C0's published data hashes salted."""
    p1 = [float(v) for v in x1] + [0.0] * (n1_max - len(x1)) + [float(v) for v in salt1]
    p2 = [float(v) for v in x2] + [0.0] * (n2_max - len(x2)) + [float(v) for v in salt2]
    return [p1, [float(len(x1))], p2, [float(len(x2))], [float(x) for x in nonce]]


# ===========================================================================
# ezkl calls (ezkl 23.0.5)
# ===========================================================================
def _ezkl():
    import ezkl
    return ezkl


def zk_versions():
    import onnx, torch, numpy, scipy
    return {"ezkl": _ezkl().__version__, "torch": torch.__version__, "onnx": onnx.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__,
            "python": sys.version.split()[0]}


# --------------------------------------------------------------------------- #
# SRS
# --------------------------------------------------------------------------- #
def zk_srs_path(srs_dir, k):
    return Path(srs_dir) / f"kzg{k}.srs"


def zk_ensure_srs(srs_dir, k, dev_srs, log):
    p = zk_srs_path(srs_dir, k)
    if p.is_file():
        return p
    if dev_srs:
        Path(srs_dir).mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".partial")
        with Stage(f"DEV_SRS: generating INSECURE kzg{k}.srs (2^{k} points)", watch=[tmp]):
            _ezkl().gen_srs(str(tmp), k)
        os.replace(tmp, p)              # a run killed while generating leaves no kzg file
        return p
    raise NotBuiltError(f"missing SRS {p}. Download it with 'bash {BASH} srs' "
                        f"(SRS_MIN <= {k} <= SRS_MAX), or DEV_SRS=yes for tests only.")


def zk_download_srs(srs_dir, k_min, k_max, log):
    ez = _ezkl()
    Path(srs_dir).mkdir(parents=True, exist_ok=True)
    failed = []
    for k in range(k_min, k_max + 1):
        p = zk_srs_path(srs_dir, k)
        if p.is_file():
            log(f"  kzg{k}.srs present")
            continue
        tmp = p.with_name(p.name + ".partial")

        async def _get():                       # get_srs is async in ezkl 23
            res = ez.get_srs(settings_path=None, logrows=k, srs_path=str(tmp))
            if hasattr(res, "__await__"):
                res = await res
            return res
        try:
            with Stage(f"downloading kzg{k}.srs (https://kzg.ezkl.xyz/kzg{k}.srs)", watch=[tmp]):
                asyncio.run(_get())
            if not tmp.is_file():
                raise RuntimeError("no file written")
            os.replace(tmp, p)                  # complete file or none
        except Exception as e:
            failed.append(f"kzg{k}.srs: {str(e)[:160]}")
            try:
                tmp.unlink()
            except OSError:
                pass
    if failed:
        raise NotBuiltError("could not download:\n  - " + "\n  - ".join(failed) +
                            "\n  Check the host from this machine: curl -sSI "
                            "https://kzg.ezkl.xyz/kzg17.srs (it must answer 200 with a "
                            "binary file, not an HTML page).")


# --------------------------------------------------------------------------- #
# Compile (the configured settings, compile, check samples, setup, self-test)
# --------------------------------------------------------------------------- #
def _zk_run_args(scale, decomp, in_vis, out_vis):
    ra = _ezkl().PyRunArgs()
    ra.input_visibility, ra.output_visibility, ra.param_visibility = in_vis, out_vis, "fixed"
    ra.input_scale = scale
    ra.param_scale = scale
    ra.decomp_base = 1 << decomp[0]
    ra.decomp_legs = decomp[1]
    ra.scale_rebase_multiplier = 1          # every product back to the input scale
    ra.logrows = 17
    return ra


def zk_compile_circuit(model, dummy, input_names, output_names, out_dir, scale, decomp,
                    in_vis, out_vis, check_inputs, selftest_input, logrows,
                    srs_dir, dev_srs, log, tag="", test=True, lookup_range=None):
    """Manual calibration, as in the original circuit files: gen_settings with the
    creator's SCALE, LOGROWS and DECOMP (no ezkl calibrate; ezkl's default lookup
    range), compile, check, setup, self-test.
      check: each sample in check_inputs (and the self-test input) gets a witness and
             a mock; if one fails, the build stops BEFORE the expensive setup.
      self-test: prove + verify the self-test input at LOGROWS (no automatic change).
    test=False (CIRCUIT_TEST=no): no sample check and no self-test: export, settings
      (lookup_range if given, else ezkl's default), compile, setup -- nothing else.
    Returns a dict of build facts for the manifest."""
    import torch
    ez = _ezkl()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_p, settings_p = out_dir / "model.onnx", out_dir / "settings.json"
    compiled_p, pk_p, vk_p = out_dir / "network.compiled", out_dir / "pk.key", out_dir / "vk.key"
    t0 = time.perf_counter()
    k = int(logrows)
    with Stage("export ONNX", brief=True):
        torch.onnx.export(model.eval(), dummy, str(onnx_p), input_names=input_names,
                          output_names=output_names, opset_version=17,
                          do_constant_folding=True, export_params=True, dynamo=False)
    ra = _zk_run_args(scale, decomp, in_vis, out_vis)
    ra.logrows = k
    if lookup_range is not None:
        ra.lookup_range = (int(lookup_range[0]), int(lookup_range[1]))
    with Stage("settings (SCALE, LOGROWS and DECOMP as set)", brief=True):
        ez.gen_settings(str(onnx_p), str(settings_p), py_run_args=ra)
    st = json.loads(settings_p.read_text())
    rows, blind = int(st.get("num_rows", 0)), int(st.get("num_blinding_factors", 5) or 5)
    usable = 2 ** k - blind - 1                       # rows halo2 leaves for the circuit
    need_rows = math.ceil(math.log2(rows + blind + 2))
    # tables taller than the circuit are split over several columns by ezkl (more
    # columns = bigger proof per row, but fewer rows); this is allowed, not an error
    dec_cols = math.ceil(2 ** decomp[0] / usable)
    log(f"    settings{tag}: SCALE {scale}, LOGROWS {k} ({2 ** k:,} rows, {usable:,} usable); "
        f"circuit uses {rows:,} rows (fits from logrows {need_rows}); DECOMP {decomp[0]} x "
        f"{decomp[1]}: table 2^{decomp[0]} in {dec_cols} column(s)")
    if k < need_rows:
        log(f"    WARNING: the circuit's {rows:,} rows may not fit LOGROWS {k}; if compile or "
            f"setup fails, raise LOGROWS to {need_rows}")
    if not test:
        with Stage(f"compile at logrows {k}", watch=[compiled_p]):
            ez.compile_circuit(str(onnx_p), str(compiled_p), str(settings_p))
        rng_ = json.loads(settings_p.read_text())["run_args"]["lookup_range"]
        log(f"    CIRCUIT_TEST=no: no sample check, no self-test; lookup range "
            f"[{rng_[0]:,}, {rng_[1]:,}]")
        srs = zk_ensure_srs(srs_dir, k, dev_srs, log)
        try:
            with Stage(f"setup: proving key + verifying key at logrows {k}",
                       watch=[pk_p, vk_p]):
                ez.setup(str(compiled_p), str(vk_p), str(pk_p), srs_path=str(srs))
        except Exception as e:
            raise NotBuiltError(f"{out_dir.name}: setup failed at LOGROWS {k}: "
                                f"{str(e)[:300]}; change LOGROWS (or DECOMP) in the bash file")
        st = json.loads(settings_p.read_text())
        return {"logrows": k, "lookup_range": st["run_args"]["lookup_range"],
                "decomp": list(decomp), "tested": False,
                "num_rows": st.get("num_rows"), "scale": scale, "calibrated": "manual",
                "scale_rebase_multiplier": st["run_args"].get("scale_rebase_multiplier"),
                "model_input_scales": st.get("model_input_scales"),
                "model_output_scales": st.get("model_output_scales"),
                "build_seconds": round(time.perf_counter() - t0, 1)}

    samples = list(check_inputs) + [selftest_input]
    chk = out_dir / "_check"

    def check_samples(label):
        """witness + mock of every sample; returns (lookup inputs lo, hi, max range, problems)."""
        lo_, hi_, rng_, bad_ = None, None, 0, []
        chk.mkdir(exist_ok=True)
        with Stage(f"{label}: witness + mock of {len(samples)} sample input(s)"):
            for n, inp in enumerate(samples):
                ip, wp = chk / f"in{n}.json", chk / f"w{n}.json"
                ip.write_text(json.dumps({"input_data": inp}))
                try:
                    ez.gen_witness(str(ip), str(compiled_p), str(wp))
                except Exception as e:
                    bad_.append(f"sample {n + 1}: gen_witness failed: {str(e)[:200]}")
                    continue
                w = json.loads(wp.read_text())
                mn, mx = w.get("min_lookup_inputs"), w.get("max_lookup_inputs")
                if mn is not None and mx is not None:
                    lo_ = mn if lo_ is None else min(lo_, mn)
                    hi_ = mx if hi_ is None else max(hi_, mx)
                rng_ = max(rng_, int(w.get("max_range_size") or 0))
                try:
                    ok = bool(ez.mock(str(wp), str(compiled_p)))
                    e_txt = "mock returned False"
                except Exception as e:
                    ok, e_txt = False, " ".join(str(e).split())[:200]
                if not ok:
                    bad_.append(f"sample {n + 1}: mock failed: {e_txt}")
        for f in chk.iterdir():
            f.unlink()
        chk.rmdir()
        return lo_, hi_, rng_, bad_

    # ---- manual calibration of the lookup range (no ezkl calibrate) ----
    # The lookup tables (log, exp, erf, ...) cover the integer inputs lookup_range.
    # Start with ezkl's default, as the original circuit files do; if the sample
    # witnesses use inputs outside it, widen it to what they use plus a margin,
    # compile again and check again.
    for attempt in (1, 2):
        with Stage(f"compile at logrows {k}", watch=[compiled_p]):
            ez.compile_circuit(str(onnx_p), str(compiled_p), str(settings_p))
        cur = tuple(json.loads(settings_p.read_text())["run_args"]["lookup_range"])
        seen_lo, seen_hi, seen_rng, bad = check_samples(
            "check" if attempt == 1 else "check again")
        covered = seen_lo is None or (cur[0] <= seen_lo and seen_hi <= cur[1])
        if seen_lo is not None:
            log(f"    lookup inputs of the samples: [{seen_lo:,}, {seen_hi:,}]; lookup range "
                f"[{cur[0]:,}, {cur[1]:,}] ({'covers them' if covered else 'TOO NARROW'})")
        if covered or attempt == 2:
            break
        margin = max(2 ** scale, (seen_hi - seen_lo) // 10)    # 1.0 in value or 10 %
        new = (min(cur[0], seen_lo - margin), max(cur[1], seen_hi + margin))
        log(f"    lookup range set to [{new[0]:,}, {new[1]:,}] (sample inputs + "
            f"{margin:,} margin; = [{new[0] / 2 ** scale:.4g}, {new[1] / 2 ** scale:.4g}] in "
            f"values); compiling again")
        st_ = json.loads(settings_p.read_text())
        st_["run_args"]["lookup_range"] = list(new)
        settings_p.write_text(json.dumps(st_))
    if bad:
        raise NotBuiltError(f"{out_dir.name}: the sample inputs do not pass witness + mock "
                            f"with SCALE {scale}, LOGROWS {k}, DECOMP {decomp[0]} x {decomp[1]}; "
                            f"nothing was set up:\n  - " + "\n  - ".join(bad))
    log("    samples: witness + mock ok")

    srs = zk_ensure_srs(srs_dir, k, dev_srs, log)
    try:
        with Stage(f"setup: proving key + verifying key at logrows {k}", watch=[pk_p, vk_p]):
            ez.setup(str(compiled_p), str(vk_p), str(pk_p), srs_path=str(srs))
        st_dir = out_dir / "_selftest"
        st_dir.mkdir(exist_ok=True)
        (st_dir / "input.json").write_text(json.dumps({"input_data": selftest_input}))
        ez.gen_witness(str(st_dir / "input.json"), str(compiled_p), str(st_dir / "w.json"))
        with Stage(f"self-test: prove at logrows {k}", watch=[st_dir / "p.json"]):
            ez.prove(str(st_dir / "w.json"), str(compiled_p), str(pk_p),
                     str(st_dir / "p.json"), srs_path=str(srs))
        with Stage("self-test: verify", brief=True):
            if not ez.verify(str(st_dir / "p.json"), str(settings_p), str(vk_p),
                             srs_path=str(srs)):
                raise RuntimeError("verify returned False")
        for f in st_dir.iterdir():
            f.unlink()
        st_dir.rmdir()
    except NotBuiltError:
        raise
    except Exception as e:
        raise NotBuiltError(f"{out_dir.name}: setup / self-test failed at LOGROWS {k}: "
                            f"{str(e)[:300]}. Its rows fit from logrows {need_rows}; "
                            f"change LOGROWS (or DECOMP) in the bash file.")
    st = json.loads(settings_p.read_text())
    return {"logrows": k, "lookup_range": st["run_args"]["lookup_range"],
            "decomp": list(decomp), "tested": True,
            "lookup_inputs_seen": [seen_lo, seen_hi], "max_range_size_seen": seen_rng,
            "num_rows": st.get("num_rows"), "scale": scale, "calibrated": "manual",
            "scale_rebase_multiplier": st["run_args"].get("scale_rebase_multiplier"),
            "model_input_scales": st.get("model_input_scales"),
            "model_output_scales": st.get("model_output_scales"),
            "build_seconds": round(time.perf_counter() - t0, 1)}


# --------------------------------------------------------------------------- #
# Witness, mock, prove, verify
# --------------------------------------------------------------------------- #
def zk_gen_witness(input_obj, input_p, compiled_p, witness_p):
    ez = _ezkl()
    Path(input_p).write_text(json.dumps({"input_data": input_obj}))
    t0 = time.perf_counter()
    try:
        with Stage(f"witness {Path(witness_p).name}", brief=True):
            ez.gen_witness(str(input_p), str(compiled_p), str(witness_p))
    except Exception as e:
        raise WitnessError(f"gen_witness failed for {Path(input_p).name}: {e}")
    dt = time.perf_counter() - t0
    w = json.loads(Path(witness_p).read_text())
    outs = [[ez.felt_to_int(x) for x in t] for t in w["outputs"]]
    return outs, dt


def zk_mock(witness_p, compiled_p):
    try:
        with Stage(f"mock {Path(witness_p).name}", brief=True):
            return bool(_ezkl().mock(str(witness_p), str(compiled_p)))
    except Exception:
        return False


# child process of one proof: imports ezkl only (not torch), so its memory is the proof's
_PROVE_CHILD = ("import sys, ezkl; ezkl.prove(sys.argv[1], sys.argv[2], sys.argv[3], "
                "sys.argv[4], srs_path=sys.argv[5])")


def zk_prove(witness_p, compiled_p, pk_p, proof_p, srs_p, isolate=True):
    """Prove (with a start line, heartbeat and end line in the log)."""
    with Stage(f"prove {Path(proof_p).name}", watch=[proof_p]):
        return _zk_prove(witness_p, compiled_p, pk_p, proof_p, srs_p, isolate)


def _zk_prove(witness_p, compiled_p, pk_p, proof_p, srs_p, isolate=True):
    """Prove; returns {seconds, cpu_pct, peak_rss_mb}. With isolate=True the
    proof runs in a child process and that process is sampled every 50 ms."""
    if not isolate:
        proc = psutil.Process()
        cpu0 = proc.cpu_times()
        t0 = time.perf_counter()
        try:
            _ezkl().prove(str(witness_p), str(compiled_p), str(pk_p), str(proof_p),
                          srs_path=str(srs_p))
        except Exception as e:
            raise ProveError(f"prove failed for {Path(witness_p).name}: {e}")
        wall = time.perf_counter() - t0
        cpu1 = proc.cpu_times()
        cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
        rss_ = proc.memory_info().rss / 2 ** 20
        return {"seconds": wall, "cpu_pct": 100 * cpu / max(wall, 1e-9),
                "peak_rss_mb": rss_, "rss_mean_mb": rss_, "rss_var_mb": 0.0}
    cmd = [sys.executable, "-c", _PROVE_CHILD, str(witness_p), str(compiled_p),
           str(pk_p), str(proof_p), str(srs_p)]
    t0 = time.perf_counter()
    p = psutil.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=os.environ.copy())
    peak, cpu, samples = 0.0, 0.0, []
    while p.poll() is None:
        try:
            rss_ = p.memory_info().rss / 2 ** 20
            samples.append(rss_)
            peak = max(peak, rss_)
            ct = p.cpu_times()
            cpu = ct.user + ct.system + ct.children_user + ct.children_system
        except psutil.Error:
            pass
        time.sleep(0.05)
    wall = time.perf_counter() - t0
    out, err = p.communicate()
    if p.returncode != 0 or not Path(proof_p).is_file():
        msg = (err or out).decode(errors="replace").strip()[-400:]
        if p.returncode in (-9, 137):
            msg = (f"proving process killed (signal 9, peak {peak:.0f} MB): most likely out "
                   f"of memory. Free memory, run 'sign' in its own call, or lower the "
                   f"circuit size. {msg}")
        raise ProveError(f"prove failed for {Path(witness_p).name} "
                         f"(exit {p.returncode}): {msg}")
    arr = np.array(samples or [peak])
    return {"seconds": wall, "cpu_pct": 100 * cpu / max(wall, 1e-9), "peak_rss_mb": peak,
            "rss_mean_mb": float(arr.mean()),
            "rss_var_mb": float(arr.var(ddof=1)) if len(arr) > 1 else 0.0}


def zk_verify(proof_p, settings_p, vk_p, srs_p):
    t0 = time.perf_counter()
    try:
        with Stage(f"verify {Path(proof_p).name}", brief=True):
            ok = bool(_ezkl().verify(str(proof_p), str(settings_p), str(vk_p),
                                     srs_path=str(srs_p)))
    except Exception:
        ok = False
    return ok, time.perf_counter() - t0


def zk_instances(proof_p):
    return [x.lower() for x in json.loads(Path(proof_p).read_text())["instances"][0]]


def zk_hash_zero(scale):
    ez = _ezkl()
    return ez.poseidon_hash([ez.float_to_felt(0.0, scale)])[0].lower()


def zk_felt_to_float(felt, scale):
    return float(_ezkl().felt_to_float(felt, scale))


def zk_float_to_felt(x, scale):
    return _ezkl().float_to_felt(float(x), scale)


# ===========================================================================
# Security: secret nonce, salted data hashes, data commitment, trusted verify
# ===========================================================================
# Nonce and salt elements are integers in [-2^23, 2^23) / 2^SCALE_C0: exact in float32
# (ezkl reads inputs as float32) at every scale, and 3 x 24 = 72 secret bits each.
SALT_LEN = 3                 # salt elements appended to each private data input of C0
_SECRET_HALF = 2 ** 23
PUBLISHED = "published"      # folder for what the prover publishes (pins, commitments)

# sha256 of the public KZG SRS (https://kzg.ezkl.xyz/kzg<k>.srs, the files in the shared
# SRS folder's SHA256SUMS). verify and sign accept no other SRS unless DEV_SRS=yes.
PUBLIC_SRS_SHA256 = {
    17: "41509f380362a8d14401c5ae92073154922fe23e45459ce6f696f58607655db7",
    18: "d0148475717a2ba269784a178cb0ab617bc77f16c58d4a3cbdfe785b591c7034",
    19: "d1a1655b4366a766d1578beb257849a92bf91cb1358c1a2c37ab180c5d3a204d",
    20: "54ef75911da76d7a6b7ea341998aaf66cb06c679c53e0a88a4fe070dd3add963",
    21: "486e044cf98704e07f41137d2b89698dc03d1fbf34d13b60902fea19a6013b4b",
    22: "1ee9b4396db3e4e2516ac5016626ab6ba967f091d5d23afbdb7df122a0bb9d0c",
    23: "748e48b9b6d06f9c82d26bf551d0af43ee2e801e4be56d7ccb20312e267fd1d6",
    24: "f94fa4afa2f5147680f907d4dd96a8826206c26bd3328cd379feaed614b234de",
    25: "dec49a69893fbcd66cd06296b2d936a6aceb431c130b2e52675fe4274b504f57",
}
_SRS_OK = set()


def _secret_ints(b, n=3):
    return [int.from_bytes(b[4 * i:4 * i + 4], "big") % (2 * _SECRET_HALF) - _SECRET_HALF
            for i in range(n)]


def make_nonce(cfg, run_id, ds, test):
    """Nonce hashed with every linked value (f_ref = (stat, nonce), k_ref = (df, nonce)).
    NONCE=secret (default): 3 random integers from the operating system (secrets), kept
    only in the run's private input files, so nobody can find stat or df by hashing
    candidate values. NONCE=seed: from SEED, the run id and the test (reproducible, for
    tests only: SEED is written to run_config.json, so the nonce is not secret)."""
    if cfg.nonce == "seed":
        ints = _secret_ints(hashlib.sha256(f"{cfg.seed}|{run_id}|{ds}|{test}".encode()).digest())
    else:
        ints = [secrets.randbelow(2 * _SECRET_HALF) - _SECRET_HALF for _ in range(3)]
    return [i / 2 ** cfg.scale for i in ints]


def salt_key(cfg, create=False):
    """The prover's secret salt key (SALT_KEY, default private/salt.key). Made once with
    32 random bytes (mode 600) when create=True. Never published, zipped or copied into
    the Docker image: without it nobody can test a guessed dataset against C0's hashes."""
    p = cfg.salt_key
    if not p.is_file():
        if not create:
            raise DataError(f"SALT_KEY {p} not found (the prover's secret salt key; it is made "
                            f"by run or commit)")
        p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_hex(32).encode() + b"\n")
        os.close(fd)
        log(f"  new secret salt key {p}: keep it private and back it up (without it the "
            f"committed data hashes cannot be made again)")
    k = p.read_bytes().strip()
    if len(k) < 32:
        raise SettingError(f"SALT_KEY {p} holds {len(k)} bytes; at least 32 are needed")
    return k


def data_salt(key, ds_tag, test, name, scale):
    """SALT_LEN salt elements for one private data input of one test: HMAC-SHA256 of the
    secret key with 'dataset@version|test|input', so the same data, test and key always
    give the same salted hash (commit before run, run, verify) and other keys cannot."""
    b = hmac.new(key, f"{ds_tag}|{test}|{name}".encode(), hashlib.sha256).digest()
    return [i / 2 ** scale for i in _secret_ints(b, SALT_LEN)]


def felt_hash(values, scale):
    """Poseidon hash of one input tensor exactly as C0 publishes it (input visibility
    'hashed': the tensor's field elements at C0's scale, flattened)."""
    ez = _ezkl()
    # ezkl reads inputs as float32 (a float64 value within ~1e-7 of a half grid step rounds
    # the other way), so hash the float32 value exactly as the witness does
    return ez.poseidon_hash([ez.float_to_felt(float(np.float32(v)), scale)
                             for v in values])[0].lower()


def check_srs(srs_p, k, dev_srs):
    """The SRS a proof is verified with must be the public one (sha256 above); a locally
    made SRS (DEV_SRS=yes, insecure) is accepted only when the verifier sets DEV_SRS=yes."""
    if dev_srs or str(srs_p) in _SRS_OK:
        return
    want = PUBLIC_SRS_SHA256.get(int(k))
    if want is None:
        raise VerifyError(f"no public sha256 is known for kzg{k}.srs")
    if not Path(srs_p).is_file():
        raise VerifyError(f"SRS {srs_p} not found; download it with 'bash {BASH} srs'")
    have = sha256_file(srs_p)
    if have != want:
        raise VerifyError(f"{srs_p} is not the public kzg{k}.srs (sha256 {have[:16]}..., "
                          f"public {want[:16]}...); a proof checked with it proves nothing")
    _SRS_OK.add(str(srs_p))


def load_pins(cfg):
    if cfg.pinned_vk is None:
        return None
    if not cfg.pinned_vk.is_file():
        raise VerifyError(f"PINNED_VK {cfg.pinned_vk} not found")
    return read_json(cfg.pinned_vk)


def trusted_circuits(cfg, used, expected):
    """Circuits the verifier trusts. used = {key: folder} written by the prover in the
    run's state.json; expected = {key: folder} planned from the VERIFIER's own settings
    and code (folder names are fingerprints of the code and every circuit setting). Each
    circuit is taken from the verifier's ARTIFACTS_DIR, never from the prover's paths;
    its vk must match its manifest (and PINNED_VK if given), and its SRS must be the
    public one. Returns {key: local folder}."""
    pins = load_pins(cfg)
    out, bad = {}, []
    for key, v in used.items():
        label = Path(v).name
        exp = expected.get(key)
        if exp is None or exp.name != label:
            bad.append(f"{key}: the run used {label}; these settings and code give "
                       f"{exp.name if exp is not None else 'no such circuit'}")
            continue
        man = require(exp)
        ensure_keys(exp, cfg)
        vk_sha = sha256_file(exp / "vk.key")
        if vk_sha != man["vk_sha256"]:
            bad.append(f"{key}: vk.key of {label} does not match its manifest")
        if pins is not None:
            pin = (pins.get("circuits") or {}).get(label)
            if pin is None or pin.get("vk_sha256") != vk_sha:
                bad.append(f"{key}: the vk of {label} is not the one pinned in {cfg.pinned_vk}")
        k = int(man["logrows"])
        check_srs(zk_srs_path(cfg.srs_dir, k), k, cfg.dev_srs)
        if pins is not None and str(k) in (pins.get("srs") or {}) and not cfg.dev_srs:
            if pins["srs"][str(k)] != PUBLIC_SRS_SHA256.get(k):
                bad.append(f"PINNED_VK names an SRS kzg{k} that is not the public one")
        out[key] = exp
    if bad:
        raise VerifyError("the run's circuits are not the verifier's (give the settings the "
                          "run was made with, listed in its run_config.json, and build):\n  - "
                          + "\n  - ".join(bad))
    if cfg.dev_srs:
        log("  WARNING: DEV_SRS=yes: proofs are checked with a locally made SRS (insecure)")
    return out


def pin(cfg, expected):
    """Write published/pinned_vk.json: the vk sha256 of every circuit these settings
    build, and the public SRS sha256 they use. A verifier gives it as PINNED_VK."""
    out = {"made_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "package": BASH, "versions": zk_versions(), "circuits": {}, "srs": {}}
    for key, d in expected.items():
        man = require(d)
        ensure_keys(d, cfg)
        k = int(man["logrows"])
        check_srs(zk_srs_path(cfg.srs_dir, k), k, cfg.dev_srs)
        out["circuits"][d.name] = {"key": key, "vk_sha256": sha256_file(d / "vk.key"),
                                   "settings_sha256": man["settings_sha256"], "logrows": k}
        out["srs"][str(k)] = (sha256_file(zk_srs_path(cfg.srs_dir, k)) if cfg.dev_srs
                              else PUBLIC_SRS_SHA256[k])
    path = cfg.root / PUBLISHED / "pinned_vk.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    log(f"pin: {len(out['circuits'])} circuit(s) -> {path}")
    for label, v in out["circuits"].items():
        log(f"  {label}: vk sha256 {v['vk_sha256']}")
    return path


def write_commitment(cfg, tests, settings):
    """published/commitment_<date>.json: per test the salted Poseidon hash of every
    private data input exactly as C0 will publish it, with the dataset's sha256. Publish
    it (or its sha256) BEFORE the analysis; verify with DATA_COMMITMENT=<file> then
    checks that every proof hashed exactly the committed data."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = {"made_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "package": BASH, "settings": settings, "tests": tests,
           "note": "hashes are salted with the prover's secret key (not published): they "
                   "reveal nothing about the data, and bind every later proof to it"}
    path = cfg.root / PUBLISHED / f"commitment_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    log(f"commit: {len(tests)} test(s) -> {path}")
    log(f"  sha256 of the file (publish it, e.g. in a preregistration): {sha256_file(path)}")
    return path


def load_commitment(cfg):
    if cfg.data_commitment is None:
        return None
    if not cfg.data_commitment.is_file():
        raise VerifyError(f"DATA_COMMITMENT {cfg.data_commitment} not found")
    c = read_json(cfg.data_commitment)
    c["_file"] = cfg.data_commitment.name
    return c


def commitment_links(com, cid, c0, idx):
    """[(check, ok)]: C0's hashed data inputs (instances idx = {input name: index}) equal
    the committed hashes of test cid. [] when no DATA_COMMITMENT is given."""
    if com is None:
        return []
    e = (com.get("tests") or {}).get(cid)
    if e is None:
        return [(f"test {cid} is in the data commitment {com['_file']}", False)]
    return [(f"C0.{n} == committed hash ({com['_file']})", c0[i] == e["hashes"].get(n))
            for n, i in idx.items()]


def salt_control(rdir, ch, stem, idx, scale):
    """Negative control: a guessed dataset cannot be confirmed from C0's proof. The hash
    of each private data input WITHOUT its salt (what anyone who guessed the data could
    compute) must differ from C0's published hash. Uses the run's private input file
    (skipped where it is not there, e.g. for an outside verifier)."""
    inp = Path(rdir) / "input" / f"{stem}.input.json"
    proof = Path(rdir) / "proofs" / f"{stem}.proof.json"
    if not inp.is_file() or not proof.is_file():
        return []
    d, c0 = read_json(inp)["input_data"], zk_instances(proof)
    out = []
    for n, i in idx.items():
        same = c0[i] == felt_hash(d[i][:-SALT_LEN], scale)
        out.append({"control": f"hash of {n} of {ch['id']} without the salt vs C0.{n}",
                    "pass": not same, "detail": "differs (the published hash is salted)"
                    if not same else "EQUAL: the data hash is not salted"})
    return out



# ===========================================================================
# C0 wrapper: outputs the chain needs + one gate
# ===========================================================================

C0_OUTPUT_NAMES = ["f_ref_t", "k_ref_t", "gate", "t", "s_ref"]
C0_INPUT_NAMES = ["data_points_1", "data_len_1", "data_points_2", "data_len_2", "nonce"]


class C0Link(nn.Module):
    """The original C0 unchanged inside; publishes (all hashed):
      f_ref = (|t| capped at X_MAX, nonce)   -> C2's x_in
      k_ref = (df = n1 + n2 - 2, nonce)      -> C1's k_in
      gate  = sum |diff1| + sum |diff2| + sum_j |n_j - round(n_j)| + relu(2 - n_j)
              + relu(n_j - N_j_MAX)
              (both paddings must be 0, n1 and n2 whole numbers in [2, N_MAX]);
              must hash to hash(0)
      |t|   (uncapped, for the results table only)
      s_ref = sgn t in {-1, 0, +1}, WITHOUT the nonce (appended last)
    The nonce makes the hashed |t| and df impossible to find by trying values. Each sample
    carries SALT_LEN secret salt elements after its padding: they are hashed with the data
    (input visibility 'hashed') and cut off here, so C0 sees only the data.
    s_ref has no nonce on purpose: it has 3 possible values and is meant to be public
    (with the public two-sided p it reveals no more than a one-sided p does);
    check_chain compares it with hash(-1), hash(0), hash(+1).

    Where the sign comes from: C0 outputs only |t| (no signed value, no valid mask),
    so C0Link takes the sign of the numerator mean(A_1) - mean(A_2) from C0's OWN masked
    data: data_j = data_points_j + diff_j (= C0's data_points_j * valid_mask_j, since C0's
    diff_j = data_j - data_points_j), and n_j = data_len_j (the gate forces n_j to be a
    whole number in [2, N_j_MAX], where C0's own count sum(idx < n_j) equals n_j). Since
    n1, n2 > 0,
        sgn(mean1 - mean2) = sgn(d),  d = sum1 * n2 - sum2 * n1
    (no division). The values are on the 2^-scale grid and n_j are whole numbers, so d
    is an exact multiple of G = 2^-scale. With
        pos = G - relu(G - relu(d)),   neg = G - relu(G - relu(-d))
    (pos = min(relu(d), G): G if d >= G, 0 if d <= 0), sgn = 2^scale (pos - neg) is
    exactly -1, 0 or +1, also in float32 PyTorch for any |d| >= G. Only the sign; no new
    statistic. A d off the grid (0 < |d| < G) would give a fraction whose hash matches
    no sign: check_chain rejects it.
    scale = SCALE_C0 (the grid of the inputs); None = 0 (G = 1, whole numbers only)."""

    def __init__(self, inner, n1_max, n2_max, x_cap=None, scale=None):
        super().__init__()
        self.inner = inner
        self.x_cap = x_cap
        self.n1_max, self.n2_max = int(n1_max), int(n2_max)
        self.register_buffer("GSTEP", torch.tensor(2.0 ** -(scale or 0), dtype=torch.float32))
        self.register_buffer("KGRID", torch.tensor(2.0 ** (scale or 0), dtype=torch.float32))
        self.register_buffer("N1MAX", torch.tensor(float(n1_max), dtype=torch.float32))
        self.register_buffer("N2MAX", torch.tensor(float(n2_max), dtype=torch.float32))
        self.register_buffer("TWO", torch.tensor(2.0, dtype=torch.float32))
        if x_cap is not None:
            self.register_buffer("XCAP", torch.tensor(float(x_cap), dtype=torch.float32))

    def forward(self, data_points_1, data_len_1, data_points_2, data_len_2, nonce):
        data_points_1 = data_points_1[:, :self.n1_max]        # drop the salts
        data_points_2 = data_points_2[:, :self.n2_max]
        t_stat, k_in, _mask, diff1, diff2 = self.inner(
            data_points_1, data_len_1, data_points_2, data_len_2)
        a = lambda v: torch.relu(v) + torch.relu(-v)          # |v|
        n1, n2 = data_len_1.reshape(1, 1), data_len_2.reshape(1, 1)
        gate = (a(diff1).sum(dim=1, keepdim=True) + a(diff2).sum(dim=1, keepdim=True)
                + a(n1 - torch.round(n1)) + a(n2 - torch.round(n2))
                + torch.relu(self.TWO - n1) + torch.relu(self.TWO - n2)
                + torch.relu(n1 - self.N1MAX) + torch.relu(n2 - self.N2MAX))
        x = t_stat.reshape(1, 1)
        # C2 reads its input as float32: a |t| field element above 2^24 is not exact
        # there and the hash link would break. C2 clips at X_MAX anyway, so capping here
        # does not change p.
        x_link = x - torch.relu(x - self.XCAP) if self.x_cap is not None else x
        nn_ = nonce.reshape(1, 3)
        f_ref = torch.cat([x_link, nn_], dim=1)
        k_ref = torch.cat([k_in.reshape(1, 1).to(torch.float32), nn_], dim=1)
        # sign of mean(A_1) - mean(A_2), from C0's masked data and n_j (see above)
        s1 = (data_points_1 + diff1).sum(dim=1, keepdim=True)
        s2 = (data_points_2 + diff2).sum(dim=1, keepdim=True)
        d = s1 * n2 - s2 * n1                    # exact multiple of G, no division
        r, g = torch.relu, self.GSTEP
        pos = g - r(g - r(d))                    # min(relu(d), G)
        neg = g - r(g - r(-d))                   # min(relu(-d), G)
        s_ref = (pos - neg) * self.KGRID
        return f_ref, k_ref, gate, x, s_ref


# ===========================================================================
# Hash consistency C0 -> C1 -> C2 (from verified proofs)
# ===========================================================================
C0_DATA = {"data_points_1": 0, "data_points_2": 2}   # hashed (salted) data inputs
C0_IN = 5                        # hashed inputs: data 1, n1, data 2, n2, nonce
C0_F = {"t": C0_IN}
C0_K = {"t": C0_IN + 1}
C0_GATE = C0_IN + 2
C0_T, C0_S = C0_IN + 3, C0_IN + 4    # |t| (table only), s_ref = hash(sgn t) (last)
SIGNS = (1, 0, -1)
C1_K_IN, C1_A_REF, C1_VIOL = 0, 2, 3
C2_LMS, C2_X, C2_P = 0, 1, 2


def zk_hash_value(x, scale):
    ez = _ezkl()
    return ez.poseidon_hash([ez.float_to_felt(float(x), scale)])[0].lower()


_SIGN_HASHES = {}


def zk_sign_hashes(scale):
    """{+1: hash(+1), 0: hash(0), -1: hash(-1)} at C0's output scale, computed as the
    gate's hash(0) is (Poseidon of one field element)."""
    if scale not in _SIGN_HASHES:
        _SIGN_HASHES[scale] = {s: zk_hash_value(float(s), scale) for s in SIGNS}
    return _SIGN_HASHES[scale]


def sign_of(c0, h_sign):
    """sgn t from C0's verified s_ref instance: +1, 0 or -1 by exact field-element
    equality with hash(+1), hash(0), hash(-1); None if it matches none (reject)."""
    if len(c0) <= C0_S:
        return None
    return next((s for s in SIGNS if c0[C0_S] == h_sign[s]), None)


def one_sided(p_two, sgn):
    """(p_upper, p_lower) from the verified two-sided p and the verified sign of t:
    p_upper (H1: mean A_1 > mean A_2) = p_two/2 if sgn = +1, 1 - p_two/2 if -1, 0.5 if 0;
    p_lower = 1 - p_upper. p_two is on the 2^-scale grid, so p_two/2 and 1 - p_two/2
    are exact in float64 (no rounding added). (None, None) if p_two or sgn is missing."""
    if p_two is None or sgn not in SIGNS:
        return None, None
    half = p_two / 2.0
    pu = half if sgn == 1 else (1.0 - half if sgn == -1 else 0.5)
    return pu, 1.0 - pu


def tail_p(p_two, sgn, tail):
    """p of one tail: two = p_two; upper / lower from one_sided (None if unknown)."""
    if tail == "two":
        return p_two
    pu, pl = one_sided(p_two, sgn)
    return pu if tail == "upper" else pl


def check_chain(effect, c0, c1, c2, h0, h_sign=None):
    """Return [(check, ok)] for one test; c0/c1/c2 are instance lists;
    h_sign = zk_sign_hashes(scale) (C0's s_ref must be one of them)."""
    out = [
        ("C0.gate == hash(0)", c0[C0_GATE] == h0),
        ("C1.viol == hash(0)", c1[C1_VIOL] == h0),
        ("C0.k_ref == C1.k_in", c0[C0_K[effect]] == c1[C1_K_IN]),
        ("C1.a_ref == C2.lms_claim", c1[C1_A_REF] == c2[C2_LMS]),
        ("C0.f_ref == C2.x_in", c0[C0_F[effect]] == c2[C2_X]),
    ]
    if h_sign is not None:
        out.append(("C0.s_ref in {hash(-1), hash(0), hash(+1)} (sign of t)",
                    sign_of(c0, h_sign) is not None))
    return out


# ===========================================================================
# Result files
# ===========================================================================
RESULT_COLS = [
    "dataset", "dataset_version", "test", "tail", "A_1", "A_2", "n1", "n2", "df",
    "t_signed_scipy", "t_sign", "t_scipy", "t_zkp", "abs_err_t", "lam", "mu", "sigma",
    "p_scipy", "p_upper_scipy", "p_zkp", "abs_err_p",
    "p_zkp_verified", "verified", "hashes_consistent", "note",
    "data_sha256", "raw_sha256"]

# the original artifact_timings_t layout first, then the extra columns
TIMING_COLS = [
    "n1_max", "n2_max", "n_lookup", "input_scale", "variant",
    "data_size_1", "data_size_2", "Timming",
    "c0_gen_witness", "c0_prove", "c0_verify",
    "c0_gen_witness_cpu_pct", "c0_gen_witness_rss_mean_mb", "c0_gen_witness_rss_var_mb",
    "c0_prove_cpu_pct", "c0_prove_rss_mean_mb", "c0_prove_rss_var_mb",
    "c0_verify_cpu_pct", "c0_verify_rss_mean_mb", "c0_verify_rss_var_mb",
    "c0_pk_mb", "c0_vk_mb",
    "c1_gen_witness", "c1_prove", "c1_verify",
    "c1_gen_witness_cpu_pct", "c1_gen_witness_rss_mean_mb", "c1_gen_witness_rss_var_mb",
    "c1_prove_cpu_pct", "c1_prove_rss_mean_mb", "c1_prove_rss_var_mb",
    "c1_verify_cpu_pct", "c1_verify_rss_mean_mb", "c1_verify_rss_var_mb",
    "c1_pk_mb", "c1_vk_mb",
    "c2_gen_witness", "c2_prove", "c2_verify",
    "c2_gen_witness_cpu_pct", "c2_gen_witness_rss_mean_mb", "c2_gen_witness_rss_var_mb",
    "c2_prove_cpu_pct", "c2_prove_rss_mean_mb", "c2_prove_rss_var_mb",
    "c2_verify_cpu_pct", "c2_verify_rss_mean_mb", "c2_verify_rss_var_mb",
    "c2_pk_mb", "c2_vk_mb",
    "scipy_pvalue", "zkp_pvalue", "abs_error_pvalue",
    "total_time",
    # extras
    "dataset", "dataset_version", "test", "c1_mode", "p_formula", "c0_prove_peak_mb",
    "c1_prove_peak_mb", "c2_prove_peak_mb", "c0_logrows", "c1_logrows", "c2_logrows",
    "scale_c0", "scale_c1", "scale_c2"]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.10g}"
    return "" if v is None else v


def write_csv(path, cols, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])
    os.replace(tmp, path)


def write_table(path_csv, cols, rows):
    """results / timings: the .csv (scripts) and the same table as .xlsx (Excel)."""
    write_csv(path_csv, cols, rows)
    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = Path(path_csv).stem
    ws.append(cols)
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            if isinstance(v, str):
                try:
                    v = float(v) if v not in ("", "yes", "no") and not v[0].isalpha() else v
                except (ValueError, IndexError):
                    pass
            vals.append(v)
        ws.append(vals)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    out = Path(path_csv).with_suffix(".xlsx")
    tmp = out.with_name(out.stem + ".tmp.xlsx")
    wb.save(tmp)
    os.replace(tmp, out)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


# ===========================================================================
# Steps: build / run / sign / verify
# ===========================================================================
def log(msg):
    """Every line carries the time, so the log shows where the code is and since when."""
    stamp = time.strftime("%H:%M:%S")
    print("\n".join(f"[{stamp}] {line}" if line.strip() else line
                    for line in str(msg).split("\n")), flush=True)


# --------------------------------------------------------------------------- #
# Progress of long steps: a start line, a heartbeat while it runs, an end line
# --------------------------------------------------------------------------- #
HEARTBEAT_S = 60            # set from the HEARTBEAT setting in main()


def _gb(nbytes):
    return f"{nbytes / 2 ** 30:.2f} GB"


# The heartbeat runs in a small fresh Python process (psutil only, ~20 MB), started
# with subprocess -- never forked from the runner, whose memory (torch, keys) a fork
# would keep alive. It ends when the runner closes its stdin.
_HEARTBEAT_CODE = r"""
import os, sys, time, select, psutil
pid, every, what, peak_file = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
watch = sys.argv[5:]
me = os.getpid()
gb = lambda n: f"{n / 2 ** 30:.2f} GB"
def rss_tree(p):
    t = 0
    for q in [p] + p.children(recursive=True):
        if q.pid == me:
            continue
        try:
            t += q.memory_info().rss
        except psutil.Error:
            pass
    return t
try:
    t0, next_at, peak = time.time(), every, 0
    proc = psutil.Process(pid)
    proc.cpu_percent(None)
    while True:
        r, _, _ = select.select([sys.stdin], [], [], min(max(every, 1.0), 2.0))
        if r and not sys.stdin.buffer.read1(1):
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                raise psutil.NoSuchProcess(pid)
            break                                    # runner closed stdin: stage ended
        rss = rss_tree(proc)
        peak = max(peak, rss)
        el = time.time() - t0
        if every > 0 and el >= next_at:
            next_at += every
            parts = [f"{int(el // 60)} min {int(el % 60):02d} s", f"RSS {gb(rss)}",
                     f"peak {gb(peak)}", f"CPU {proc.cpu_percent(None):.0f}%",
                     f"free RAM {gb(psutil.virtual_memory().available)}"]
            parts += [f"{os.path.basename(w)} {gb(os.path.getsize(w))}"
                      for w in watch if os.path.exists(w)]
            print(f"[{time.strftime('%H:%M:%S')}]       ... still {what}: " + ", ".join(parts),
                  flush=True)
except psutil.NoSuchProcess:
    el = time.time() - t0
    mem = psutil.virtual_memory()
    print(f"[{time.strftime('%H:%M:%S')}]       !!! the pipeline process ended DURING '{what}' "
          f"after {int(el // 60)} min {int(el % 60):02d} s (last RSS {gb(peak)}, machine RAM "
          f"{gb(mem.total)}). It was most likely killed for lack of memory: check with "
          f"'sudo dmesg -T | grep -i -E \"killed process|out of memory\" | tail'. Lower the "
          f"circuit size (e.g. DECOMP_C0=\"16 4\", smaller capacity) or use a machine with "
          f"more RAM.", flush=True)
except (psutil.Error, KeyboardInterrupt, OSError):
    pass
finally:
    try:
        open(peak_file, "w").write(str(peak))
    except Exception:
        pass
"""


class Stage:
    """with Stage("setup (pk, vk)", watch=[pk_p]):  ...
    Logs '> what' at the start, a heartbeat every HEARTBEAT seconds (elapsed, memory of
    the process and its children, CPU, free RAM, size of the files being written),
    and 'done in ... (peak ...)' or 'FAILED after ...' at the end.
    brief=True: no start line, and the end line only if it took >= 10 s."""

    def __init__(self, what, watch=(), brief=False):
        self.what, self.watch, self.brief = what, [str(w) for w in watch], brief

    def __enter__(self):
        import tempfile
        self.t0 = time.time()
        if not self.brief:
            log(f"    > {self.what}")
        self.mon = None
        if HEARTBEAT_S > 0:
            fd, self.peak_file = tempfile.mkstemp(prefix="heartbeat_", suffix=".txt")
            os.close(fd)
            try:
                self.mon = subprocess.Popen(
                    [sys.executable, "-c", _HEARTBEAT_CODE, str(os.getpid()), str(HEARTBEAT_S),
                     self.what, self.peak_file] + self.watch,
                    stdin=subprocess.PIPE, stdout=sys.stdout, stderr=subprocess.DEVNULL,
                    env={**os.environ, "PYTHONNOUSERSITE": "1"})
            except OSError:
                self.mon = None
        return self

    def __exit__(self, et, ev, tb):
        peak = ""
        if self.mon is not None:
            try:
                self.mon.stdin.close()
                self.mon.wait(10)
            except Exception:
                self.mon.kill()
            try:
                v = float(Path(self.peak_file).read_text() or 0)
                if v:
                    peak = f", peak RSS {_gb(v)}"
                os.unlink(self.peak_file)
            except (OSError, ValueError):
                pass
        dt = time.time() - self.t0
        took = f"{dt:.1f} s" if dt < 120 else f"{int(dt // 60)} min {int(dt % 60):02d} s"
        files = ", ".join(f"{os.path.basename(w)} {_gb(os.path.getsize(w))}"
                          for w in self.watch if os.path.exists(w))
        if et is None:
            if not self.brief or dt >= 10:
                log(f"      done in {took}{peak}" + (f" ({files})" if files else "")
                    + (f": {self.what}" if self.brief else ""))
        else:
            log(f"      FAILED after {took}{peak}: {self.what}: {str(ev)[:200]}")
        return False


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _code_sha(text):
    """sha256 of the code only: comments, docstrings and layout are ignored, so editing
    a comment does not change a circuit's fingerprint (and does not force a rebuild)."""
    import ast
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _src(*names):
    return {n: _code_sha((HERE / n).read_text()) for n in names}


def _mb(p):
    try:
        return Path(p).stat().st_size / 2 ** 20
    except OSError:
        return None


# =========================================================================== #
# Lookup table (the optimised method), accuracy
# =========================================================================== #
def table_name(n, n_mc, seed, method="mc", tail_points="all"):
    if method == "lab":
        return f"tabslab_n{n}_mc{n_mc}_seed{seed}_{tail_points}"
    if method == "tailopt":
        return f"tabsopt_n{n}_mc{n_mc}_seed{seed}_{tail_points}"
    return f"tabs_n{n}_mc{n_mc}_seed{seed}"


def _table_glob(cfg):
    """(glob, regex) of saved tables whose rows equal this one's (same method; for mc
    also the same N_MC and SEED)."""
    tag = f"_mc{cfg.n_mc}_seed{cfg.table_seed}_{_tail_points(cfg)}"
    if cfg.table_method in ("lab", "tailopt"):
        pre = "tabslab" if cfg.table_method == "lab" else "tabsopt"
        return f"{pre}_n*{tag}.csv", rf"{pre}_n(\d+)" + re.escape(tag)
    return (f"tabs_n*_mc{cfg.n_mc}_seed{cfg.table_seed}.csv",
            rf"tabs_n(\d+)_mc{cfg.n_mc}_seed{cfg.table_seed}")


def _tail_points(cfg):
    tp = str(cfg.raw.get("TAIL_POINTS", "all")).strip() or "all"
    if tp not in c1t.TAIL_SETS:
        raise SystemExit(f"TAIL_POINTS={tp!r}: use one of {sorted(c1t.TAIL_SETS)}")
    return tp


def _load_table(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def _save_table(path, tab, seconds, workers, n_mc, seed, method="mc"):
    tmp = path.with_suffix(".csv.tmp")
    np.savetxt(tmp, tab, delimiter=",", header="df,lam,mu,sigma", comments="",
               fmt=["%d", "%.17g", "%.17g", "%.17g"])
    os.replace(tmp, path)                    # complete file or none
    write_json(path.with_suffix(".json"), {
        "name": path.stem, "dist": "|t|", "df": [1, int(tab[-1, 0])], "rows": int(len(tab)),
        "columns": "df,lam,mu,sigma",
        "n_mc": n_mc, "seed": seed,
        "table_method": method,
        "method": ("Monte Carlo start (n_mc draws of |t(df)|, boxcox_normmax MLE, mean and sd "
                   "of the transformed draws), then Nelder-Mead on the log-MSE of "
                   "p = 1 - |erf(z/sqrt 2)| vs the two-sided p at the exact tail quantiles only "
                   "(TAIL_POINTS)") if method == "lab" else
                  ("fitted to C2's p: Monte Carlo start (n_mc draws of |t(df)|, boxcox_normmax "
                   "MLE, lambda 0.1 if |lambda0| < 1e-3, mean and sd of the transformed draws), "
                   "then Nelder-Mead on the log-MSE of p = 1 - Phi(z) vs P(|T| > x) at the "
                   "exact tail quantiles only (TAIL_POINTS)") if method == "tailopt" else
                  ("original make_unique_tuple_keys_values: n_mc draws of t(df) (scipy t.rvs, "
                   "random_state = np.random.default_rng(seed).integers(0, 2**31 - 1), one "
                   "per df in df order), |t| + 1e-12, boxcox_normmax MLE, mu = mean, "
                   "sigma = sd (ddof 1) of the transformed draws"),
        "seconds": seconds, "workers": workers, "numpy": np.__version__,
        "made_by": "run_setup_pro.py (circuit_c1.table_rows)",
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


def load_or_make_table(cfg, force=False):
    """TABLE_DIR/tabs_n<N_LOOKUP>_mc<N_MC>_seed<SEED>.csv: reused when present
    (REUSE_TABLE=yes); a larger table with the same N_MC and SEED is cut to its first
    N_LOOKUP rows (row df uses the df-th draw of the seed stream, so the rows are the same);
    a smaller one is extended. Returns (table [N_LOOKUP, 4], path)."""
    tdir = cfg.table_dir
    tdir.mkdir(parents=True, exist_ok=True)
    name = table_name(cfg.n_lookup, cfg.n_mc, cfg.table_seed, cfg.table_method, _tail_points(cfg))
    path = tdir / f"{name}.csv"
    start_tab = np.zeros((0, 4))
    if cfg.reuse_table and not force:
        if path.is_file():
            tab = _load_table(path)
            if len(tab) == cfg.n_lookup:
                log(f"  lookup table: reusing {path}")
                return tab, path
        cands = []
        pat, rx = _table_glob(cfg)
        for p in tdir.glob(pat):
            m = re.fullmatch(rx, p.stem)
            if m:
                cands.append((int(m.group(1)), p))
        bigger = sorted(c for c in cands if c[0] > cfg.n_lookup)
        if bigger:
            src = bigger[0][1]
            tab = _load_table(src)[:cfg.n_lookup]
            log(f"  lookup table: first {cfg.n_lookup} rows of {src.name}")
            _save_table(path, tab, 0.0, 0, cfg.n_mc, cfg.table_seed, cfg.table_method)
            return tab, path
        smaller = sorted((c for c in cands if c[0] < cfg.n_lookup), reverse=True)
        if smaller:
            start_tab = _load_table(smaller[0][1])
    start = len(start_tab) + 1
    log(f"  lookup table ({cfg.table_method}): making df {start}..{cfg.n_lookup}"
        + f" ({cfg.n_mc:,} draws each)" + " on "
        f"{cfg.table_workers} core(s)"
        + (f" (df 1..{start - 1} from a smaller saved table)" if start > 1 else ""))
    t0 = time.time()
    with Stage(f"lookup table rows {start}..{cfg.n_lookup}"):
        rows = c1t.table_rows(cfg.n_lookup, start, cfg.table_workers, log, cfg.n_mc,
                              cfg.table_seed, cfg.table_method, _tail_points(cfg))
    tab = np.vstack([start_tab, np.asarray(rows, dtype=np.float64).reshape(-1, 4)])
    _save_table(path, tab, time.time() - t0, cfg.table_workers, cfg.n_mc, cfg.table_seed,
                cfg.table_method)
    log(f"  saved {path}")
    return tab, path


def build_table(cfg, force=False):
    """The table + its accuracy file, in artifacts/table/<name>/."""
    tab, tab_p = load_or_make_table(cfg, force)
    adir = cfg.artifacts_dir / "table" / tab_p.stem
    acc_p = adir / f"table_accuracy_{cfg.p_formula}.csv"
    info = {"table": tab_p.name, "table_sha256": sha256_file(tab_p), "n_max": cfg.n_lookup,
            "lam": [float(tab[:, 1].min()), float(tab[:, 1].max())],
            "mu": [float(tab[:, 2].min()), float(tab[:, 2].max())],
            "sigma": [float(tab[:, 3].min()), float(tab[:, 3].max())]}
    if not acc_p.is_file() or force:
        adir.mkdir(parents=True, exist_ok=True)
        n = len(tab)
        pick = sorted({d for d in list(range(1, min(n, 60) + 1))
                       + [int(round(x)) for x in np.geomspace(1, n, 120)] if 1 <= d <= n})
        rows = c1t.accuracy(tab, pick, cfg.p_formula)
        write_csv(acc_p, list(rows[0].keys()), rows)
        log(f"  table accuracy ({len(pick)} df values, P_FORMULA={cfg.p_formula}): {acc_p}")
    rows = _read_rows(acc_p)
    for pu in ("0.1", "0.05", "0.01"):
        errs = np.array([float(r[f"rel_err_{pu}"]) for r in rows])
        info[f"rel_err_p{pu}"] = {"median": float(np.median(errs)),
                                  "p95": float(np.percentile(errs, 95)), "max": float(errs.max())}
    return tab, info


# =========================================================================== #
# Artifact plan (what run/sign expect) and manifests
# =========================================================================== #
def _taylor_K(cfg, info):
    lam_abs = max(abs(info["lam"][0]), abs(info["lam"][1])) * 1.1 + 0.01
    t_max = lam_abs * max(abs(math.log(cfg.x_min)), abs(math.log(cfg.x_max)))
    return c2m.taylor_order(t_max), t_max


def plan(cfg, info):
    vers = zk_versions()
    out = {}
    key = {"src": _src("circuit_c0_pooled.py"), "c0_link": _code_sha(inspect.getsource(C0Link)),
           "n": [cfg.n1_max, cfg.n2_max, cfg.n_lookup], "x_cap": cfg.x_max, "scale": cfg.scale,
           "decomp": cfg.decomp["C0"], "logrows": cfg.logrows["C0"], "v": vers,
           "dev_srs": cfg.dev_srs}
    out["C0"] = (cfg.artifacts_dir / "c0" /
                 f"pooled_n{cfg.n1_max}x{cfg.n2_max}_k{cfg.n_lookup}_s{cfg.scale}__{_sha(key)[:8]}")
    key = {"src": _src("circuit_c1.py"), "table_sha256": info["table_sha256"],
           "scale": cfg.scale_c1, "scale_in": cfg.scale, "decomp": cfg.decomp["C1"],
           "logrows": cfg.logrows["C1"], "v": vers, "dev_srs": cfg.dev_srs}
    out["C1"] = (cfg.artifacts_dir / "c1" /
                 f"table_n{cfg.n_lookup}_s{cfg.scale_c1}"
                 f"{'' if cfg.scale_c1 == cfg.scale else f'_from{cfg.scale}'}__{_sha(key)[:8]}")
    K, _ = _taylor_K(cfg, info)
    key = {"src": _src("circuit_c2.py"), "xmin": cfg.x_min, "xmax": cfg.x_max, "K": K,
           "formula": cfg.p_formula,
           "lms_range": [info["lam"], info["mu"], info["sigma"]], "scale": cfg.scale_c2,
           "scale_lms": cfg.scale_c1, "scale_x": cfg.scale, "decomp": cfg.decomp["C2"],
           "logrows": cfg.logrows["C2"], "v": vers, "dev_srs": cfg.dev_srs}
    out["C2"] = (cfg.artifacts_dir / "c2" /
                 f"pvalue_{cfg.p_formula}_s{cfg.scale_c2}_xmax{cfg.x_max:g}"
                 f"{'' if cfg.scale_c2 == cfg.scale == cfg.scale_c1 else f'_from{cfg.scale_c1}_{cfg.scale}'}"
                 f"__{_sha(key)[:8]}")
    return out


def require(path):
    m = Path(path) / "manifest.json"
    if not m.is_file():
        raise NotBuiltError(f"circuit {Path(path).name} is not built for these settings "
                            f"(a setting or the circuit code changed since the last build); "
                            f"run 'bash {BASH} build' first, or put build in STEPS")
    man = read_json(m)
    # pk.key / vk.key may be missing (removed by clean): build, run and sign make
    # them again with ezkl setup only (ensure_keys / zk_restore_pk)
    for f in ("settings.json", "network.compiled"):
        if not (Path(path) / f).is_file():
            raise NotBuiltError(f"{Path(path).name}: {f} missing; rebuild with --force")
    if (Path(path) / "vk.key").is_file() and \
            sha256_file(Path(path) / "vk.key") != man["vk_sha256"]:
        raise NotBuiltError(f"{Path(path).name}: vk.key does not match its manifest")
    return man


def _ready(path, cfg, force):
    """Built and usable: manifest present, not --force, and if CIRCUIT_TEST=yes the
    build was tested (a build made with CIRCUIT_TEST=no is built again with tests)."""
    m = Path(path) / "manifest.json"
    if force or not m.is_file():
        return False
    if cfg.circuit_test and read_json(m).get("tested") is False:
        log(f"  {Path(path).name}: built with CIRCUIT_TEST=no; building again with tests")
        return False
    ensure_keys(path, cfg)          # pk / vk removed by clean: setup only
    return True


def _manifest(path, facts, extra):
    path = Path(path)
    facts = dict(facts)
    facts.update(extra)
    facts["vk_sha256"] = sha256_file(path / "vk.key")
    facts["settings_sha256"] = sha256_file(path / "settings.json")
    facts["label"] = path.name
    facts["built_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    facts["versions"] = zk_versions()
    write_json(path / "manifest.json", facts)       # written last
    return facts


# =========================================================================== #
# build
# =========================================================================== #
_NONCE_MAX = [3.9375, -3.9375, 2.5]


def _c1_input(df, nonce, n_max, scale, scale_in):
    """C1 input: k_in as C0 hashed it (C0's field elements, written at C1's scale) and
    the one-hot row of df."""
    f = 2.0 ** (scale_in - scale)
    return [[float(x) * f for x in [df] + list(nonce)], c1t.one_hot(df, n_max)]


def build(cfg, force=False):
    log("build")
    tab, info = build_table(cfg, force)
    p = plan(cfg, info)
    nonce = _NONCE_MAX
    srs_dir = cfg.srs_dir
    built = {}

    # ---- C1 lookup table ----
    if _ready(p["C1"], cfg, force):
        log(f"  C1 {p['C1'].name}: up to date")
        built["C1"] = read_json(p["C1"] / "manifest.json")
    else:
        log(f"  C1 {p['C1'].name}: compiling (one-hot over {cfg.n_lookup:,} table rows)")
        model = c1t.LambdaLookupMask(tab, cfg.scale_c1, cfg.scale)
        dummy = (torch.ones(1, 4), torch.zeros(1, cfg.n_lookup))
        dfs = sorted({1, 2, max(1, cfg.n_lookup // 2), cfg.n_lookup})
        calib = [_c1_input(d, nonce, cfg.n_lookup, cfg.scale_c1, cfg.scale) for d in dfs]
        facts = zk_compile_circuit(model, dummy, c1t.C1_INPUT_NAMES, c1t.C1_OUTPUT_NAMES,
                                   p["C1"], cfg.scale_c1, cfg.decomp["C1"], "hashed", "hashed",
                                   calib[:-1], calib[-1], cfg.logrows["C1"],
                                   srs_dir, cfg.dev_srs, log, test=cfg.circuit_test)
        built["C1"] = _manifest(p["C1"], facts, {"circuit": "C1 lookup table (one-hot)",
                                                 "table": info})
        log(f"    logrows {facts['logrows']}")

    # ---- C2 p-value ----
    K, t_max = _taylor_K(cfg, info)
    if _ready(p["C2"], cfg, force):
        log(f"  C2 {p['C2'].name}: up to date")
        built["C2"] = read_json(p["C2"] / "manifest.json")
    else:
        log(f"  C2 {p['C2'].name}: compiling (series order K={K}, |lam log x| <= {t_max:.2f}, "
            f"x in [{cfg.x_min:g}, {cfg.x_max:g}])")
        model = c2m.C2PValue(cfg.x_min, cfg.x_max, K, cfg.scale_c2, cfg.scale_c1, cfg.scale,
                             formula=cfg.p_formula)
        f_lms = 2.0 ** (cfg.scale_c1 - cfg.scale_c2)   # sender field elements at C2's scale
        f_x = 2.0 ** (cfg.scale - cfg.scale_c2)
        dummy = (torch.ones(1, 6), torch.ones(1, 4))
        lam_a, mu_a, sig_a = tab[:, 1], tab[:, 2], tab[:, 3]
        pick = sorted({int(np.argmin(lam_a)), int(np.argmax(lam_a)), int(np.argmin(sig_a)),
                       int(np.argmax(np.abs(mu_a))), 0, len(tab) - 1})
        calib = []
        for k in pick:
            lms = [float(tab[k, j]) * f_lms for j in (1, 2, 3)] + [x * f_lms for x in nonce]
            for x in (cfg.x_min, cfg.x_max):
                calib.append([lms, [float(x) * f_x] + [n * f_x for n in nonce]])
        mid = len(tab) // 2
        selftest = [[float(tab[mid, j]) * f_lms for j in (1, 2, 3)] + [x * f_lms for x in nonce],
                    [2.0 * f_x] + [n * f_x for n in nonce]]
        # CIRCUIT_TEST=no: lookup range from C2's own formula (no sample witnesses):
        # inputs of log (x), exp-series (lam log x) and erf (z / sqrt 2), at C2's scale,
        # over every table row at x = X_MIN and X_MAX, + 10 %.
        bound = max(cfg.x_max, abs(math.log(cfg.x_min)), t_max)
        for x in (cfg.x_min, cfg.x_max):
            lx = math.log(x)
            y = np.where(np.abs(lam_a) < 1e-9, lx,
                         np.expm1(lam_a * lx) / np.where(np.abs(lam_a) < 1e-9, 1.0, lam_a))
            z = (y - mu_a) / np.maximum(sig_a, 2.0 ** -cfg.scale_c2)
            bound = max(bound, float(np.max(np.abs(z))) / math.sqrt(2.0))
        r = max(32768, int(math.ceil(1.1 * bound * 2 ** cfg.scale_c2)))
        facts = zk_compile_circuit(model, dummy, c2m.C2_INPUT_NAMES, c2m.C2_OUTPUT_NAMES,
                                   p["C2"], cfg.scale_c2, cfg.decomp["C2"], "hashed", "public",
                                   calib, selftest, cfg.logrows["C2"],
                                   srs_dir, cfg.dev_srs, log, test=cfg.circuit_test,
                                   lookup_range=None if cfg.circuit_test else (-r, r))
        built["C2"] = _manifest(p["C2"], facts, {"circuit": f"C2 p of |t| ({cfg.p_formula})",
                                                 "taylor_order": K, "t_max": t_max,
                                                 "x_min": cfg.x_min, "x_max": cfg.x_max})
        log(f"    logrows {facts['logrows']}")

    # ---- C0 ----
    if _ready(p["C0"], cfg, force):
        log(f"  C0 {p['C0'].name}: up to date")
        built["C0"] = read_json(p["C0"] / "manifest.json")
    else:
        log(f"  C0 {p['C0'].name}: compiling (N1_MAX={cfg.n1_max}, N2_MAX={cfg.n2_max}, "
            f"N_LOOKUP={cfg.n_lookup}, scale {cfg.scale})")
        mod = load_c0(cfg.n1_max, cfg.n2_max, cfg.n_lookup)
        model = C0Link(mod.MODEL_CLASS(), cfg.n1_max, cfg.n2_max, x_cap=cfg.x_max,
                       scale=cfg.scale)
        dummy = (torch.zeros(1, cfg.n1_max + SALT_LEN), torch.full((1, 1), 3.0),
                 torch.zeros(1, cfg.n2_max + SALT_LEN), torch.full((1, 1), 3.0),
                 torch.zeros(1, 3))
        rng = np.random.default_rng(1)
        calib = []
        for a_, b_ in [(2, 2), (cfg.n1_max, 2), (cfg.n1_max, cfg.n2_max)]:
            calib.append(c0_input(list(rng.normal(31.6, 5.0, size=a_)),
                                  list(rng.normal(29.6, 5.0, size=b_)),
                                  cfg.n1_max, cfg.n2_max, nonce,
                                  [0.0] * SALT_LEN, [0.0] * SALT_LEN))
        facts = zk_compile_circuit(model, dummy, C0_INPUT_NAMES, C0_OUTPUT_NAMES,
                                   p["C0"], cfg.scale, cfg.decomp["C0"], "hashed", "hashed",
                                   calib[1:], calib[0], cfg.logrows["C0"],
                                   srs_dir, cfg.dev_srs, log, test=cfg.circuit_test)
        built["C0"] = _manifest(p["C0"], facts, {"circuit": "C0 two-sample t test (pooled)",
                                                 "n1_max": cfg.n1_max, "n2_max": cfg.n2_max,
                                                 "x_cap": cfg.x_max})
        log(f"    logrows {facts['logrows']}")

    # ---- linked tensors: each at its circuit's declared scale ----
    problems = []
    c0o = built["C0"]["model_output_scales"]
    c1i, c1o = built["C1"]["model_input_scales"], built["C1"]["model_output_scales"]
    c2i = built["C2"]["model_input_scales"]
    if any(s != cfg.scale for s in c0o[:2]):
        problems.append(f"C0 f/k_ref output scales {c0o[:2]} != {cfg.scale}")
    if len(c0o) <= 4 or c0o[4] != cfg.scale:
        problems.append(f"C0 s_ref output scale {c0o[4:5]} != {cfg.scale} (the sign hashes "
                        f"hash(-1), hash(0), hash(+1) are taken at the C0 scale)")
    if c1i[0] != cfg.scale_c1 or c1o[0] != cfg.scale_c1:
        problems.append(f"C1 k_in/a_ref scales {c1i[0]}/{c1o[0]} != {cfg.scale_c1}")
    if any(s != cfg.scale_c2 for s in c2i):
        problems.append(f"C2 input scales {c2i} != {cfg.scale_c2}")
    if problems:
        raise NotBuiltError("linked tensors are not at the expected scales:\n  - "
                            + "\n  - ".join(problems))
    if cfg.scale == cfg.scale_c1 == cfg.scale_c2:
        log(f"  scales of linked tensors: all {cfg.scale}")
    else:
        log(f"  scales: C0 {cfg.scale}, C1 {cfg.scale_c1}, C2 {cfg.scale_c2}; links pass the "
            f"sender's field elements and rescale inside C1 (x2^{cfg.scale_c1 - cfg.scale}) "
            f"and C2 (lms x2^{cfg.scale_c2 - cfg.scale_c1}, |t| x2^{cfg.scale_c2 - cfg.scale})")
    return built


# =========================================================================== #
# run
# =========================================================================== #
def _nonce(cfg, run_id, ds, test):
    return make_nonce(cfg, run_id, ds, test)


def _trusted_state(cfg, state):
    """state.json is written by the prover, so before anything is verified: the circuits
    C0, C1 (with the lookup table) and C2 come from the verifier's own ARTIFACTS_DIR,
    planned from its own settings, code and table (trusted_circuits: vk vs manifest and
    PINNED_VK, public SRS); scales from those manifests; the data commitment if
    DATA_COMMITMENT is given."""
    st = dict(state)
    _, info = build_table(cfg, force=False)
    arts = trusted_circuits(cfg, state["artifacts"], plan(cfg, info))
    man = {k: read_json(v / "manifest.json") for k, v in arts.items()}
    st["artifacts"] = {k: str(v) for k, v in arts.items()}
    st["srs_dir"] = str(cfg.srs_dir)
    st["scale"] = man["C0"]["scale"]
    st["scales"] = {k: man[k]["scale"] for k in ("C0", "C1", "C2")}
    st["c2_out_scale"] = man["C2"]["model_output_scales"][0]
    st["commitment"] = load_commitment(cfg)
    if st["commitment"] is not None:
        log(f"  data commitment: {cfg.data_commitment}")
    return st


def commit(cfg):
    """commit: the salted hashes C0 will publish for both samples of every test that run
    would make with these settings (DATASETS, PAIRS, A_LEVELS, SAMPLE_SEED, N1_MAX, N2_MAX,
    SCALE_C0) -> published/commitment_<date>.json. Publish it before the analysis."""
    log("commit")
    loaded = check(cfg)
    key = salt_key(cfg, create=True)
    tests = {}
    for ds in loaded:
        for test, x1, x2 in tests_of(ds, cfg):
            salts = [data_salt(key, ds.tag, test, n_, cfg.scale) for n_ in C0_DATA]
            inp = c0_input(x1, x2, cfg.n1_max, cfg.n2_max, [0.0] * 3, *salts)
            cid = f"{ds.name}-{ds.version}__{test}"
            tests[cid] = {"dataset": ds.name, "version": ds.version, "test": test,
                          "n1": len(x1), "n2": len(x2), "data_sha256": ds.sha256,
                          "raw_sha256": ds.raw_sha256,
                          "hashes": {n_: felt_hash(inp[i], cfg.scale) for n_, i in C0_DATA.items()}}
            log(f"  {cid}: n1 {len(x1)}, n2 {len(x2)}")
    return write_commitment(cfg, tests, {k: cfg.raw.get(k) for k in cfg.raw if k in (
        "DATASETS", "DATASET_NAME", "DATASET_VERSION", "N1_MAX", "N2_MAX", "SCALE_C0",
        "PAIRS", "SAMPLE_SEED", "A_LEVELS")})


def _latest_run(cfg):
    runs = sorted((p for p in cfg.runs_dir.glob("ttestp__*") if (p / "state.json").is_file()),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        raise NotBuiltError(f"no runs in {cfg.runs_dir}; add run to STEPS")
    return runs[-1].name


def data(cfg):
    """The data step: register RAW_FILE as DATASET_NAME (raw + standard version) and
    check the whole store (see make_datasets_t.py)."""
    log(f"data: store {cfg.datasets_dir}")
    try:
        spec = store_mod.data_step(cfg.datasets_dir, cfg.raw, cfg.root, log)
    except store_mod.StoreError as e:
        raise DataError(str(e))
    if spec:
        log(f"  dataset ready: {spec}")
    return spec


def list_store(cfg):
    ents = list_datasets(cfg.datasets_dir)
    print(f"datasets in {cfg.datasets_dir} (registry.json):")
    print(f"  {'name':<22} {'version':<8} {'status':<10} {'rows':>5}  {'raw file':<28} data sha256")
    for e in ents:
        print(f"  {e['name']:<22} {e['version']:<8} {e.get('status', 'active'):<10} "
              f"{e['rows']:>5}  {e['raw_file']:<28} {e['data_sha256'][:12]}")
    if not ents:
        print("  (none: set DATASET_NAME and RAW_FILE and add data to STEPS)")


def check(cfg):
    problems, loaded = [], []
    if not cfg.datasets:
        raise DataError("no dataset to run: set DATASET_NAME (and RAW_FILE) or DATASETS "
                        "in the bash file")
    for name in cfg.datasets:
        try:
            ds = load_dataset(cfg.datasets_dir, name)
        except DataError as e:
            problems.append(str(e))
            continue
        dp = design_problems(ds, cfg)
        if dp:
            problems.append(f"dataset '{ds.tag}':\n  - " + "\n  - ".join(dp))
            continue
        try:
            tests = tests_of(ds, cfg)
        except DataError as e:
            problems.append(str(e))
            continue
        big = [t_ for t_, a_, b_ in tests if len(a_) > cfg.n1_max or len(b_) > cfg.n2_max]
        if big:
            problems.append(f"dataset '{ds.tag}': test(s) {', '.join(big)} do not fit "
                            f"N1_MAX={cfg.n1_max} x N2_MAX={cfg.n2_max}")
            continue
        g1, g2 = two_groups(ds, cfg)
        log(f"  {ds.tag}: sample 1 = {g1} ({len(ds.groups[g1])} values), sample 2 = {g2} "
            f"({len(ds.groups[g2])} values), {len(tests)} test(s) "
            f"({', '.join(t_ for t_, _, _ in tests[:6])}{' ...' if len(tests) > 6 else ''}), "
            f"data sha256 {ds.sha256[:12]}  OK")
        loaded.append(ds)
    if problems:
        raise DataError("\n".join(problems))
    return loaded


def _profiled(fn, *args):
    """(result, seconds, cpu %, rss mean MB, rss var MB) of an in-process call, sampled
    every 0.2 s (as the original _profile_call)."""
    import threading
    proc = psutil.Process()
    samples, stop = [], [False]

    def sampler():
        while not stop[0]:
            try:
                samples.append(proc.memory_info().rss / 2 ** 20)
            except psutil.Error:
                pass
            time.sleep(0.2)
    c0 = proc.cpu_times()
    t0 = time.perf_counter()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out = fn(*args)
    finally:
        # stop the clock BEFORE joining the sampler: it sleeps up to 0.2 s, which was
        # added to every witness / verify time (and lowered their cpu %)
        wall = time.perf_counter() - t0
        c1 = proc.cpu_times()
        stop[0] = True
        th.join()
    cpu = 100 * ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall, 1e-9)
    arr = np.array(samples or [proc.memory_info().rss / 2 ** 20])
    return out, wall, cpu, float(arr.mean()), float(arr.var(ddof=1)) if len(arr) > 1 else 0.0


def _witness(input_obj, input_p, compiled_p, witness_p):
    (outs, _), wall, cpu, m, v = _profiled(zk_gen_witness, input_obj, input_p, compiled_p,
                                           witness_p)
    return outs, {"seconds": wall, "cpu_pct": cpu, "rss_mean_mb": m, "rss_var_mb": v}


def run(cfg):
    log("run")
    tab, info = build_table(cfg, force=False)
    p = plan(cfg, info)
    man = {k: require(v) for k, v in p.items()}
    for _k in man:                  # pk / vk removed by clean: setup only
        ensure_keys(p[_k], cfg)
    loaded = check(cfg)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = (f"ttestp__{'+'.join(f'{d.name}-{d.version}' for d in loaded)}"
              + (f"__{cfg.run_label}" if cfg.run_label else "") + f"__{stamp}")
    if len(run_id) > 150:
        run_id = f"ttestp__{len(loaded)}datasets" + (f"__{cfg.run_label}" if cfg.run_label else "") \
                 + f"__{stamp}"
    rdir = cfg.runs_dir / run_id
    for sub_ in ("input", "witness", "proofs"):
        (rdir / sub_).mkdir(parents=True, exist_ok=True)
    s, s1, s2 = cfg.scale, cfg.scale_c1, cfg.scale_c2
    m_c2_out = man["C2"]["model_output_scales"][0]
    c0dir = p["C0"]
    chains, rows, failures = [], [], []
    e = "t"
    key = salt_key(cfg, create=True)
    log(f"  nonce: {cfg.nonce}; data hashes salted (SALT_KEY)")

    for ds in loaded:
        g1, g2 = two_groups(ds, cfg)
        for test, x1, x2 in tests_of(ds, cfg):
            cid = f"{ds.name}-{ds.version}__{test}"
            ref = reference(x1, x2)
            nonce = _nonce(cfg, run_id, ds.tag, test)
            chain = {"id": cid, "dataset": ds.name, "version": ds.version, "test": test,
                     "c0": "C0", "N": ref["N"], "n1": ref["n1"], "n2": ref["n2"], "ref": ref,
                     "groups": [g1, g2], "effects": {}, "ok": False}
            chains.append(chain)
            row = {"dataset": ds.name, "dataset_version": ds.version, "test": test,
                   "A_1": g1, "A_2": g2, "n1": ref["n1"], "n2": ref["n2"],
                   "df": ref[e]["df"],
                   "data_sha256": ds.sha256, "raw_sha256": ds.raw_sha256,
                   "t_signed_scipy": ref[e]["t_signed"], "t_scipy": ref[e]["F"],
                   "p_upper_scipy": ref[e]["p_upper"], "verified": "not signed",
                   "hashes_consistent": "not signed"}
            notes = []
            sgn = None
            ef = {"ok": False}
            chain["effects"][e] = ef
            stem = f"{cid}__ALL__C0"
            try:
                salts = [data_salt(key, ds.tag, test, n_, s) for n_ in C0_DATA]
                outs, w0 = _witness(c0_input(x1, x2, cfg.n1_max, cfg.n2_max, nonce, *salts),
                                    rdir / "input" / f"{stem}.input.json",
                                    c0dir / "network.compiled",
                                    rdir / "witness" / f"{stem}.witness.json")
                chain["c0_witness"] = w0
                if cfg.mock and not zk_mock(rdir / "witness" / f"{stem}.witness.json",
                                            c0dir / "network.compiled"):
                    raise WitnessError(f"{stem}: mock failed")
                gate = outs[2][0]
                if gate != 0:
                    raise WitnessError(f"{stem}: C0 gate = {gate / 2 ** s:.6g} (must be 0: "
                                       f"padding not zero, or n1 / n2 not a whole number in "
                                       f"[2, N_MAX])")
                # s_ref = sgn t (C0Link, last output): exactly -1, 0 or +1 on the grid
                sz = outs[4][0]
                if sz not in (-(2 ** s), 0, 2 ** s):
                    raise WitnessError(f"{stem}: C0 s_ref = {sz / 2 ** s:.6g} is not -1, 0 or +1 "
                                       f"(a mean difference off the 2^-{s} grid)")
                sgn = sz // 2 ** s
                chain["sign"] = sgn
                row["t_sign"] = sgn
                if sgn != ref["sign"]:
                    notes.append(f"C0 sign {sgn:+d} != scipy sign {ref['sign']:+d} (the means "
                                 f"differ by less than the 2^-{s} grid)")
                chain["ok"] = True
                k_ints = outs[1]
                df = k_ints[0] / 2 ** s
                row["df"] = df
                if df != ref[e]["df"]:
                    raise WitnessError(f"{cid}: C0 df {df:g} != n1 + n2 - 2 = {ref[e]['df']}")
                if not 1 <= df <= cfg.n_lookup:
                    raise WitnessError(f"{cid}: C0 df {df:g} outside the table 1..{cfg.n_lookup}")
                x = outs[3][0] / 2 ** s                  # uncapped |t|
                row["t_zkp"], row["abs_err_t"] = x, abs(x - ref[e]["F"])
                if x > cfg.x_max:
                    notes.append(f"|t| > X_MAX={cfg.x_max:g}: passed to C2 capped at X_MAX; "
                                 f"proven p is that of X_MAX")
                if x < cfg.x_min:
                    notes.append(f"|t| < X_MIN={cfg.x_min:g}: C2 uses X_MIN")
                # C1: C0's field elements unchanged (felt / 2^s1) + the one-hot of df
                st1 = f"{cid}__{e}__C1"
                c1_in = [[v_ / 2 ** s1 for v_ in k_ints], c1t.one_hot(df, cfg.n_lookup)]
                o1, w1 = _witness(c1_in, rdir / "input" / f"{st1}.input.json",
                                  p["C1"] / "network.compiled",
                                  rdir / "witness" / f"{st1}.witness.json")
                if cfg.mock and not zk_mock(rdir / "witness" / f"{st1}.witness.json",
                                            p["C1"] / "network.compiled"):
                    raise WitnessError(f"{st1}: mock failed")
                if o1[1][0] != 0:
                    raise WitnessError(f"{st1}: C1 viol = {o1[1][0] / 2 ** s1:.6g} (must be 0)")
                a_ref = [v_ / 2 ** s1 for v_ in o1[0]]
                row["lam"], row["mu"], row["sigma"] = a_ref[:3]
                # C2: C1's and C0's field elements unchanged (felt / 2^s2)
                st2 = f"{cid}__{e}__C2"
                c2_in = [[v_ / 2 ** s2 for v_ in o1[0]], [v_ / 2 ** s2 for v_ in outs[0]]]
                o2, w2 = _witness(c2_in, rdir / "input" / f"{st2}.input.json",
                                  p["C2"] / "network.compiled",
                                  rdir / "witness" / f"{st2}.witness.json")
                if cfg.mock and not zk_mock(rdir / "witness" / f"{st2}.witness.json",
                                            p["C2"] / "network.compiled"):
                    raise WitnessError(f"{st2}: mock failed")
                pz = o2[0][0] / 2 ** m_c2_out
                row["p_zkp"] = pz                          # two-sided (C2)
                ef.update({"ok": True, "c1_witness": w1, "c2_witness": w2})
                log(f"  {cid}: n {ref['n1']}/{ref['n2']}, df {df:g}, sign {sgn:+d}, "
                    f"|t| {x:.5f} / {ref[e]['F']:.5f}, p zkp / scipy: " + ", ".join(
                        f"{tl} {tail_p(pz, sgn, tl):.4g} / {ref['p'][tl]:.4g}"
                        for tl in cfg.tails))
            except WitnessError as err:
                log(f"  FAILED {err}")
                failures.append(str(err))
                ef["error"] = str(err)
                notes.append(f"FAILED: {err}")
            row["note"] = "; ".join(notes)
            # one row per tail: two = C2's p; upper / lower from it and C0's sign
            p_two = row.pop("p_zkp", None)
            for tl in cfg.tails:
                r_ = dict(row, tail=tl, p_scipy=ref["p"][tl])
                pt = tail_p(p_two, sgn, tl)
                if pt is not None:
                    r_["p_zkp"], r_["abs_err_p"] = pt, abs(pt - ref["p"][tl])
                rows.append(r_)

    state = {"run_id": run_id, "chains": chains, "artifacts": {k: str(v) for k, v in p.items()},
             "scale": s, "scales": {"C0": s, "C1": s1, "C2": s2},
             "n1_max": cfg.n1_max, "n2_max": cfg.n2_max, "n_lookup": cfg.n_lookup,
             "c2_out_scale": m_c2_out,
             "srs_dir": str(cfg.srs_dir), "nonce": cfg.nonce, "salted": True}
    state.update({
             "p_formula": cfg.p_formula, "tails": list(cfg.tails)})
    write_json(rdir / "state.json", state)
    write_table(rdir / "results.csv", RESULT_COLS, rows)
    write_json(rdir / "run_config.json", {
        "run_id": run_id, "test": "two-sample t test (pooled)", "settings": cfg.raw,
        "config": cfg.as_record(), "notes": cfg.notes(),
        "datasets": {d.tag: {"name": d.name, "version": d.version,
                             "data_sha256": d.sha256, "raw_sha256": d.raw_sha256,
                             "standard": str(d.path), "raw": d.meta["from_raw"]["path"],
                             "column_map": d.meta["column_map"], "sheet": d.meta["sheet"],
                             "A_levels": {g: len(v) for g, v in d.groups.items()},
                             "sample_1": two_groups(d, cfg)[0],
                             "sample_2": two_groups(d, cfg)[1], "N": d.n} for d in loaded},
        "tests": {c["id"]: {"n1": c["n1"], "n2": c["n2"], "A_levels": c["groups"]}
                  for c in chains},
        "sampling": {"pairs": [list(x) for x in cfg.pairs] or "all",
                     "sample_seed": cfg.sample_seed,
                     "method": "one stream: np.random.seed(seed); group 1 then group 2 "
                               "drawn with RandomState.choice(n_rows, n, replace=False) "
                               "== pandas Series.sample(n) after np.random.seed (original "
                               "create_cohort)"},
        "circuits": {k: {"label": v["label"], "vk_sha256": v["vk_sha256"],
                         "settings_sha256": v["settings_sha256"], "logrows": v["logrows"],
                         "scale": v["scale"]} for k, v in man.items()},
        "p_value_method": "Lookup table", "p_formula": cfg.p_formula, "table": info,
        "versions": zk_versions()})
    log(f"  run {run_id}: {len(rows)} test(s), {len(failures)} failure(s)")
    log(f"  results: {rdir / 'results.csv'}")
    if failures:
        raise WitnessError(f"{len(failures)} witness/gate failure(s); see {rdir / 'results.csv'}")
    return run_id


# =========================================================================== #
# sign (prove + verify + hash consistency) and verify
# =========================================================================== #
def _paths(state, key):
    d = Path(state["artifacts"][key])
    return d, d / "settings.json", d / "vk.key", d / "pk.key", d / "network.compiled", \
        zk_srs_path(state.get("srs_dir") or d.parent.parent / "srs",
                    read_json(d / "manifest.json")["logrows"])


def _verify_chain(state, rdir, chain, effect, h0, c2_proof=None):
    """Verify the three proofs of one test and their links."""
    c0d, c0s, c0vk, _, _, c0srs = _paths(state, chain["c0"])
    c1d, c1s, c1vk, _, _, c1srs = _paths(state, "C1")
    c2d, c2s, c2vk, _, _, c2srs = _paths(state, "C2")
    pr = rdir / "proofs"
    f0 = pr / f"{chain['id']}__ALL__C0.proof.json"
    f1 = pr / f"{chain['id']}__{effect}__C1.proof.json"
    f2 = c2_proof or pr / f"{chain['id']}__{effect}__C2.proof.json"
    v = {}
    t = {}
    for name, f, s, vk, srs in (("C0", f0, c0s, c0vk, c0srs), ("C1", f1, c1s, c1vk, c1srs),
                                ("C2", f2, c2s, c2vk, c2srs)):
        if Path(f).is_file():
            (ok, _), wall, cpu, m, var = _profiled(zk_verify, f, s, vk, srs)
            v[name] = (ok, wall)
            t[name] = {"seconds": wall, "cpu_pct": cpu, "rss_mean_mb": m, "rss_var_mb": var}
        else:
            v[name] = (False, 0.0)
    links = []
    if all(ok for ok, _ in v.values()):
        c0i = zk_instances(f0)
        links = check_chain(effect, c0i, zk_instances(f1), zk_instances(f2), h0,
                            zk_sign_hashes(state["scale"]))
        links += commitment_links(state.get("commitment"), chain["id"], c0i, C0_DATA)
    p = None
    if v["C2"][0]:
        p = zk_felt_to_float(zk_instances(f2)[C2_P], state["c2_out_scale"])
    return v, links, p, t


_SETUP_CHILD = (
    "import sys, ezkl\n"
    "ezkl.setup(sys.argv[1], sys.argv[2], sys.argv[3], srs_path=sys.argv[4])\n")


def zk_restore_pk(art_dir, srs_p):
    """pk.key (and/or vk.key) of a built circuit removed to save disk ('bash <test>.sh
    clean'): make them again with ezkl setup from the SAME network.compiled and SRS. The
    folder name is a fingerprint of the circuit code and every setting, so its
    settings.json, model.onnx and network.compiled are exactly those of the build. Key
    generation is deterministic, so the vk made with it must be byte-identical to the
    build's vk (manifest vk_sha256); otherwise nothing is kept and the circuit must be
    rebuilt (build --force). Setup runs in a child process, so its memory is freed before
    the proof. Returns the seconds taken (0 when pk.key and vk.key are there)."""
    d = Path(art_dir)
    pk, vk = d / "pk.key", d / "vk.key"
    if pk.is_file() and vk.is_file():
        return 0.0
    man = read_json(d / "manifest.json")
    tmp_vk, tmp_pk = d / "vk.key.new", d / "pk.key.new"
    for f in (tmp_vk, tmp_pk):
        if f.is_file():
            f.unlink()
    gone = " and ".join(f.name for f in (pk, vk) if not f.is_file())
    log(f"    {d.name}: {gone} removed (clean); same settings as the build, so only ezkl "
        f"setup runs (settings.json, model.onnx, network.compiled reused)")
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-c", _SETUP_CHILD, str(d / "network.compiled"),
                        str(tmp_vk), str(tmp_pk), str(srs_p)], capture_output=True, text=True)
    secs = time.perf_counter() - t0
    if r.returncode != 0 or not tmp_pk.is_file() or not tmp_vk.is_file():
        for f in (tmp_vk, tmp_pk):
            if f.is_file():
                f.unlink()
        raise NotBuiltError(f"{d.name}: ezkl setup could not make the keys again (exit "
                            f"{r.returncode}): {(r.stderr or '').strip()[-300:]}")
    if sha256_file(tmp_vk) != man["vk_sha256"]:
        tmp_vk.unlink()
        tmp_pk.unlink()
        raise NotBuiltError(f"{d.name}: the vk made again differs from the build's vk "
                            f"(ezkl version, SRS or compiled circuit changed); rebuild this "
                            f"circuit with 'build --force'")
    if vk.is_file():
        tmp_vk.unlink()
    else:
        tmp_vk.rename(vk)
    if pk.is_file():
        tmp_pk.unlink()
    else:
        tmp_pk.rename(pk)
    note = d / "PK_REMOVED.txt"
    if note.is_file():
        note.unlink()
    log(f"    {d.name}: keys made again in {secs:.0f} s; the vk is byte-identical to the "
        f"build's (manifest vk_sha256)")
    return secs


def ensure_keys(path, cfg):
    """Circuit built for exactly these settings (its folder exists with a manifest) but
    pk.key / vk.key removed: run ONLY ezkl setup again (no export, settings or compile).
    Used by build ('up to date') and run; sign does the same before each proof."""
    d = Path(path)
    if not (d / "manifest.json").is_file() or ((d / "pk.key").is_file()
                                               and (d / "vk.key").is_file()):
        return 0.0
    k = int(read_json(d / "manifest.json")["logrows"])
    return zk_restore_pk(d, zk_ensure_srs(cfg.srs_dir, k, cfg.dev_srs, log))


def _prove_or_reuse(witness, compiled, pk, proof, srs, settings, vk, isolate):
    """Prove, or reuse a proof finished before an interruption (resume).
    A proof is reused only if its measurement file exists (written after the proof
    completed) and it verifies; otherwise it is proved again."""
    zk_restore_pk(Path(pk).parent, srs)        # pk / vk removed by clean: setup only
    meas_p = Path(str(proof) + ".meas.json")
    if Path(proof).is_file() and meas_p.is_file() and zk_verify(proof, settings, vk, srs)[0]:
        m = read_json(meas_p)
        m["reused"] = True
        return m
    for f in (Path(proof), meas_p):
        if f.is_file():
            f.unlink()
    m = zk_prove(witness, compiled, pk, proof, srs, isolate)
    write_json(meas_p, m)
    return m


def _c0_proof(rdir, chain):
    return rdir / "proofs" / f"{chain['id']}__ALL__C0.proof.json"


def _verified_sign(state, rdir, chain):
    """sgn t from the C0 proof's s_ref instance (call only after that proof verified);
    None if it is not hash(-1), hash(0) or hash(+1) (a hash check failure)."""
    return sign_of(zk_instances(_c0_proof(rdir, chain)), zk_sign_hashes(state["scale"]))


def _state_with_tails(rdir):
    """state.json of a run made with the tails (C0Link with s_ref); older runs fail."""
    state = read_json(rdir / "state.json")
    if "tails" not in state:
        raise VerifyError(f"{rdir.name} was run before the tails (upper / lower / two) and "
                          f"C0's hashed sign s_ref were added: its C0 has no s_ref output and "
                          f"the C0 code changed (so did its fingerprint), so this code cannot "
                          f"verify it. Run it again: bash {BASH} build run sign")
    return state


def sign(cfg, run_id):
    log("sign")
    run_id = run_id or _latest_run(cfg)
    rdir = cfg.runs_dir / run_id
    state = _trusted_state(cfg, _state_with_tails(rdir))
    h0 = zk_hash_zero(state["scale"])
    proofs, w = rdir / "proofs", rdir / "witness"
    rows = _read_rows(rdir / "results.csv")
    timings, failures, controls = [], [], []
    man = {k: read_json(Path(v) / "manifest.json") for k, v in state["artifacts"].items()}
    e = "t"

    for chain in state["chains"]:
        if not chain.get("ok") or not chain["effects"].get(e, {}).get("ok"):
            continue
        cid = chain["id"]
        ef = chain["effects"][e]
        meas = {}
        try:
            for c, key, stem in (("C0", "C0", f"{cid}__ALL__C0"), ("C1", "C1", f"{cid}__{e}__C1"),
                                 ("C2", "C2", f"{cid}__{e}__C2")):
                _, s_, vk_, pk_, comp_, srs_ = _paths(state, key)
                meas[c] = _prove_or_reuse(w / f"{stem}.witness.json", comp_, pk_,
                                          proofs / f"{stem}.proof.json", srs_, s_, vk_,
                                          cfg.isolate_proofs)
                log(f"  {stem}: {'reused (finished before an interruption)' if meas[c].get('reused') else 'proved'} "
                    f"{meas[c]['seconds']:.1f}s")
        except ProveError as err:
            log(f"  FAILED {err}")
            failures.append(str(err))
            continue
        v, links, p, vt = _verify_chain(state, rdir, chain, e, h0)
        verified = all(ok for ok, _ in v.values())
        consistent = bool(links) and all(ok for _, ok in links)
        if not verified:
            failures.append(f"{cid}: verification failed {[(k, ok) for k, (ok, _) in v.items()]}")
        if not consistent:
            failures.append(f"{cid}: hash check failed {[n for n, ok in links if not ok]}")
        # sign of t from the VERIFIED C0 proof (None: s_ref matches no sign hash, which
        # check_chain already reported as a hash check failure)
        sgn = _verified_sign(state, rdir, chain) if verified else None
        p_two = p                                  # from the verified C2 proof
        for row in (r for r in rows if r["dataset"] == chain["dataset"]
                    and r.get("dataset_version") == chain.get("version")
                    and r["test"] == chain["test"]):
            row["verified"] = "yes" if verified else "no"
            row["hashes_consistent"] = "yes" if consistent else "no"
            row["p_zkp_verified"] = tail_p(p_two, sgn, row.get("tail") or "two")
        log(f"    verify {'ok' if verified else 'FAILED'}, hashes "
            f"{'consistent' if consistent else 'INCONSISTENT'}, sign "
            f"{'?' if sgn is None else f'{sgn:+d}'}, p: " + ", ".join(
                f"{tl} {tail_p(p_two, sgn, tl)}" for tl in state["tails"]))
        ref = chain["ref"][e]
        wit = {"C0": chain.get("c0_witness", {}), "C1": ef.get("c1_witness", {}),
               "C2": ef.get("c2_witness", {})}
        t = {"n1_max": state.get("n1_max"), "n2_max": state.get("n2_max"),
             "n_lookup": state.get("n_lookup"), "variant": "pooled",
             "input_scale": state["scale"], "data_size_1": chain["n1"],
             "data_size_2": chain["n2"],
             "Timming": datetime.now().strftime("%H:%M:%S"),
             "scipy_pvalue": ref["p_two_sided"], "zkp_pvalue": p,
             "abs_error_pvalue": abs(p - ref["p_two_sided"]) if p is not None else None,
             "dataset": chain["dataset"], "dataset_version": chain.get("version"),
             "test": chain["test"], "c1_mode": "table", "p_formula": state.get("p_formula"),
             "scale_c0": state["scales"]["C0"], "scale_c1": state["scales"]["C1"], "scale_c2": state["scales"]["C2"]}
        tot = 0.0
        for c in ("C0", "C1", "C2"):
            lc = c.lower()
            d_, s_, vk_, pk_, _, _ = _paths(state, c)
            wi, pr_, ve = wit[c], meas[c], vt.get(c, {})
            t.update({f"{lc}_gen_witness": wi.get("seconds"), f"{lc}_prove": pr_["seconds"],
                      f"{lc}_verify": ve.get("seconds"),
                      f"{lc}_gen_witness_cpu_pct": wi.get("cpu_pct"),
                      f"{lc}_gen_witness_rss_mean_mb": wi.get("rss_mean_mb"),
                      f"{lc}_gen_witness_rss_var_mb": wi.get("rss_var_mb"),
                      f"{lc}_prove_cpu_pct": pr_["cpu_pct"],
                      f"{lc}_prove_rss_mean_mb": pr_.get("rss_mean_mb"),
                      f"{lc}_prove_rss_var_mb": pr_.get("rss_var_mb"),
                      f"{lc}_prove_peak_mb": pr_["peak_rss_mb"],
                      f"{lc}_verify_cpu_pct": ve.get("cpu_pct"),
                      f"{lc}_verify_rss_mean_mb": ve.get("rss_mean_mb"),
                      f"{lc}_verify_rss_var_mb": ve.get("rss_var_mb"),
                      f"{lc}_pk_mb": _mb(pk_), f"{lc}_vk_mb": _mb(vk_),
                      f"{lc}_logrows": man[c]["logrows"]})
            tot += (wi.get("seconds") or 0) + pr_["seconds"] + (ve.get("seconds") or 0)
        t["total_time"] = tot / 60                  # minutes, as in the original file
        timings.append(t)

    if cfg.negative_control:
        controls = negative_controls(state, rdir, h0)
        for c in controls:
            log(f"  control: {c['control']}: {'PASS' if c['pass'] else 'FAIL'} ({c['detail']})")
            if not c["pass"]:
                failures.append(f"negative control failed: {c['control']}")
    write_table(rdir / "results.csv", RESULT_COLS, rows)
    write_table(rdir / "timings.csv", TIMING_COLS, timings)
    write_json(rdir / "sign_summary.json", {
        "run_id": run_id, "signed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "failures": failures, "negative_controls": controls,
        "dev_srs": cfg.dev_srs})
    log(f"  results: {rdir / 'results.csv'}")
    log(f"  timings: {rdir / 'timings.csv'}")
    if failures:
        raise VerifyError(f"{len(failures)} failure(s) at sign:\n  - " + "\n  - ".join(failures))
    return run_id


def negative_controls(state, rdir, h0):
    out = []
    e = "t"
    signed = [ch for ch in state["chains"]
              if (rdir / "proofs" / f"{ch['id']}__{e}__C2.proof.json").is_file()]
    if not signed:
        return out
    ch = signed[0]
    _, c2s, c2vk, _, _, c2srs = _paths(state, "C2")
    # (a) a C2 proof whose public p is altered must fail verification
    src = rdir / "proofs" / f"{ch['id']}__{e}__C2.proof.json"
    bad = rdir / "proofs" / "_control_altered_p.proof.json"
    pj = json.loads(src.read_text())
    p = zk_felt_to_float(pj["instances"][0][C2_P], state["c2_out_scale"])
    p_new = 0.9 if p < 0.5 else 0.01
    pj["instances"][0][C2_P] = zk_float_to_felt(p_new, state["c2_out_scale"])
    pj.pop("pretty_public_inputs", None)
    bad.write_text(json.dumps(pj))
    ok, _ = zk_verify(bad, c2s, c2vk, c2srs)
    out.append({"control": f"altered p ({p:.4g} -> {p_new}) in {src.name}",
                "pass": not ok, "detail": "verification rejected" if not ok else "VERIFIED"})
    bad.unlink()
    # (b) the C2 proof of another test swapped into the chain must fail the hash check
    other = next((c2 for c2 in signed if c2["id"] != ch["id"]), None)
    if other is None:
        out.append({"control": "swapped C2 proof", "pass": True,
                    "detail": "skipped: only one signed test"})
    else:
        f_other = rdir / "proofs" / f"{other['id']}__{e}__C2.proof.json"
        v, links, _, _ = _verify_chain(state, rdir, ch, e, h0, c2_proof=f_other)
        consistent = bool(links) and all(ok for _, ok in links)
        out.append({"control": f"C2 proof of {other['id']} in chain {ch['id']}",
                    "pass": not consistent,
                    "detail": ("hash check rejected: " + ", ".join(n for n, ok in links if not ok))
                    if not consistent else "ACCEPTED"})
    # (c) the data hashes without the salt (a guessed dataset) must not match C0's
    out += salt_control(rdir, ch, f"{ch['id']}__ALL__C0", C0_DATA, state["scale"])
    # (d) the sign of t claimed as the opposite sign must not match C0.s_ref, and the C0
    #     proof with s_ref replaced by that hash must fail verification (skip: sign 0)
    src0 = _c0_proof(rdir, ch)
    hs = zk_sign_hashes(state["scale"])
    c0i = zk_instances(src0)
    sgn = sign_of(c0i, hs)
    if sgn in (None, 0):
        out.append({"control": f"opposite sign of t claimed for {ch['id']}", "pass": True,
                    "detail": f"skipped: sign {'0' if sgn == 0 else 'unknown'}"})
    else:
        flip = -sgn
        match = c0i[C0_S] == hs[flip]
        pj = json.loads(src0.read_text())
        pj["instances"][0][C0_S] = hs[flip]
        pj.pop("pretty_public_inputs", None)
        bad = rdir / "proofs" / "_control_altered_sign.proof.json"
        bad.write_text(json.dumps(pj))
        _, c0s, c0vk, _, _, c0srs = _paths(state, ch["c0"])
        ok, _ = zk_verify(bad, c0s, c0vk, c0srs)
        bad.unlink()
        out.append({"control": f"sign of t claimed as {flip:+d} (C0 proved {sgn:+d}) for "
                               f"{ch['id']}: hash({flip:+d}) vs C0.s_ref, and the C0 proof "
                               f"with s_ref = hash({flip:+d})",
                    "pass": not match and not ok,
                    "detail": ("no match; altered proof rejected" if not match and not ok else
                               f"{'MATCHES C0.s_ref' if match else 'no match'}; altered proof "
                               f"{'VERIFIED' if ok else 'rejected'}")})
    return out


def verify_run(cfg, run_id):
    log("verify")
    run_id = run_id or _latest_run(cfg)
    rdir = cfg.runs_dir / run_id
    state = _trusted_state(cfg, _state_with_tails(rdir))
    h0 = zk_hash_zero(state["scale"])
    bad = n_checked = 0
    for ch in state["chains"]:
        for e in ch["effects"]:
            if not (rdir / "proofs" / f"{ch['id']}__{e}__C2.proof.json").is_file():
                continue
            n_checked += 1
            v, links, p, _ = _verify_chain(state, rdir, ch, e, h0)
            ok = all(o for o, _ in v.values()) and bool(links) and all(o for _, o in links)
            bad += not ok
            sgn = _verified_sign(state, rdir, ch) if ok else None
            p_two = p
            log(f"  {ch['id']}: {'OK' if ok else 'FAILED'}  sign "
                f"{'?' if sgn is None else f'{sgn:+d}'}, p: " + ", ".join(
                    f"{tl} = {tail_p(p_two, sgn, tl)}" for tl in state["tails"]))
    if bad:
        raise VerifyError(f"{bad} chain(s) failed verification")
    if not n_checked:
        raise VerifyError(f"{run_id} has no signed proofs; run sign first")
    log(f"  all signed chains of {run_id} verify and link")


# results.csv columns of runs made before the letter names -> current names
OLD_RESULT_COLS = {"group": "A", "group_1": "A_1", "group_2": "A_2"}


def _read_rows(path):
    with open(path, newline="") as f:
        return [{OLD_RESULT_COLS.get(k, k): v for k, v in r.items()} for r in csv.DictReader(f)]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def srs(cfg):
    log(f"srs: kzg{cfg.srs_min}..kzg{cfg.srs_max} into {cfg.srs_dir}")
    zk_download_srs(cfg.srs_dir, cfg.srs_min, cfg.srs_max, log)
    sums = []
    for k in range(cfg.srs_min, cfg.srs_max + 1):
        p = zk_srs_path(cfg.srs_dir, k)
        sums.append(f"{sha256_file(p)}  {p.name}")
    (cfg.srs_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    log(f"  checksums written to {cfg.srs_dir / 'SHA256SUMS'}")


# ===========================================================================
# Command line
# ===========================================================================
STEP_ORDER = ("data", "build", "run", "sign")
SINGLE = ("check", "list", "srs", "verify", "commit", "pin")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run_setup_pro.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commands", nargs="+")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run", default="", help="run id for sign / verify")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--root", default=os.getcwd())
    a = ap.parse_args(argv)
    try:
        cmds = a.commands
        bad = [c for c in cmds if c not in STEP_ORDER + SINGLE]
        if bad:
            raise OptionError(f"unknown command(s): {' '.join(bad)} "
                              f"(use: {' '.join(STEP_ORDER + SINGLE)})")
        if any(c in SINGLE for c in cmds) and len(cmds) > 1:
            raise OptionError(f"{', '.join(c for c in cmds if c in SINGLE)} cannot be combined "
                              f"with other commands")
        settings = {}
        for kv in a.set:
            if "=" not in kv:
                raise OptionError(f"--set {kv}: expected KEY=VALUE")
            k, v = kv.split("=", 1)
            settings[k.strip()] = v
        cfg = build_config(settings, a.root)
        global HEARTBEAT_S
        HEARTBEAT_S = cfg.heartbeat
        for n in cfg.notes():
            print(f"note: {n}", flush=True)
        run_id = a.run or cfg.run_id
        if cmds == ["check"]:
            check(cfg)
        elif cmds == ["list"]:
            list_store(cfg)
        elif cmds == ["srs"]:
            srs(cfg)
        elif cmds == ["verify"]:
            verify_run(cfg, run_id)
        elif cmds == ["commit"]:
            commit(cfg)
        elif cmds == ["pin"]:
            pin(cfg, plan(cfg, build_table(cfg, force=False)[1]))
        else:
            if "data" in cmds:
                data(cfg)
            if "build" in cmds:
                build(cfg, force=a.force)
            if "run" in cmds:
                run_id = run(cfg)
            if "sign" in cmds:
                sign(cfg, run_id)
        return 0
    except LabError as e:
        print(f"ERROR ({e.code}): {e}", file=sys.stderr, flush=True)
        return e.code
    except KeyboardInterrupt:
        return 130
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
