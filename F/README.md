# Zero-knowledge two-sample F test

This package proves a two-sample F test for the ratio of two variances with EZKL
zero-knowledge proofs, without revealing the data. C0 computes the F statistic and its
degrees of freedom from hashed data. C1 selects the row of a lookup table for (df1, df2).
C2 turns F and that row into a p-value. The three proofs are linked by Poseidon hashes,
which are checked after verification.

```
F = (s1^2 / SIGMA1_SQ) / (s2^2 / SIGMA2_SQ)     df1 = n1 - 1     df2 = n2 - 1
p per tail:  upper P(F' >= F)    lower P(F' <= F)    two min(1, 2 min(lower, upper))
```

## Files

| File | Role |
|---|---|
| `f_test.sh` | the only file to run: settings, steps, environment |
| `run_setup_pro.py` | runner: data, build, run, sign, hash checks, result files |
| `circuit_c0.py` | C0: F, df1, df2 and the input gate |
| `circuit_c1.py` | C1: the lookup table and the one-hot row selection |
| `circuit_c2.py` | C2: p of one tail from F and the table row |
| `make_datasets_f.py` | dataset store and the `data` step |
| `datasets/` | the store: `registry.json`, `registry.xlsx`, `raw/`, `standard/` |
| `examples/raw/penguins.xlsx` | the raw Palmer Penguins file (sheet `penguins`) |
| `lookup_tables/` | the included table `fmc_n51x51_mc100000_seed0_all.csv` and its `.json` |
| `tests/` | pytest tests |
| `requirements.txt`, `Dockerfile` | Python packages (ezkl 23.0.5), container image |

The steps create `runs/`, `artifacts/`, `logs/`, `jobs/`, `published/` and `private/`.
`private/` holds the secret salt key. Never publish or zip it.

## Setup

Run this once from the `F` folder:

```bash
bash ../create_zkpenv.sh
```

It makes the micromamba env `zkpenv` with pinned versions (Python 3.10, ezkl 23.0.5,
torch 2.9.0 CPU, numpy 2.1.2, scipy 1.15.3, onnx 1.19.1, the same pins as
`requirements.txt`) and downloads the public KZG SRS files k17 to k22 (sha256 checked).
`f_test.sh` also calls it when the env or the SRS is missing.

By default the env and SRS live in `<repository root>/micromamba`. To use another place,
set `ZK_HOME=/path/to/micromamba`. The first log lines show the env, SRS and Python used.

## Run

```bash
bash f_test.sh                  # the steps in STEPS (default: data build run sign)
bash f_test.sh build run sign   # only the given steps
```

| Step or command | What it does |
|---|---|
| `data` | registers `RAW_FILE` in the dataset store and checks every version |
| `build` | makes or reuses the lookup table, then compiles C0, C1 and one C2 per tail, with keys |
| `run` | one test per `PAIRS` entry: inputs, witnesses, mock check, scipy reference |
| `sign` | proves and verifies every circuit, checks the hashes, runs the negative controls |
| `check` | validates the dataset store only |
| `list` | prints the dataset registry |
| `srs` | downloads the SRS files `SRS_MIN` to `SRS_MAX` |
| `verify [--run ID]` | verifies the proofs and hashes of a run again |
| `commit` | writes salted data hashes to `published/commitment_<date>.json` |
| `pin` | writes the vk sha256 of the circuits to `published/pinned_vk.json` |
| `build --force` | rebuilds everything |
| `clean` / `clean --yes` | lists / deletes the proving keys (vk and settings are kept) |
| `--help` | prints the help text |

Settings are environment variables given for one call:

```bash
SCALE_C0=12 SCALE_C1=12 bash f_test.sh build run sign
```

On a terminal the bash file restarts itself inside tmux (session `f_test`) and writes
`logs/f_test_<date>.log`. Detach with Ctrl+B then D, and reattach with
`tmux attach -t f_test`. `USE_TMUX=no` turns this off. For long jobs use
`bash f_test.sh start [steps]`, then `status`, `logs`, `stop` or `resume`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| DATASET_NAME, DATASET_VERSION | penguins, latest | dataset to run |
| A_LEVELS | female male | the two levels of column A (sample 1, sample 2) |
| PAIRS | 10,10 15,15 ... 50,50 | n1,n2 per test |
| SAMPLE_SEED | 110 | seed for drawing the samples |
| SIGMA1_SQ, SIGMA2_SQ | 1, 1 | variances under H0 |
| N1_MAX, N2_MAX | 51, 51 | C0 capacity per sample and table size |
| SCALE_C0 / C1 / C2 | 14 / 14 / 10 | input scale of each circuit |
| DECOMP_C0 / C1 / C2 | "16 5" / "14 2" / "16 5" | ezkl decomposition base and legs |
| LOGROWS_C0 / C1 / C2 | 17 / 17 / 18 | circuit size (2^LOGROWS rows) |
| X_MAX, X_MIN | auto (64, 1/64) | range of F in C2 |
| TAILS | upper lower two | C2 circuits to build |
| RUN_TAILS | two | tails to run and sign ("" = TAILS) |
| N_MC | 100000 | Monte Carlo draws per table cell |
| TABLE_SEED | 0 | seed of the table's random streams |
| TAIL_POINTS | all | refit points: `all` (80) or `extreme` (10) |
| TABLE_WORKERS, REUSE_TABLE | auto, yes | table processes; reuse a saved table |
| NONCE, SALT_KEY | secret, private/salt.key | per-test nonce; key for the data salt |
| PINNED_VK, DATA_COMMITMENT | "" | files from `pin` and `commit`, used by verify and sign |
| SRS_MIN, SRS_MAX | 17, 22 | SRS range for `srs` |

There is no ezkl calibrate. The build prints the rows each circuit needs.

## Data

| Dataset | Rows | Data sha256 | Column used | Groups (A = sex) |
|---|---|---|---|---|
| penguins@v1 | 333 | `1f447756e709...` | `flipper_length_mm` | female 165, male 168 |

It is made from `examples/raw/penguins.xlsx`, sheet `penguins`, with
`COLUMN_MAP="A=sex value=flipper_length_mm"` and `VALUE_MULT=1`. 11 rows with an empty
field are dropped. Palmer Penguins is CC0. Cite Horst, Hill and Gorman 2020,
palmerpenguins 0.1.0, doi:10.5281/zenodo.3960218, and Gorman, Williams and Fraser 2014,
PLoS ONE 9(3): e90081.

Standard data has the columns `A, value`. The store keeps each raw file unchanged in
`datasets/raw/<name>/vN/` and the converted data in `datasets/standard/<name>/vN/data.xlsx`.
Nothing is overwritten. A new mapping of the same raw file becomes a revision `vN_r2`.

To add your own file:

```bash
DATASET_NAME=my_data RAW_FILE=/path/to/my_data.xlsx RAW_SHEET=Sheet1 \
COLUMN_MAP="A=group_column value=value_column" ROW_FILTER="group_column=x|y" \
VALUE_MULT=1 A_LEVELS="x y" bash f_test.sh data build run sign
```

`ROW_FILTER` keeps rows by raw column value (`|` = or, `;` = and). `SOURCE` and `LICENCE`
are stored with the dataset record.

## Method

Each test draws n1 values of sample 1 and n2 of sample 2 from one stream:
`np.random.seed(SAMPLE_SEED)`, then sample 1, then sample 2.

C0 takes both samples padded to N1_MAX and N2_MAX, SIGMA1_SQ, SIGMA2_SQ, n1, n2 and a
secret nonce, all as hashed inputs. It publishes hashes of (F, nonce), (df1, df2, nonce)
and a gate that is 0 only when both paddings are 0 and n1, n2 are whole numbers in
[2, N_MAX]. Each sample also carries 3 secret salt elements, derived from `SALT_KEY`, so
the data hash cannot be confirmed by guessing.

C1 holds the lookup table as a constant that is part of the verifying key. The table has one
row of Box-Cox parameters (lambda, mu, sigma) per (df1, df2). Each row is built in two
steps:

1. Monte Carlo start: `N_MC` draws of F(df1, df2) from
   `np.random.default_rng([TABLE_SEED, df1, df2])`, a Box-Cox MLE for lambda, and the mean
   and SD of the transformed draws for mu and sigma.
2. Tail refit: Nelder-Mead refits lambda, mu and sigma to the exact upper-tail p at the
   tail points (80 points, p 0.499 to 0.0001, for `TAIL_POINTS=all`).

Each cell has its own random stream, so the table does not depend on the number of cores.
C1 selects the row with two one-hot masks. Its output `viol` is 0 only when both masks are
one-hot and point at C0's df1 and df2, so the prover cannot choose the row. C1 outputs the
row of (df1, df2) and the row of the swapped cell (df2, df1).

C2 computes y = log F (1 + t/2 (1 + t/3 (...))) with t = lambda log F, then
z = (y - mu) / sigma and p from erf:

| Tail | p |
|---|---|
| upper | 1 - Phi(z) |
| lower | the upper formula with the swapped cell at 1/F, since P(F(d1,d2) <= x) = P(F(d2,d1) >= 1/x) |
| two | min(1, 2 min(upper, lower)) |

F is clipped to [X_MIN, X_MAX]. One C2 is compiled per tail. C0 and C1 are proved once
per test and shared by the tails.

`sign` checks, from the verified proofs:

```
C0.gate == hash(0)        C1.viol == hash(0)
C0.k_ref == C1.k_in       C1.a_ref == C2.lms_claim        C0.f_ref == C2.x_in
C0.variance_in_1 == hash(SIGMA1_SQ)    C0.variance_in_2 == hash(SIGMA2_SQ)
```

It then runs negative controls that must all be rejected: an altered p, a C2 proof from
another test, a C2 proof checked with another tail's key, a wrong sigma1^2, and the hash of
each sample without its salt.

`verify` and `sign` use only the verifier's own circuits, and the SRS must be the public one.

## Outputs

```
lookup_tables/       fmc_n<N>x<N>_mc<N_MC>_seed<TABLE_SEED>_<TAIL_POINTS>.csv + .json
artifacts/table/     <table>/table_accuracy.csv
artifacts/c0|c1|c2/  model.onnx settings.json network.compiled pk.key vk.key manifest.json
runs/<run id>/       input/ witness/ proofs/ results.csv/.xlsx timings.csv/.xlsx
                     run_config.json sign_summary.json
```

`results.csv` has one row per test and tail. Main columns: dataset, dataset_version, tail,
A_1, A_2, n1, n2, df1, df2, F_scipy, F_zkp, lam, mu, sigma, p_scipy, p_table_float, p_zkp,
abs_err_p, p_zkp_verified, verified, hashes_consistent, data_sha256, raw_sha256.

`timings.csv` has, per circuit, witness, prove and verify time, CPU %, RSS mean and
variance, peak prove memory, pk and vk size, plus scipy_pvalue, zkp_pvalue,
abs_error_pvalue and total_time (minutes).

## Tests

```bash
/path/to/micromamba/envs/zkpenv/bin/python -m pytest -q tests
```

| File | Checks |
|---|---|
| `test_reference.py` | the reference F and p equal scipy |
| `test_notebook.py` | the drawn samples and F match the reference sampling |
| `test_table.py` | table order, parallel equality, C1 row selection and rejection of wrong masks, C2 in float, table accuracy |
| `test_tails.py` | the upper, lower and two-sided tails |
| `test_security.py` | nonce, salt key, SRS check, pinned vk, data commitment |
| `test_commit_float32.py` | `commit` hashes the data as float32, as ezkl reads it |
| `test_lab_c0_fingerprint.py` | C0 and the first table cells match `lab_c0_fingerprint.json` |
| `test_letter_columns.py` | the `A, value` columns and `COLUMN_MAP` |
| `test_timing_columns.py` | the timings.csv columns |

## Docker

```bash
docker build -t f-test .
V="-v $PWD/datasets:/app/datasets -v $PWD/artifacts:/app/artifacts -v $PWD/runs:/app/runs \
   -v $PWD/lookup_tables:/app/lookup_tables -v $PWD/private:/app/private \
   -v /path/to/micromamba/srs:/opt/conda/srs"
docker run --rm $V f-test srs
docker run --rm $V -e SCALE_C0=16 f-test build run sign
```

Every setting can be given with `-e VAR=value`.

## Reproduce the paper results

### Data

Palmer Penguins (`examples/raw/penguins.xlsx`, sheet `penguins`, CC0), cited as in
the Data section.

Dataset `penguins@v1`: `flipper_length_mm`, A = `sex`, female (165) vs male (168). 11 rows
with an empty field are dropped. Data sha256 `1f447756e709...`. H0: sigma1^2 = sigma2^2,
two-sided. Pairs 10,10 15,15 ... 50,50, with both groups drawn from one RandomState(110)
stream (female first).

### Lookup table

The table is included and reused: `lookup_tables/fmc_n51x51_mc100000_seed0_all.csv`. It has
51 x 51 cells. For each (df1, df2) cell, a Box-Cox start comes from 100,000 Monte Carlo
draws (boxcox_normmax MLE, mean and sd of the transformed draws). Then Nelder-Mead refits
lambda, mu and sigma to the exact p at 80 tail points (p 0.499 to 0.0001). TABLE_SEED is 0.

### Settings

Defaults in `f_test.sh`: LOGROWS C0/C1/C2 = 17/17/18, DECOMP "16 5" / "14 2" / "16 5",
X_MAX auto (= 64), ezkl 23.0.5, no calibration. Scale configs <C0, C1, C2>: <10,10,10>,
<12,12,10>, <14,14,10>, <12,12,12>, <14,14,12>.

### Commands

Run one config after the other, inside tmux. First run `bash ../create_zkpenv.sh` once.

```bash
cd F
export ZK_HOME=/path/to/micromamba USE_TMUX=no TAILS=two RUN_TAILS=two
STEPS=data bash f_test.sh                 # registers / checks the data (sha256 1f447756e709...)
for cfg in "10 10 10" "12 12 10" "14 14 10" "12 12 12" "14 14 12"; do
  set -- $cfg
  export SCALE_C0=$1 SCALE_C1=$2 SCALE_C2=$3 RUN_LABEL=pg_s$1_c2s$3
  STEPS="build run" bash f_test.sh && STEPS=sign bash f_test.sh
done
```

`build run` compiles the circuits, makes the keys, and makes the witness and mock check
for every pair. `sign` runs in its own process: it proves C0, C1 and C2, verifies, checks
the hashes, and runs the negative controls (altered p, swapped C2, wrong tail key and
wrong H0 must all be rejected).

### Hardware

16 cores, 95 GB RAM, one job per machine. Every F circuit stays below 15 GB.

### Outputs

Each run writes `runs/<run id>/results.csv` (scipy exact p, ZKP p, errors, verified,
hashes_consistent, dataset name, version and sha256) and `timings.csv` (prove time, peak
and mean RSS, CPU % per circuit).

To make the tables and the figure, copy the `runs/` folders into `Plot_results/F/runs/`
and run, from the repository root, with the zkpenv Python:

```bash
python Plot_results/aggregate_results.py --name f --folder Plot_results/F
```

This writes `f_results.xlsx`, `f_timings.xlsx` and `zkp_f_results.pdf` in `Plot_results/`.
