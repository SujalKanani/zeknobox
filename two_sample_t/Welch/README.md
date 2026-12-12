# Zero-knowledge two-sample t test, Welch

This package proves a two-sample t test without the equal-variance assumption (Welch) with
EZKL zero-knowledge proofs, without revealing the data. C0 computes |t| and df = floor(v)
from the two hashed samples. C1 proves the row of a Box-Cox lookup table of |t(df)| for
that df. C2 turns |t| and the row into the two-sided p-value. The three proofs are linked
by Poseidon hashes that are checked after verification.

```
|t| = |x̄1 − x̄2| / √(s1²/n1 + s2²/n2)
v   = (s1²/n1 + s2²/n2)² / ((s1²/n1)²/(n1−1) + (s2²/n2)²/(n2−1))      df = floor(v)
p   = P(|T_df| ≥ |t|)          (two-sided)
```

## Files

| File | Role |
|---|---|
| `t_test_welch.sh` | the only file you edit or run: settings, steps, environment |
| `run_setup_pro.py` | runner: data, build, run, sign, verify, hash checks, result files |
| `circuit_c0_welch.py` | C0: \|t\| and floor(v) from the two samples |
| `circuit_c1.py` | C1: the lookup table and the one-hot row lookup |
| `circuit_c2.py` | C2: p from \|t\| and the table row (λ, μ, σ) |
| `make_datasets_t.py` | dataset store and the `data` step |
| `datasets/` | the store: `registry.json`, `registry.xlsx`, `raw/`, `standard/` (holds penguins@v1) |
| `examples/raw/penguins.xlsx` | the Palmer Penguins raw file |
| `tests/` | pytest tests |
| `requirements.txt`, `Dockerfile` | Python packages (ezkl 23.0.5) and container image |

There is no shipped lookup table. The first `build` makes it in `lookup_tables/` from the
settings `N_LOOKUP`, `N_MC` and `TABLE_SEED`, and later runs reuse it. The package also
makes `artifacts/`, `runs/`, `logs/`, `jobs/`, `published/` and `private/` when you run
it.

## Setup

From the repository root, run once:

```bash
bash create_zkpenv.sh
```

It downloads micromamba, makes the env `zkpenv` with pinned versions (Python 3.10,
ezkl 23.0.5, torch 2.9.0 CPU, numpy, scipy, onnx, pandas, openpyxl, psutil, pytest) and
downloads the public SRS files kzg17 to kzg22 (sha256 checked). The bash file calls
`../../create_zkpenv.sh` itself when the env, its SRS or a library is missing. By default
the env lives in `micromamba/` next to the repository root. To use another place, set
`ZK_HOME=/path/to/micromamba`.

## Run

```bash
cd two_sample_t/Welch
bash t_test_welch.sh                    # STEPS (default: data build run sign)
bash t_test_welch.sh build run sign     # the given steps
```

| Step or command | What it does |
|---|---|
| `data` | registers `RAW_FILE` in the store, or checks it if it is already there |
| `build` | makes or reuses the lookup table, compiles C0, C1, C2 and makes their keys |
| `run` | one test per `PAIRS` entry: inputs, witnesses, mock check, scipy reference |
| `sign` | proves and verifies every circuit, checks the hashes, runs the negative controls |
| `check` | validates the dataset store only |
| `list` | prints the dataset registry |
| `srs` | downloads the SRS files `SRS_MIN` to `SRS_MAX` |
| `verify [--run ID]` | verifies the proofs and hashes of a run again |
| `commit` | writes the salted data hashes to `published/commitment_<date>.json` |
| `pin` | writes the vk sha256 of the circuits to `published/pinned_vk.json` |
| `build --force` | rebuilds everything |
| `clean`, `clean --yes` | lists the proving keys, or deletes them (vk and settings stay) |
| `start`, `status`, `logs`, `stop`, `resume`, `autostart on` | background job that survives an SSH disconnect |
| `--help` | prints the help text |

Settings are environment variables, for example:

```bash
SCALE_C0=12 PAIRS="20,20 50,60" bash t_test_welch.sh build run sign
```

On a terminal the bash file restarts itself inside tmux (session `t_test_welch`) and
writes the log to `logs/t_test_welch_<date>.log`. Detach with Ctrl+B then D, and reattach
with `tmux attach -t t_test_welch`. `USE_TMUX=no` runs it in the current shell.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `DATASET_NAME`, `DATASET_VERSION` | penguins, latest | dataset in the store |
| `RAW_FILE`, `RAW_SHEET` | examples/raw/penguins.xlsx, penguins | raw file for the `data` step |
| `COLUMN_MAP` | A=sex value=flipper_length_mm | standard column = raw column |
| `ROW_FILTER` | "" (all rows) | keep rows, e.g. `sex=male\|female` |
| `VALUE_MULT` | 1 | value = raw value × VALUE_MULT |
| `A_LEVELS` | female male | the two levels of A (sample 1, sample 2) |
| `PAIRS` | 10,10 20,20 … 100,100 | n1,n2 per test |
| `SAMPLE_SEED` | 110 | seed of the draw |
| `N1_MAX`, `N2_MAX` | 1024, 1024 | C0 capacity of each sample |
| `N_LOOKUP` | 2048 | table rows df 1..N_LOOKUP (at least N1_MAX + N2_MAX − 2) |
| `N_MC`, `TABLE_SEED` | 100000, 0 | Monte Carlo draws per row, table seed |
| `P_FORMULA` | upper | C2 p = 1 − Φ(z) |
| `SCALE_C0`, `SCALE_C1`, `SCALE_C2` | 14, 14, 10 | input scale of each circuit |
| `DECOMP_C0`, `DECOMP_C1`, `DECOMP_C2` | "16 5", "14 2", "16 5" | decomposition base (log2) and legs |
| `LOGROWS_C0`, `LOGROWS_C1`, `LOGROWS_C2` | 21, 20, 20 | circuit size 2^LOGROWS |
| `X_MAX`, `X_MIN` | auto (100), auto | C2 range of \|t\| |
| `TAILS` | two | p rows per test in results.csv (`two`, `upper`, `lower`) |
| `NONCE`, `SEED` | secret, 12345 | nonce source (`seed` uses SEED, tests only) |
| `SALT_KEY` | private/salt.key | secret key that salts the data hashes |
| `PINNED_VK`, `DATA_COMMITMENT` | "" | files from `pin` and `commit` for `verify` and `sign` |
| `RUN_LABEL`, `RUN_ID` | "" | tag in the run id; run to sign or verify |

There is no ezkl calibrate. The values go straight into the circuit settings, and the
build prints the rows each circuit needs.

## Data

The store holds one dataset:

| Name | Version | Rows | Data sha256 | Used |
|---|---|---|---|---|
| penguins | v1 | 333 (female 165, male 168; 11 rows without sex dropped) | 1f447756e709... | A = sex, value = flipper_length_mm |

The test compares the mean flipper length of female (sample 1) and male (sample 2)
penguins. The draw follows `np.random.seed(SAMPLE_SEED)`, then n1 female values, then n2
male values from the same stream.

Palmer Penguins: Horst A. M., Hill A. P., Gorman K. B. (2020). palmerpenguins: Palmer
Archipelago (Antarctica) penguin data. R package 0.1.0, doi:10.5281/zenodo.3960218. Data
from Gorman K. B., Williams T. D., Fraser W. R. (2014). Licence CC0 1.0.

To add your own file, set the data settings and run the `data` step:

```bash
STEPS=data DATASET_NAME=my_data RAW_FILE=/path/to/my_data.xlsx RAW_SHEET=Sheet1 \
  COLUMN_MAP="A=group_column value=value_column" ROW_FILTER="" VALUE_MULT=1 \
  bash t_test_welch.sh
```

The raw file is copied unchanged to `datasets/raw/<name>/vN/`, and the standard data
(columns `A, value`) goes to `datasets/standard/<name>/vN/data.xlsx`. `registry.json`
records the raw and data sha256 of every version. The same file again is recognised and
reused. Then set `A_LEVELS` for your data. Keep |value| × 2^SCALE_C0 below 2^24.

## Method

- C0 takes the two samples padded to N1_MAX and N2_MAX, and n1, n2, as hashed inputs,
  plus a secret nonce. It publishes hashes of (|t|, nonce), (df, nonce), a gate that is 0
  only when both paddings are 0 and n1, n2 are whole numbers in [2, N1_MAX] and
  [2, N2_MAX], and the sign of t (−1, 0 or +1).
- C1 holds the lookup table as a fixed parameter in its verifying key, one row (λ, μ, σ)
  per df = 1..N_LOOKUP. A one-hot mask picks the row of C0's df. A violation output must
  be 0, so the prover cannot choose the row.
- C2 computes the Box-Cox transform of |t|, z = (y − μ)/σ and p = 1 − Φ(z).

The table: for each df, N_MC Monte Carlo draws of t(df) from one random stream with seed
TABLE_SEED, then a Box-Cox MLE fit of |t| and the mean and standard deviation of the
transformed draws. The rows are computed on all cores. The build writes the table accuracy
to `artifacts/table/<table>/table_accuracy_upper.csv`.

The run checks that C0's df equals floor(v) from scipy. `results.csv` reports the scipy p
at the real v (`p_scipy`) and at floor(v) (`p_scipy_floor_df`).

Tails: only the two-sided p is a proof output. `upper` = P(T ≥ t) is p/2 when t > 0,
1 − p/2 when t < 0 and 0.5 when t = 0, and `lower` = 1 − upper. Both come from the
verified C2 p and the sign of t in the verified C0 proof.

`sign` checks, from the verified proofs:

```
C0.gate == hash(0)        C1.viol == hash(0)
C0.k_ref == C1.k_in       C1.a_ref == C2.lms_claim        C0.f_ref == C2.x_in
C0.s_ref in {hash(-1), hash(0), hash(+1)}
```

Negative controls must be rejected: an altered p, another test's C2 proof, the opposite
sign of t, and the hash of each sample without its salt. `verify` and `sign` use only the
verifier's own circuits, the public SRS, and `PINNED_VK` and `DATA_COMMITMENT` when given.
Keep `runs/` and `private/` private. Publish the proofs and `published/`.

## Outputs

```
lookup_tables/        tabs_n<N_LOOKUP>_mc<N_MC>_seed<TABLE_SEED>.csv + .json
artifacts/c0|c1|c2/   model.onnx settings.json network.compiled pk.key vk.key manifest.json
runs/<run id>/        input/ witness/ proofs/ results.csv/.xlsx timings.csv/.xlsx
                      run_config.json sign_summary.json
```

`results.csv` has one row per test and tail. Main columns: `test`, `tail`, `dataset`,
`dataset_version`, `data_sha256`, `A_1`, `A_2`, `n1`, `n2`, `df`, `t_scipy`, `t_zkp`,
`t_sign`, `p_scipy`, `p_scipy_floor_df`, `p_zkp`, `abs_err_p`, `p_zkp_verified`,
`verified`, `hashes_consistent`.

`timings.csv` has one row per test (the proofs are shared by the tails): sample sizes,
scales, witness, prove and verify time per circuit, CPU and memory, pk and vk size,
`scipy_pvalue`, `zkp_pvalue`, `abs_error_pvalue` and `total_time`.

## Tests

```bash
$ZK_HOME/envs/zkpenv/bin/python -m pytest -q tests
```

- `test_reference.py`: the reference against scipy `ttest_ind(equal_var=False)`, C0
  against the reference, the gate.
- `test_notebook.py`: the draw equals the reference `create_cohort`.
- `test_table.py`: the lookup table, C1 and C2.
- `test_tails.py`: the tails, the sign output and the one-sided p.
- `test_security.py`: nonce, salted hashes, commitment, pinned vk and SRS checks.
- `test_commit_float32.py`: the commit hash equals the hash C0 publishes.
- `test_letter_columns.py`: the letter columns of the store.
- `test_lab_c0_fingerprint.py`: the C0 code matches its stored fingerprint.
- `test_timing_columns.py`: the scale columns of timings.csv.

## Docker

```bash
docker build -t t-test-welch .
V="-v $PWD/datasets:/app/datasets -v $PWD/artifacts:/app/artifacts -v $PWD/runs:/app/runs \
   -v $PWD/lookup_tables:/app/lookup_tables -v $PWD/private:/app/private \
   -v /path/to/micromamba/srs:/opt/conda/srs"
docker run --rm $V t-test-welch build run sign
```

Any setting can be given with `-e VAR=value`.

## Reproduce the paper results

The paper's experiments use `Chi2/`, `F/` and `two_sample_t/Pooled/` (see their READMEs).
To run this test on the shipped Penguins data with the default settings:

```bash
cd two_sample_t/Welch
export ZK_HOME=/path/to/micromamba USE_TMUX=no
STEPS=data bash t_test_welch.sh            # checks penguins@v1 (sha256 1f447756e709...)
STEPS="build run" bash t_test_welch.sh && STEPS=sign bash t_test_welch.sh
```

To run it at the scales used for the other tests:

```bash
for cfg in "10 10 10" "12 12 10" "14 14 10" "12 12 12" "14 14 12"; do
  set -- $cfg
  export SCALE_C0=$1 SCALE_C1=$2 SCALE_C2=$3 RUN_LABEL=pg_s$1_c2s$3
  STEPS="build run" bash t_test_welch.sh && STEPS=sign bash t_test_welch.sh
done
```
