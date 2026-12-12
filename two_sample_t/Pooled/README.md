# Two-sample t test, pooled

This package proves Student's two-sample t test (equal variances, pooled) with EZKL
zero-knowledge proofs, without revealing the data. Circuit C0 computes |t| and df from
the hashed data. Circuit C1 proves the lookup-table row (λ, μ, σ) for that df. Circuit C2
proves the two-sided p-value. The three proofs are linked by Poseidon hashes, which are
checked after verification.

```
sp² = ((n1 - 1) s1² + (n2 - 1) s2²) / (n1 + n2 - 2)
|t| = |x̄1 - x̄2| / (sp √(1/n1 + 1/n2))         df = n1 + n2 - 2
p   = P(|T_df| > |t|)  (two-sided)
```

## Files

| File | Role |
|---|---|
| `t_test_pooled.sh` | the only file to edit or run: settings, steps, environment |
| `run_setup_pro.py` | runner: datasets, scipy reference, data / build / run / sign, hash checks, result files |
| `circuit_c0_pooled.py` | C0: \|t\|, df, gate and the hashed sign of t |
| `circuit_c1.py` | C1: lookup table (Box-Cox rows of \|t(df)\|) and the one-hot lookup circuit |
| `circuit_c2.py` | C2: p from \|t\| and λ, μ, σ |
| `make_datasets_t.py` | dataset store and the `data` step |
| `datasets/` | the store: `registry.json`, `registry.xlsx`, `raw/`, `standard/` (holds `penguins` v1) |
| `examples/raw/penguins.xlsx` | the Palmer Penguins data |
| `lookup_tables/` | the included table `tabslab_n2048_mc100000_seed0_all.csv` (+ `.json`), reused by the build |
| `tests/` | pytest tests |
| `requirements.txt`, `Dockerfile` | Python packages (ezkl 23.0.5), container image |

The package makes `runs/`, `artifacts/`, `logs/`, `jobs/`, `published/` and `private/`
when it runs. `private/` holds the secret salt key. Never publish or zip it.

## Setup

From the repository root, run once:

```bash
bash create_zkpenv.sh
```

It downloads micromamba, makes the env `zkpenv` with pinned versions (Python 3.10,
ezkl 23.0.5, torch 2.9.0 CPU, numpy 2.1.2, scipy 1.15.3, onnx 1.19.1, the same pins as
`requirements.txt`) and downloads the public SRS kzg17 to kzg22 (sha256 checked). The
bash file also calls it when the env, its `srs/` folder or a library is missing.

The env lives in `<folder holding the repository>/micromamba`. To use another place, set
`ZK_HOME=/path/to/micromamba`. The first log lines show env, srs and python.

## Run

```bash
cd two_sample_t/Pooled
bash t_test_pooled.sh                  # STEPS (default: data build run sign)
```

| Command | What it does |
|---|---|
| `data` | registers `RAW_FILE` as `DATASET_NAME` in the store and checks every version |
| `build` | makes or reuses the lookup table, compiles C0, C1, C2, makes the keys |
| `run` | one test per `PAIRS` entry: inputs, witnesses, mock, gates, scipy reference |
| `sign` | proves and verifies every circuit, checks the hashes, runs the negative controls |
| `check` | validates the datasets only |
| `list` | lists the dataset registry |
| `srs` | downloads the KZG SRS files `SRS_MIN` to `SRS_MAX` |
| `verify [--run ID]` | re-verifies the proofs and hashes of a run |
| `commit` | salted data hashes of every test to `published/commitment_<date>.json` |
| `pin` | vk sha256 of the circuits to `published/pinned_vk.json` |
| `build --force` | rebuilds everything |
| `clean` / `clean --yes` | lists / deletes the proving keys (vk and settings are kept) |
| `--help` | prints the help text |

Give settings as environment variables for one call:

```bash
SCALE_C0=12 SCALE_C1=12 bash t_test_pooled.sh build run sign
PAIRS="20,20 50,50" bash t_test_pooled.sh run sign
```

On a terminal the bash file restarts itself in tmux (session `t_test_pooled`), with the
log in `logs/t_test_pooled_<date>.log`. `USE_TMUX=no` turns this off. For long jobs use
`bash t_test_pooled.sh start | status | logs | stop | resume | autostart on|off`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `DATASET_NAME`, `DATASET_VERSION` | `penguins`, `latest` | dataset in the store |
| `COLUMN_MAP` | `A=sex value=flipper_length_mm` | standard column = raw column |
| `A_LEVELS` | `female male` | the two levels of column A (sample 1, sample 2) |
| `PAIRS` | `10,10 20,20 ... 100,100` | n1,n2 per test |
| `SAMPLE_SEED` | 110 | seed of the sample draw |
| `N1_MAX`, `N2_MAX`, `N_LOOKUP` | 1024, 1024, 2048 | C0 capacity per sample, table rows (df 1 to N_LOOKUP, at least N1_MAX + N2_MAX - 1) |
| `TABLE_METHOD` | `lab` | table method: `lab`, `tailopt` or `mc` |
| `P_FORMULA` | `auto` | C2 formula; auto = the formula the table was fitted to |
| `N_MC`, `TABLE_SEED`, `TAIL_POINTS` | 100000, 0, `all` | Monte Carlo draws per row, table seed, tail refit points (`all` 80, `extreme` 10) |
| `SCALE_C0` / `C1` / `C2` | 14 / 14 / 10 | input scales |
| `LOGROWS_C0` / `C1` / `C2` | 17 / 17 / 18 | circuit sizes |
| `DECOMP_C0` / `C1` / `C2` | `16 5` / `14 2` / `16 5` | decomposition base (log2) and legs |
| `X_MAX`, `X_MIN` | `auto` (100), `auto` | range of \|t\| in C2 |
| `TAILS` | `upper lower two` | p rows per test in results.csv |
| `NONCE`, `SALT_KEY` | `secret`, `private/salt.key` | secret nonce, secret salt key |
| `PINNED_VK`, `DATA_COMMITMENT` | empty | files from `pin` and `commit`, used by `verify` |
| `RUN_LABEL` | empty | tag in the run id |

There is no ezkl calibrate. These values go straight into `gen_settings`.

## Data

| Dataset | Rows used | Column | Data sha256 |
|---|---|---|---|
| `penguins@v1` | female 165, male 168 (11 rows with an empty field dropped) | `flipper_length_mm`, A = `sex` | `1f447756e709...` |

Made from `examples/raw/penguins.xlsx`, sheet `penguins`, `VALUE_MULT=1`. Palmer Penguins
(CC0): Horst, Hill and Gorman 2020, palmerpenguins 0.1.0, doi:10.5281/zenodo.3960218;
Gorman, Williams and Fraser 2014, PLoS ONE 9(3): e90081.

Standard data has the columns `A, value`. Samples are drawn with
`np.random.seed(SAMPLE_SEED)`, then `sample(n=n1)` from level 1 and `sample(n=n2)` from
level 2, from one stream, level 1 first.

To add your own data, put the file in `datasets/raw/` (for example
`datasets/raw/my_data.xlsx`) or give it as `RAW_FILE`, then run the data step:

```bash
DATASET_NAME=my_data RAW_FILE=/path/to/my_data.xlsx RAW_SHEET=Sheet1 \
COLUMN_MAP="A=group value=score" A_LEVELS="a b" bash t_test_pooled.sh data
```

`ROW_FILTER` keeps only some rows and `VALUE_MULT` multiplies the values. The raw file is
never edited. A new mapping of the same file becomes a revision `vN_r2`.

## Method

C0 takes the two samples padded to N1_MAX and N2_MAX, n1, n2 and a secret nonce. It
publishes hashes of (|t| capped at X_MAX, nonce), (df, nonce), a gate that must be 0
(padding, whole n, 2 ≤ n ≤ N_MAX) and the sign of t (`s_ref`, sign of mean A_1 - mean A_2).
The data are hashed with secret salt elements made from `SALT_KEY`.

C1 holds the lookup table as a constant in the verifying key. A one-hot mask must
pick exactly the row of C0's df, so the prover cannot choose λ, μ, σ. Each row starts from
`N_MC` Monte Carlo draws of t(df) (seeds from one `default_rng(TABLE_SEED)` stream), then
(λ, μ, σ) is refit at exact tail quantiles (`TAIL_POINTS`). Rows are computed on all cores.

C2 Box-Cox transforms |t| with λ, computes z = (y - μ)/σ and p = 1 - |erf(z/√2)|, the
two-sided p. C2 rescales C0's values to its own scale after hashing, so the hashes match.

Only the two-sided p is proved. `sign` derives the other tails from it and C0's verified
sign: upper = p/2 if t > 0, 1 - p/2 if t < 0, 0.5 if 0; lower = 1 - upper.

`sign` checks, from the verified proofs:

```
C0.gate == hash(0)        C1.viol == hash(0)
C0.k_ref == C1.k_in       C1.a_ref == C2.lms_claim        C0.f_ref == C2.x_in
C0.s_ref in {hash(-1), hash(0), hash(+1)}
```

Negative controls that must be rejected: an altered p, a C2 proof from another test,
unsalted data hashes for both samples, and the opposite sign of t.

## Outputs

```
artifacts/table/<table>/table_accuracy_<P_FORMULA>.csv
artifacts/c0|c1|c2/<label>__<fp8>/  model.onnx settings.json network.compiled pk.key vk.key manifest.json
runs/<run_id>/  input/ witness/ proofs/ results.csv/.xlsx timings.csv/.xlsx
                run_config.json sign_summary.json
```

`results.csv` has one row per test and tail: `A_1`, `A_2`, n1, n2, `tail`, `t_sign`,
`p_scipy`, `p_zkp`, `abs_err_p`, `p_zkp_verified`, `hashes_consistent`, and dataset name,
version and sha256. `timings.csv` has one row per test: witness, prove and verify time per
circuit, CPU %, RSS mean and peak, pk/vk size, scales, and total time in minutes.

## Tests

```bash
/path/to/micromamba/envs/zkpenv/bin/python -m pytest -q tests
```

| File | Checks |
|---|---|
| `test_reference.py` | reference vs scipy `ttest_ind(equal_var=True)`, C0 vs the reference, the gate, the dataset store |
| `test_table.py` | lookup table, C1 one-hot circuit, C2 |
| `test_lab_c0_fingerprint.py` | C0 syntax-tree fingerprints and the table rows for df 1 to 8 |
| `test_tails.py` | TAILS setting, per-tail reference, derived tails, `s_ref`, result columns |
| `test_security.py` | secret nonce, salted hashes, commitment, pinned vk, SRS check |
| `test_commit_float32.py` | `commit` hash equals the hash C0 publishes (float32 inputs) |
| `test_letter_columns.py` | letter columns `A, value` and revisions |
| `test_timing_columns.py` | scale columns in timings.csv |

## Docker

```bash
docker build -t t-test-pooled .
V="-v $PWD/datasets:/app/datasets -v $PWD/artifacts:/app/artifacts -v $PWD/runs:/app/runs \
   -v $PWD/lookup_tables:/app/lookup_tables -v $PWD/private:/app/private \
   -v /path/to/micromamba/srs:/opt/conda/srs"
docker run --rm $V t-test-pooled data build run sign
```

Any setting can be given with `-e VAR=value`.

## Reproduce the paper results

Data: Palmer Penguins (`examples/raw/penguins.xlsx`, sheet `penguins`, CC0), dataset
`penguins@v1`: `flipper_length_mm`, A = `sex`, female (165) vs male (168), 11 rows with an
empty field dropped, data sha256 `1f447756e709...`. H0: mu1 = mu2, two-sided. Pairs
10,10 20,20 ... 100,100, both groups drawn from one RandomState(110) stream
(SAMPLE_SEED 110, female first).

Lookup table (shipped, reused): df 1 to 2048, TABLE_METHOD=lab, 100,000 Monte Carlo draws
per df, exact tail refit at all tail points, TABLE_SEED 0. File:
`lookup_tables/tabslab_n2048_mc100000_seed0_all.csv`.

Settings (defaults in `t_test_pooled.sh`): LOGROWS C0/C1/C2 = 17/17/18, DECOMP "16 5" /
"14 2" / "16 5", X_MAX auto (= 100), ezkl 23.0.5, no calibration. Only the two-sided C2
is proved. results.csv also has upper and lower rows, worked out in plain Python from the
verified two-sided p and C0's verified sign of t (no extra proof). Scale configs
<C0, C1, C2>: <10,10,10>, <12,12,10>, <14,14,10>, <12,12,12>, <14,14,12>.

Run `bash ../../create_zkpenv.sh` once. Then run the configs one after the other, inside
tmux. This is the exact command used for the paper runs:

```bash
cd two_sample_t/Pooled
export ZK_HOME=/path/to/micromamba USE_TMUX=no
STEPS=data bash t_test_pooled.sh          # registers / checks the data (sha256 1f447756e709...)
for cfg in "10 10 10" "12 12 10" "14 14 10" "12 12 12" "14 14 12"; do
  set -- $cfg
  export SCALE_C0=$1 SCALE_C1=$2 SCALE_C2=$3 RUN_LABEL=pg_s$1_c2s$3
  STEPS="build run" bash t_test_pooled.sh && STEPS=sign bash t_test_pooled.sh
done
```

`build run` compiles the circuits, makes the keys, and makes the witness and mock check
for every pair. `sign` runs in its own process: it proves C0, C1, C2, verifies, checks
the hashes, and runs 5 negative controls (altered p, a C2 proof from another pair,
unsalted data hashes for both groups, wrong sign of t). All must be rejected.

Run time and memory (16 cores, 95 GB RAM): the five configs took 1 h 34 min in total
(about 17 min each with C2 scale 10, about 21 min each with C2 scale 12). Proving peaks
at about 3.4 GB. Mean prove time per proof: C0 about 32 s, C1 about 15 s, C2 about 26 s
at C2 scale 10 and about 51 s at C2 scale 12.

Outputs: each run writes `runs/<run id>/results.csv` (scipy exact p, ZKP p, errors,
verified, hashes_consistent, dataset name, version and sha256) and `timings.csv` (prove
time, peak and mean RSS, CPU % per circuit). To make the tables and the figure, copy the
`runs/` folders into `Plot_results/Pooled/runs/` and run, from the repository root:

```bash
python Plot_results/aggregate_results.py --name pooled --folder Plot_results/Pooled
```

This writes `pooled_results.xlsx`, `pooled_timings.xlsx` and `zkp_pooled_results.pdf` to
`Plot_results/`.
