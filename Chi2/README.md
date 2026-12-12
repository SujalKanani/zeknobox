# Zero-knowledge chi-square variance test

This package proves the one-sample chi-square variance test with EZKL zero-knowledge
proofs, without revealing the data. C0 computes the statistic and df from hashed data. C1
selects the row of a lookup table for that df. C2 computes the p-value from the statistic
and the table row. The three proofs are linked by Poseidon hashes, which are checked after
verification.

```
chi2 = Σ (x_i - x̄)² / σ0²        df = n - 1        H0: σ² = σ0²
p per tail:  upper P(X ≥ chi2)   lower P(X ≤ chi2)   two 2·min(lower, upper)
```

## Files

| File | Role |
|---|---|
| `chi2_variance.sh` | the only file to run: settings, steps, environment |
| `run_setup_pro.py` | runner: datasets, reference, data / build / run / sign, hash checks, result files |
| `circuit_c0.py` | C0: chi2 and df |
| `circuit_c1.py` | C1: the lookup table (one row per df) and the one-hot lookup circuit |
| `circuit_c2.py` | C2: p of one tail (upper, lower or two) from chi2 and λ, μ, σ |
| `make_datasets_chi2.py` | dataset store and the `data` step |
| `datasets/` | the store: `registry.json`, `registry.xlsx`, `raw/`, `standard/` |
| `examples/raw/` | `penguins.xlsx`, `IOT_HAI_data.csv`, `IOT_ORNL_data.csv` and the IoT Excel files |
| `lookup_tables/` | `chi2mc_n1024_mc100000_seed0_all.csv` and `.json`, reused by build |
| `tests/` | pytest tests |
| `requirements.txt`, `Dockerfile` | Python packages (ezkl 23.0.5) and the container image |

A run makes `runs/`, `artifacts/`, `logs/`, `jobs/`, `published/` and `private/`.
`private/` holds the secret salt key. Never publish or zip it.

## Setup

Run this once from the repository root:

```bash
bash create_zkpenv.sh
```

It makes the micromamba env `zkpenv` with the pinned packages (Python 3.10, ezkl 23.0.5,
torch 2.9.0 CPU, the same pins as `requirements.txt`) and downloads the public SRS files
(sha256 checked). `chi2_variance.sh` also calls it when the env or the SRS is missing.
The env is found in `<folder holding the repository>/micromamba`. To use another place,
set `ZK_HOME=/path/to/micromamba`. The first log lines show the env, SRS and python in use.

## Run

Steps, run in this order (default `STEPS`: data build run sign):

- `data` registers `RAW_FILE` as `DATASET_NAME` in the store and checks every version.
- `build` makes or reuses the lookup table, compiles C0, C1 and one C2 per tail in `TAILS`, and makes the keys.
- `run` makes the input, witnesses and mock checks for every test, and the scipy reference.
- `sign` proves and verifies every circuit, checks the hash links and runs the negative controls.

```bash
cd Chi2
bash chi2_variance.sh                  # all STEPS
bash chi2_variance.sh build run sign   # only the given steps
bash chi2_variance.sh check            # validate the datasets only
bash chi2_variance.sh list             # print the dataset registry
bash chi2_variance.sh srs              # download the SRS files SRS_MIN to SRS_MAX
bash chi2_variance.sh verify --run ID  # verify the proofs and hashes of a run again
bash chi2_variance.sh commit           # salted data hashes -> published/commitment_<date>.json
bash chi2_variance.sh pin              # vk sha256 of the circuits -> published/pinned_vk.json
bash chi2_variance.sh build --force    # rebuild everything
bash chi2_variance.sh clean [--yes]    # list (or delete) the proving keys; vk and settings stay
bash chi2_variance.sh --help           # help text
```

Settings are environment variables, given for one call, for example
`SCALE_C0=12 SCALE_C1=12 bash chi2_variance.sh`.
The defaults are in the settings block of `chi2_variance.sh`.

On a terminal the bash file restarts itself in tmux, with the log in
`logs/chi2_variance_<date>.log`. Detach with Ctrl+B then D, and reattach with
`tmux attach -t chi2_variance`. `USE_TMUX=no` turns this off. For long jobs there is a
background mode: `start`, `status`, `logs`, `stop`, `resume` and `autostart on|off|status`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| DATASET_NAME, DATASET_VERSION | penguins, latest | dataset to run |
| DATASETS | "" | several datasets at once ("" = DATASET_NAME@DATASET_VERSION) |
| SIZES | 10 30 50 100 150 200 250 300 | one-sample data: n per test |
| SAMPLE_SEED | 110 | seed of the draw |
| A_LEVELS | all | multi-sample data: levels of A to run |
| SIGMA0_SQ | 0.5, plus `name=value` per dataset | σ0² of H0 |
| N_MAX | 1024 | C0 capacity and rows of the table |
| N_MC | 100000 | Monte Carlo draws per table row |
| TABLE_SEED | 0 | seed of the table streams |
| TAIL_POINTS | all | tail refit points: `all` (80) or `extreme` (10) |
| TABLE_WORKERS | auto | processes for the table (auto = all cores) |
| SCALE_C0 / C1 / C2 | 10 / 10 / 10 | input scales of the circuits |
| LOGROWS_C0 / C1 / C2 | 17 / 17 / 19 | circuit size, 2^LOGROWS rows |
| DECOMP_C0 / C1 / C2 | "16 5" / "14 2" / "16 5" | "<log2 base> <legs>" |
| X_MAX | 600 | top of C2's chi2 range |
| TAILS | upper lower two | one C2 per tail is built |
| RUN_TAILS | two | tails that run and sign use |
| RUN_LABEL | "" | tag in the run id |
| NONCE, SALT_KEY | secret, private/salt.key | secret nonce and salt key |
| PINNED_VK, DATA_COMMITMENT | "" | verify only: the files from `pin` and `commit` |

There is no ezkl calibrate. Scale, logrows and decomp go straight into the settings, and
the build prints the rows each circuit needs. A chi2 above X_MAX gives p(X_MAX) and is
flagged in results.csv. C0 reads σ0² at SCALE_C0, so σ0² is held on a 2^-SCALE_C0 grid
(0.5 and 1 are exact).

## Data

| Dataset | Version | Rows | Data sha256 | Column used |
|---|---|---|---|---|
| penguins | v1 | 342 | `7e8529b29035...` | `flipper_length_mm` |
| penguins | v1_r2 | 342 | `9831cb6b5ec2...` | `body_mass_g` x 0.001 (kg) |
| iot_hai_sumsq | v1 | 108 | `108223a21ce7...` | `value`, one test per level of A |
| iot_ornl_sumsq | v1 | 75 | `00f3682df50b...` | `value`, one test per level of A |

The paper uses `penguins@v1_r2`. The penguins rows drop 2 rows with an empty field. The
raw IoT files are `examples/raw/IOT_HAI_data.csv` and `examples/raw/IOT_ORNL_data.csv`.

Palmer Penguins (`examples/raw/penguins.xlsx`, CC0): Horst, Hill and Gorman 2020,
palmerpenguins 0.1.0, doi:10.5281/zenodo.3960218, and Gorman, Williams and Fraser 2014,
PLoS ONE 9(3): e90081.

The store keeps each raw file unchanged with its sha256 and writes a standard file with the
columns `A, value`, where `A` says which test a row belongs to:

```
datasets/registry.json / registry.xlsx     every version: raw + data sha256, rows, status
datasets/raw/<name>/vN/<file> + raw.json   the file as received
datasets/standard/<name>/vN/data.xlsx      sheet data: A, value; sheet log
```

To add your own file, give it with `RAW_FILE`, `RAW_SHEET`, `COLUMN_MAP` (standard column =
raw column), `ROW_FILTER` (`raw_column=value`, `;` = and) and `VALUE_MULT`:

```bash
DATASET_NAME=my_data RAW_FILE=/path/to/my_data.xlsx RAW_SHEET=data \
  COLUMN_MAP="A=group,value=x" VALUE_MULT= STEPS=data bash chi2_variance.sh
```

The same file again is recognised and reused. Another mapping of the same raw file gives a
new revision `vN_r2`.

## Method

C0 takes the data padded to N_MAX, σ0² and n as hashed inputs, plus a secret nonce. It
publishes Poseidon hashes of `f_ref` = (chi2 capped at X_MAX, nonce), `k_ref` = (df, nonce)
and a `gate`, which is 0 only if the padding is 0 and n is a whole number in [2, N_MAX].
The data hash is salted with secret elements derived from `SALT_KEY`.

C1 holds the lookup table as constants of the circuit, so the table is part of the verifying key.
Each row (df 1 to N_MAX) is made in two stages:

1. Monte Carlo start. Draw N_MC values of chi2(df) from `np.random.default_rng([TABLE_SEED, df])`,
   fit Box-Cox λ0 by maximum likelihood (`boxcox_normmax`), and take μ0 and σ0 as the mean
   and SD of the transformed draws.
2. Tail refit. Nelder-Mead refits λ, μ, σ to the exact upper-tail p at the tail points
   (`all`: 80 points, p 0.499 to 0.0001; `extreme`: 10 points, p 0.001 to 0.0001).

C1 uses a one-hot mask with `viol` = Σ|o(1-o)| + |Σo - 1| + |o·K - df|, which must be 0.
So the row is the row of C0's df, and the prover cannot choose λ, μ, σ.

C2 computes the Box-Cox value y of chi2, z = (y - μ)/σ and e = erf(z/√2). Then
upper p = (1 - e)/2, lower p = (1 + e)/2 and two-sided p = 1 - |e|. There is one compiled
C2 per tail.

`sign` checks these links from the verified proofs:

```
C0.gate == hash(0)        C1.viol == hash(0)
C0.k_ref == C1.k_in       C1.a_ref == C2.lms_claim        C0.f_ref == C2.x_in
C0.variance_in == hash(SIGMA0_SQ)
```

Negative controls must be rejected: an altered p, a C2 proof checked with another tail's
key, another test's C2 proof, a wrong σ0², and the data hash without its salt.
`sign` and `verify` take the circuits from the verifier's own `artifacts/`, check each vk
against its manifest (and `PINNED_VK` when given) and require the public SRS.

## Outputs

```
lookup_tables/       chi2mc_n<N_MAX>_mc<N_MC>_seed<TABLE_SEED>_<TAIL_POINTS>.csv + .json
artifacts/table/     <table>/table_accuracy.csv
artifacts/c0|c1|c2/  model.onnx settings.json network.compiled pk.key vk.key manifest.json
runs/<run_id>/       input/ witness/ proofs/ results.csv/.xlsx timings.csv/.xlsx
                     run_config.json sign_summary.json
```

`results.csv` has one row per test and tail: dataset name, version and sha256, n, df,
`chi2_scipy`, `p_scipy` (exact p), `p_table_float` (C2 formula in float64), `p_zkp`, the
errors, `verified` and `hashes_consistent`. `timings.csv` has the scales, and per circuit
the prove time, peak and mean RSS and CPU %.

## Tests

```bash
cd Chi2
/path/to/micromamba/envs/zkpenv/bin/python -m pytest -q tests
```

- `test_reference.py`: the scipy reference, the draw, C0 in float and the dataset store.
- `test_table.py`: the lookup table, the C1 one-hot circuit and C2 in float.
- `test_tails.py`: settings, reference and C2 per tail, and one C2 artifact per tail.
- `test_security.py`: secret nonce, salted data hashes, data commitment, pinned vk and SRS.
- `test_lab_c0_fingerprint.py`: C0 and the first table rows against stored fingerprints.
- `test_commit_float32.py`: `commit` hashes the data as float32, as ezkl reads it.
- `test_letter_columns.py`: the letter columns and the `v1_r2` revision.
- `test_timing_columns.py`: the scale and time columns in timings.csv.

## Docker

```bash
docker build -t chi2-variance .
V="-v $PWD/datasets:/app/datasets -v $PWD/artifacts:/app/artifacts -v $PWD/runs:/app/runs \
   -v $PWD/lookup_tables:/app/lookup_tables -v $PWD/private:/app/private \
   -v /path/to/micromamba/srs:/opt/conda/srs"
docker run --rm $V -e DATASET_NAME=penguins chi2-variance build run sign
```

Every setting can be given with `-e VAR=value`.

## Reproduce the paper results

Data: Palmer Penguins (`examples/raw/penguins.xlsx`, sheet `penguins`, CC0). Dataset
`penguins@v1_r2`: `body_mass_g` x 0.001 (kg), all species, 342 rows (2 rows with an empty
field dropped), data sha256 `9831cb6b5ec2...`. H0: σ0² = 0.5 kg², two-sided. Sizes
n = 10 30 50 100 150 200 250 300, drawn with `RandomState(110).choice(342, n, replace=False)`.

Lookup table (included and reused): per df 1 to 1024, a Box-Cox start from 100,000 Monte
Carlo draws (`boxcox_normmax` MLE, mean and sd of the transformed draws), then a
Nelder-Mead refit of λ, μ, σ to the exact p at 80 tail points (p 0.499 to 0.0001),
TABLE_SEED 0. File: `lookup_tables/chi2mc_n1024_mc100000_seed0_all.csv`.

Settings (defaults in `chi2_variance.sh`): LOGROWS C0/C1/C2 = 17/17/19, DECOMP "16 5" /
"14 2" / "16 5", X_MAX 600, ezkl 23.0.5, no calibration. Scale configs <C0, C1, C2>:
<10,10,10>, <12,12,10>, <14,14,10>, <12,12,12>, <14,14,12>.

Run one config after the other, inside tmux. First run `bash ../create_zkpenv.sh` once.

```bash
cd Chi2
export ZK_HOME=/path/to/micromamba USE_TMUX=no TAILS=two RUN_TAILS=two
STEPS=data bash chi2_variance.sh          # registers or checks the data (sha256 9831cb6b5ec2...)
for cfg in "10 10 10" "12 12 10" "14 14 10" "12 12 12" "14 14 12"; do
  set -- $cfg
  export SCALE_C0=$1 SCALE_C1=$2 SCALE_C2=$3 RUN_LABEL=pg_s$1_c2s$3
  STEPS="build run" bash chi2_variance.sh && STEPS=sign bash chi2_variance.sh
done
```

`build run` compiles the circuits, makes the keys, and makes the witness and mock check for
every size. `sign` runs in its own process: it proves C0, C1 and C2, verifies, checks the
hashes, and runs the negative controls (altered p, swapped C2, wrong tail key and wrong H0
must all be rejected).

Hardware: 16 cores, 95 GB RAM, one job per machine. The C2 proof at C2 scale 12 peaks at
about 47 GB; the other circuits stay below 15 GB.

Outputs: each run writes `runs/<run id>/results.csv` (scipy exact p, ZKP p, errors,
verified, hashes_consistent, dataset name, version and sha256) and `timings.csv` (prove
time, peak and mean RSS, CPU % per circuit). To make the tables and figure, copy the
`runs/` folders into `Plot_results/Chi2/runs/` and run, from the repository root:

```bash
python Plot_results/aggregate_results.py --folder Plot_results/Chi2 --name chi2 --out Plot_results
```

`--folder` is the test folder that holds `runs/`. The script writes `chi2_results.xlsx`,
`chi2_timings.xlsx` and `zkp_chi2_results.pdf`.

IoT figure: `Plot_results/plot_iot.py` makes the IoT figure from Chi2 runs labelled
`iot_s<C0>_c2s<C2>_upper` on `iot_hai_sumsq` and `iot_ornl_sumsq` (upper tail).
