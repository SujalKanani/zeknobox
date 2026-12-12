# Zero-knowledge proofs of statistical tests with lookup-table p-values

This repository has the code and data for the paper. Each test proves its statistic and
its p-value with EZKL 23.0.5 in three circuits:

- C0 computes the statistic from the hashed data.
- C1 picks the lookup-table row (Box-Cox lambda, mu, sigma) for the degrees of freedom.
- C2 computes the p-value.

The circuits are linked by hashes with a secret nonce. After verification, a script checks
that the hashes match.

## Folders

| Folder | Test | Bash file | In the paper |
|---|---|---|---|
| `Chi2/` | one-sample chi-square variance test | `chi2_variance.sh` | yes |
| `F/` | two-sample F test of variances | `f_test.sh` | yes |
| `two_sample_t/Pooled/` | pooled two-sample t test | `t_test_pooled.sh` | yes |
| `one_sample_t/` | one-sample t test | `t_test_one_sample.sh` | no |
| `two_sample_t/Welch/` | Welch two-sample t test | `t_test_welch.sh` | no |
| `Plot_results/` | stacks the runs into Excel files and draws the paper figures | `aggregate_results.py`, `plot_iot.py` | |

Each test folder has its own `README.md`, the circuits (`circuit_c0*.py`, `circuit_c1.py`,
`circuit_c2.py`), the pipeline (`run_setup_pro.py`), the dataset store (`datasets/`),
the lookup table (`lookup_tables/`), tests (`tests/`), a `Dockerfile` and a
`requirements.txt`. The last section of each test README says how to reproduce its
results.

## Setup

Run this once per machine:

```bash
bash create_zkpenv.sh
```

It creates the folder `micromamba/` next to this repository, with three things in it:

- micromamba itself (downloaded if it is not on PATH)
- the env `envs/zkpenv`: Python 3.10 with ezkl 23.0.5, torch 2.9.0 (CPU), numpy 2.1.2,
  scipy 1.15.3, onnx 1.19.1, onnxruntime 1.23.2, protobuf 7.36.2, psutil 7.2.2,
  openpyxl 3.1.5, pandas 2.3.3, pytest 9.2.0 and matplotlib 3.10.9
- the public KZG SRS files `srs/kzg17.srs` to `kzg22.srs`, checked by sha256

You need bash, curl and tar with bzip2. The env takes about 3 GB of disk and the SRS
files about 1 GB. Every test bash file runs `create_zkpenv.sh` by itself if the env or
the SRS folder is missing. To use the env from another place, set
`ZK_HOME=/path/to/micromamba`.

ezkl is pinned on purpose. Another ezkl version can give different proofs, because the
proof format, instance layout and fixed-point rounding change between versions.

## Data

Palmer Penguins (`penguins.xlsx`, sheet `penguins`, CC0 1.0) is the default dataset of
every test. A copy is in each test folder under `examples/raw/` and is registered in
`datasets/` as `penguins@v1`. Please cite:

- Horst, Hill and Gorman (2020), palmerpenguins R package 0.1.0, doi:10.5281/zenodo.3960218
- Gorman, Williams and Fraser (2014), PLoS ONE 9(3): e90081

| Test | Data used | Rows | Data sha256 | H0 |
|---|---|---|---|---|
| chi2 variance | `body_mass_g` x 0.001 (kg), all species, `penguins@v1_r2` | 342 (2 dropped) | `9831cb6b5ec2...` | sigma0^2 = 0.5 kg^2 |
| F | `flipper_length_mm`, female vs male, `penguins@v1` | 165 + 168 (11 dropped) | `1f447756e709...` | sigma1^2 = sigma2^2 |
| pooled t | same as F | 165 + 168 | `1f447756e709...` | mu1 = mu2 |
| one-sample t | same as F; female values, mu0 = mean of the male draw | 165 + 168 | `1f447756e709...` | mu = mu0 |
| Welch t | same as F | 165 + 168 | `1f447756e709...` | mu1 = mu2 |

The data step drops rows with an empty field.

The Chi2 folder also has two IoT datasets, HAI and ORNL (`Chi2/examples/raw/IOT_HAI_data.csv`,
`IOT_ORNL_data.csv` and the Excel files made from them), registered as `iot_hai_sumsq` and
`iot_ornl_sumsq`. `Plot_results/plot_iot.py` draws the IoT figure from the Chi2 runs on
these datasets.

To check that the shipped data matches its recorded sha256, run the check in a test
folder:

```bash
cd Chi2 && bash chi2_variance.sh check
```

## Reproduce the paper results

The paper uses three tests, each with five scale configurations <C0, C1, C2>:
<10,10,10>, <12,12,10>, <14,14,10>, <12,12,12> and <14,14,12>.

| Test | Sizes | Where the command is |
|---|---|---|
| chi2 variance | n = 10 30 50 100 150 200 250 300 | `Chi2/README.md`, last section |
| F | pairs 10,10 15,15 ... 50,50 | `F/README.md`, last section |
| pooled t | pairs 10,10 20,20 ... 100,100 | `two_sample_t/Pooled/README.md`, last section |

All settings are defaults in the bash files, so you only need to set the scales and a
run label. Each config runs in two steps:

1. `STEPS="build run"` compiles the circuits, makes the keys, and makes and mock-checks
   the witness for every size.
2. `STEPS=sign` runs in its own process. It proves C0, C1 and C2, verifies the proofs,
   checks the hashes and runs the negative controls. Every negative control must be
   rejected.

The lookup tables are already built and shipped in `<test>/lookup_tables/`, so the runs
reuse them. Run each command inside tmux, because a sweep takes hours. The pooled t sweep took
1 h 34 min on the machine below.

Hardware: 16 cores and 95 GB RAM, one job per machine. The chi2 C2 proof at C2 scale 12
needs about 47 GB. The other circuits stay below 15 GB.

Each run writes `runs/<run id>/results.csv` and `timings.csv`. To build the paper tables and
figures, run (for example, for chi2):

```bash
PY=/path/to/micromamba/envs/zkpenv/bin/python
$PY Plot_results/aggregate_results.py --name chi2 --folder Chi2 --tail two
```

`--folder` is the folder that holds `runs/`. If the runs come from several machines, copy
all the `runs/` folders into one place, such as `Plot_results/Chi2/runs/`, and pass
`--folder Plot_results/Chi2`. The script writes `<name>_results.xlsx`,
`<name>_timings.xlsx` and `zkp_<name>_results.pdf` into `Plot_results/`.

## Not in the repository

The runs create these folders, and `.gitignore` keeps them out of git:

| Folder | What it holds |
|---|---|
| `runs/` | results and proofs |
| `artifacts/` | compiled circuits and proving keys (up to about 30 GB per test) |
| `logs/`, `jobs/` | logs and background job records |
| `private/salt.key` | the secret salt for the data hashes |

Never share `private/salt.key`.
