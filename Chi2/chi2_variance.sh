#!/usr/bin/env bash
# ============================================================================
#  ZKP one-sample chi-square variance test
#  p-value method: Lookup table (optimised Box-Cox table, one row per df)
#  Usage: bash chi2_variance.sh [data] [build] [run] [sign]
#  Set everything in the settings block below; then just: bash chi2_variance.sh
#
#  Test:   chi2 = sum (x_i - xbar)^2 / SIGMA0_SQ,   df = n - 1,
#          p per tail in TAILS: upper P(X >= chi2), lower P(X <= chi2), two-sided
#          2 min(lower, upper) (the original implementation's p)
#  Chain per test:
#    C0  circuit_c0.py      data, sigma0^2, n -> chi2, df, gate
#    C1  circuit_c1.py      df -> lambda, mu, sigma: one-hot row of the lookup table
#                           (df 1..N_MAX, part of the verifying key)
#    C2  circuit_c2.py      chi2, lambda, mu, sigma -> p, one circuit per tail (TAILS);
#                           C0 and C1 are proved once per test, shared by the tails
#  C0 -> C1 -> C2 are linked by Poseidon hashes checked from the verified proofs;
#  sign also checks that the sigma0^2 C0 used is SIGMA0_SQ.
#
#  STEPS (any combination, run in this order):
#    data    register RAW_FILE as DATASET_NAME in the dataset store: copy the raw
#            file (never edited) to datasets/raw/<name>/vN, convert it with
#            COLUMN_MAP, ROW_FILTER, VALUE_MULT to datasets/standard/<name>/vN/
#            data.xlsx (+ dataset.json), check every version, rewrite
#            datasets/registry.xlsx. The same file again is recognised and reused.
#    build   lookup table df 1..N_MAX (the optimised method, on all cores; shared
#            in TABLE_DIR, reused when present) + accuracy; compile C0, C1 and one
#            C2 per tail in TAILS (tails built earlier are reused) with
#            the set scale, logrows and decomp (no ezkl calibrate): settings, compile,
#            keys (pk, vk). With CIRCUIT_TEST=yes also dummy-data checks and a
#            self-test proof. Skips what is up to date.
#    run     one test per sample (IoT: one per CSV row) or per SIZES entry (ADNI:
#            n values drawn as the original create_cohort); input.json, witnesses,
#            mock (C2 per tail in RUN_TAILS), gates, scipy reference
#            -> runs/<run_id>/results.csv (one row per test and tail)
#    sign    prove and verify every circuit, hash consistency C0 -> C1 -> C2 per tail,
#            p from the verified C2 proof, negative controls
#            -> results.csv (verified columns), timings.csv (the original artifact_timings
#               columns first)
#
#  USAGE
#    bash chi2_variance.sh                    runs STEPS below
#    bash chi2_variance.sh build run sign     the given steps
#    bash chi2_variance.sh check              validate the datasets only (no circuits)
#    bash chi2_variance.sh list               list the dataset registry
#    bash chi2_variance.sh srs                download KZG SRS files SRS_MIN..SRS_MAX
#    bash chi2_variance.sh verify [--run ID]  re-verify the proofs + hashes of a run
#    bash chi2_variance.sh commit             salted hashes of the data of every test that run would
#                                             make -> published/commitment_<date>.json (publish it
#                                             BEFORE the analysis; verifiers give it as DATA_COMMITMENT)
#    bash chi2_variance.sh pin                vk sha256 of the circuits these settings build ->
#                                             published/pinned_vk.json (verifiers give it as PINNED_VK)
#    bash chi2_variance.sh build --force      rebuild everything
#    bash chi2_variance.sh clean              list the proving keys (pk.key), with size
#    bash chi2_variance.sh clean --yes        delete them only (vk, settings, onnx kept);
#                                             sign makes a missing pk.key again
#    VAR=value bash chi2_variance.sh ...      override a setting for one call
#    bash chi2_variance.sh --help             this text
#
#  DATASETS (Excel data, JSON records; nothing is overwritten or deleted)
#    datasets/registry.json + registry.xlsx    every version, raw + data sha256, status
#    datasets/raw/<name>/vN/<file> + raw.json   the file as received
#    datasets/standard/<name>/vN/data.xlsx      sheet data: sample, value; sheet log
#    datasets/standard/<name>/vN/dataset.json   from_raw sha256, mapping, rows, checksum
#    Another COLUMN_MAP / ROW_FILTER / VALUE_MULT / RAW_SHEET for the same raw file
#    -> revision vN_r2.
#
#  OUTPUTS
#    lookup_tables/chi2mc_n<N_MAX>_mc<N_MC>_seed<TABLE_SEED>_<TAIL_POINTS>.csv (+ .json)
#                                                  the table, shared and reused
#    artifacts/table/<table>/table_accuracy.csv       table p vs scipy per df
#    artifacts/c2/pvalue_<upper|lower|two_sided>_...__<fp8>/   one C2 per tail
#    artifacts/c0|c1|c2/<label>__<fp8>/   model.onnx settings.json network.compiled
#                                         pk.key vk.key manifest.json
#    runs/<run_id>/   input/ witness/ proofs/ results.csv/.xlsx timings.csv/.xlsx
#                     run_config.json sign_summary.json
#                     (results carry dataset name, version, data and raw sha256)
#
#  SECURITY (what a proof can and cannot hide or fake)
#    - NONCE=secret: a random nonce per test is hashed with the statistic and df, and the
#      data hash C0 publishes is salted with SALT_KEY, so neither the statistic, df nor the
#      data can be found by hashing guessed values.
#    - verify and sign take every circuit from your own artifacts/ (planned from your settings
#      and code), never from the paths in the run's state.json; the vk must match its
#      manifest and PINNED_VK (if given); the SRS must be the public one (sha256), unless
#      DEV_SRS=yes. Settings and H0 values come from your settings, not from the run.
#    - commit + DATA_COMMITMENT: every proof must hash exactly the committed data. The
#      circuit does not prove that a sample drawn with SIZES / SAMPLE_SEED is random.
#    - runs/ and private/ are private (data, nonces, salt key); publish proofs + published/.
#
#  EXIT CODES
#    0 ok   2 option   10 setting   11 dataset/design   12 not built
#    13 witness/gate   14 prove   15 verify/hash check
#
#  TMUX: on a terminal the script re-launches itself inside tmux, so it keeps
#  running after an SSH disconnect. Log: logs/chi2_variance_<date>.log
#  (in this folder, next to the job logs).
#  Detach Ctrl+B then D; reattach: tmux attach -t chi2_variance.
#  USE_TMUX=no turns this off (it is off anyway for --help and non-terminals).
#
#  CONTAINER: every path below is a setting (one volume each); the code folder is
#  never written to. See Dockerfile and README ("Docker").
#
#  BACKGROUND JOB (keeps running until YOU stop it; survives SSH disconnects)
#    bash chi2_variance.sh start [steps]  start detached (default: STEPS);
#                                                     settings are frozen for resume
#    bash chi2_variance.sh status         state, PID, elapsed time, last log lines
#    bash chi2_variance.sh logs           follow the log (Ctrl+C stops watching only)
#    bash chi2_variance.sh stop           stop the job (the only way it ends early)
#    bash chi2_variance.sh resume         continue a job interrupted by a crash or
#                                                     reboot: build skips finished circuits,
#                                                     sign reuses finished, verified proofs
#    bash chi2_variance.sh autostart on|off|status
#                                                     @reboot crontab entry that runs resume
#                                                     (acts only on an interrupted job)
#    Files: jobs/ (pid, state, frozen settings), logs/job_<date>.log
# ============================================================================

JOB_CMDS=" start status stop logs resume autostart clean __job "

# ── auto-attach to tmux if not already inside one ────────
SESSION_NAME="chi2_variance"
if [ -z "${TMUX:-}" ] && [ "${USE_TMUX:-yes}" != "no" ] && [ -t 1 ] \
   && [[ "${1:-}" != "--help" && "${1:-}" != "-h" ]] && [[ "$JOB_CMDS" != *" ${1:-none} "* ]] \
   && command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        SESSION_NAME="${SESSION_NAME}_$(date +%H%M%S)"
    fi
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this analysis' folder
    mkdir -p "$SCRIPT_DIR/logs"
    LOGFILE="$SCRIPT_DIR/logs/chi2_variance_$(date +%Y%m%d_%H%M%S).log"
    # tmux does not pass one-off VAR=value settings to the new session: forward them
    FWD=""
    for v in PYTHON CONDA_ENV MICROMAMBA MAMBA_ROOT_PREFIX ZK_HOME STEPS DATASETS_DIR ARTIFACTS_DIR RUNS_DIR TABLE_DIR SRS_DIR \
             DATASET_NAME RAW_FILE RAW_SHEET COLUMN_MAP ROW_FILTER VALUE_MULT SOURCE RECEIVED_BY LICENCE \
             DATASET_VERSION N_MAX REUSE_TABLE N_MC TABLE_SEED TAIL_POINTS TABLE_WORKERS TAILS HEARTBEAT SCALE_C0 SCALE_C1 SCALE_C2 \
             X_MAX X_MIN DECOMP_C0 DECOMP_C1 DECOMP_C2 LOGROWS_C0 LOGROWS_C1 LOGROWS_C2 CIRCUIT_TEST \
             DEV_SRS SRS_MIN SRS_MAX DATASETS SIGMA0_SQ SIZES SAMPLE_SEED A_LEVELS SAMPLES SEED MOCK RUN_LABEL RUN_TAILS \
             NEGATIVE_CONTROL ISOLATE_PROOFS RUN_ID \
             NONCE SALT_KEY PINNED_VK DATA_COMMITMENT; do
        if [ -n "${!v+x}" ]; then FWD+="$v=$(printf %q "${!v}") "; fi
    done
    ARGS_Q=""
    for a in "$@"; do ARGS_Q+="$(printf %q "$a") "; done
    echo "Starting inside tmux session: $SESSION_NAME"
    echo "Full log: $LOGFILE"
    echo "Detach: Ctrl+B then D  |  Reattach: tmux attach -t $SESSION_NAME"
    exec tmux new-session -d -s "$SESSION_NAME" \
        "env ${FWD}TMUX_WRAPPED=1 bash $(printf %q "$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")") ${ARGS_Q}2>&1 | tee $(printf %q "$LOGFILE")" \; \
        attach-session -t "$SESSION_NAME"
fi

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  awk 'NR>1 && /^# ====/ {n++; if (n==2) exit} NR>1 {sub(/^# ?/, ""); print}' "$0"
  exit 0
fi

# ----------------------------- settings ------------------------------------
# Paths (relative to this folder; override for Docker volumes)
: "${DATASETS_DIR:=datasets}"        # dataset store (registry, raw/, standard/)
: "${ARTIFACTS_DIR:=artifacts}"      # compiled circuits, keys, surface fits
: "${RUNS_DIR:=runs}"                # one folder per run
: "${TABLE_DIR:=lookup_tables}"      # shared lookup tables (may be outside this folder)
: "${SRS_DIR=}"                     # KZG SRS files. "" = <micromamba root>/srs, next to
                                     #   envs/zkpenv (one place for env + SRS; shared by
                                     #   all projects); without micromamba: artifacts/srs.
                                     #   Only downloaded SRS there (DEV_SRS=no).

# Steps when none are given on the command line
: "${STEPS:=data build run sign}"   # build is skipped when the circuits are up to date

# ---- DATA (the data step) ----
# Put your file in datasets/raw/ named after the dataset, e.g. datasets/raw/my_data.xlsx
# (or .csv), and set DATASET_NAME=my_data. Columns: value (and optionally sample:
# one test per sample). Registered already: processed_data (ADNI), iot_ornl, iot_hai.
# (these use ${VAR=...}: an empty value given for one call stays empty, e.g. RAW_FILE="")
: "${DATASET_NAME=penguins}"         # name in the store; empty = only check the store
: "${RAW_FILE=examples/raw/penguins.xlsx}"  # "" = the file dropped in datasets/raw/ (or the newest
                                    #   registered); or a path / a file name in datasets/raw/
: "${RAW_SHEET=penguins}"           # sheet of the Excel file ("" = first; IoT files: data)
: "${COLUMN_MAP=value=body_mass_g}" # Palmer Penguins body mass, all species; standard column = raw column (A=..., value=...); old key sample= still read as A
: "${ROW_FILTER=}"                  # (ADNI was DIAGNOSIS=MCI) keep rows with raw_column=value (';' = and); "" = all
: "${VALUE_MULT=0.001}"             # value = raw value x VALUE_MULT ("" = 1); g -> kg; ADNI: x 100
: "${SOURCE=Palmer Penguins, palmerpenguins 0.1.0 (Horst, Hill and Gorman 2020, doi:10.5281/zenodo.3960218; Gorman, Williams and Fraser 2014)}"
: "${RECEIVED_BY=}"
: "${LICENCE=CC0 1.0}"
: "${DATASET_VERSION:=latest}"       # version of DATASET_NAME to run: latest | v1 | v1_r2 ...

# ---- BUILD ----
: "${N_MAX:=1024}"              # C0 capacity (values per test) = rows of the lookup table
                                 #   (df 1..N_MAX). 1024 = the setting for all tests;
                                 #   original bash: N_MAX_VALUES=(16384)
: "${REUSE_TABLE:=yes}"          # yes = reuse the table made with the same N_MC, TABLE_SEED
                                 #   and TAIL_POINTS (or the first rows of a larger one)
: "${N_MC:=100000}"              # Monte Carlo draws of chi2(df) per table row (start values)
: "${TABLE_SEED:=0}"             # seed of the table's random streams (row df: [TABLE_SEED, df])
: "${TAIL_POINTS:=all}"          # exact-quantile points of the tail refit: all (80, p 0.499 ..
                                 #   0.0001) | extreme (10, p 0.001 .. 0.0001)
: "${TABLE_WORKERS:=auto}"       # processes for the table (auto = all cores)
: "${TAILS:=upper lower two}"    # C2 circuits to build, one per tail: upper = P(X >= chi2),
                                 #   lower = P(X <= chi2), two = 2 min(lower, upper) (the
                                 #   original p). Tails built earlier are reused (build --force
                                 #   rebuilds). The table is fitted to the upper tail only.
: "${SCALE_C0:=10}"              # input scale of C0 (original value). Chi2 keeps 10 / 10 / 10
: "${SCALE_C1:=10}"              #   (the other tests: 14 / 14 / 10).
: "${SCALE_C2:=10}"              #   Next round: 12 / 12 / 10. At 10, sigma0^2 5e-3 is held as
                                 #   5/2^10 = 0.0048828 (-2.3 %, logged); p_scipy uses the exact 5e-3.
                                 #   links pass C0's field elements unchanged (hashes match);
                                 #   C2 rescales them inside the circuit (x 2^(SCALE_C2 - SCALE_C1/C0))
: "${X_MAX:=600}"                # C2 range of chi2 [X_MIN, X_MAX]; chi2 > X_MAX gives
: "${X_MIN:=auto}"               #   p(X_MAX), flagged in results.csv. Set it to the largest
                                 #   chi2 of the tests (ADNI n=128: ~172; 1000 covers n up
                                 #   to ~700 at SIGMA0_SQ 5e-3). It sets C2's lookup table:
                                 #   X_MAX x 2^SCALE_C2 entries (4095 at scale 10 = 9 columns
                                 #   at logrows 20, setup failed; 1000 = ~3 columns).
                                 #   auto = df_max + 8 sd (huge for N_MAX 16384), capped at
                                 #   2^24 / 2^scale (ezkl reads inputs as float32)
: "${DECOMP_C0:=16 5}"           # "<log2 base> <legs>"; standard for all tests; was 16 5
: "${DECOMP_C1:=14 2}"           # "<log2 base> <legs>"; standard for all tests; was 14 2
: "${DECOMP_C2:=16 5}"           # "<log2 base> <legs>"; standard for all tests; was 16 5
# Circuit size: set manually (manual calibration, as in the original circuit files;
# ezkl's calibrate is not used). LOGROWS: the circuit has 2^LOGROWS rows; it must hold
# the circuit's own rows (the build prints them).
: "${LOGROWS_C0:=17}"            # sized to the circuit (C0 needs <= 99k rows + the 2^16 decomp table); standard was 21
: "${LOGROWS_C1:=17}"            # sized to the circuit (C1 needs <= 74k rows); standard was 20
: "${LOGROWS_C2:=19}"            # C2 has ~3k rows; the lookup range is spread over columns; standard was 20

# Circuit testing in build:
#   no  = export ONNX, settings, compile, setup (pk, vk) only; then run and sign.
#         Your data are still witnessed and mocked in run (MOCK=yes).
#   yes = also witness + mock on dummy inputs (stop before setup if one fails) and a
#         self-test proof + verify. A circuit built with "no" is built again with "yes".
: "${CIRCUIT_TEST:=no}"
: "${HEARTBEAT:=120}"             # seconds between progress lines of a long step; 0 = off
: "${DEV_SRS:=no}"               # yes = locally generated SRS (INSECURE, tests only)
: "${SRS_MIN:=17}"               # range for bash chi2_variance.sh srs
: "${SRS_MAX:=22}"

# ---- RUN ----
: "${DATASETS=}"                 # "" = DATASET_NAME@DATASET_VERSION; or several:
                                 #   "processed_data iot_ornl iot_hai"
: "${SIGMA0_SQ:=0.5 processed_data=5e-3 iot_ornl=1 iot_hai=1}"   # sigma0^2 of H0: default, then per dataset
                                 #   (original: 5e-3 for ADNI x 100, 1 for the IoT zbar rows)
: "${SIZES:=10 30 50 100 150 200 250 300}"                           # one-sample datasets (ADNI): n per test, drawn as the original
                                 #   create_cohort (pandas sample, SAMPLE_SEED); "all" = every
                                 #   value; several: "50 100 150" (original sweep)
: "${SAMPLE_SEED:=110}"          # original: random_state=110
: "${A_LEVELS:=${SAMPLES:-all}}"  # multi-sample datasets (IoT): levels of A (sample ids) to run,
                                 #   e.g. "1 2 3"; old name SAMPLES still read
: "${SEED:=12345}"               # nonce seed, used only with NONCE=seed
: "${MOCK:=yes}"                 # ezkl mock on every witness
: "${RUN_LABEL:=}"               # optional tag in the run id ("" = none)
: "${RUN_TAILS:=two}"               # tails to run and sign; "" = TAILS. Each must be built
                                 #   (now or earlier), e.g. RUN_TAILS="two"

# ---- SIGN ----
: "${NEGATIVE_CONTROL:=yes}"     # altered p and a proof checked with another tail's key
                                 #   must fail verify; swapped C2 and a wrong sigma0^2
                                 #   must fail the hash check
: "${ISOLATE_PROOFS:=yes}"       # prove each circuit in a child process (clean memory numbers)
: "${RUN_ID:=}"                  # run to sign/verify; empty = the run just made, else the latest

# ---- SECURITY (see "SECURITY" in the header) ----
: "${NONCE:=secret}"             # nonce hashed with the statistic and df: secret = random
                                 #   from the OS, kept only in the run's private input files;
                                 #   seed = from SEED (reproducible, for tests only)
: "${SALT_KEY:=private/salt.key}"  # your secret key: salts the hash of the data that C0
                                 #   publishes (made at the first run / commit). Never
                                 #   publish, zip or copy it; keep a backup
: "${PINNED_VK=}"                # verify / sign: published/pinned_vk.json (from 'pin') of the
                                 #   circuits you trust; "" = your own build only
: "${DATA_COMMITMENT=}"          # verify / sign: published/commitment_<date>.json (from
                                 #   'commit'): every C0 data hash must equal the committed one

# ---- ENVIRONMENT (the same zkpenv as the other test bash files) ----
: "${CONDA_ENV=zkpenv}"          # environment to activate; "" = use PYTHON / the active python
: "${ZK_HOME:=}"                # shared folder with envs/<CONDA_ENV> and srs/; "" = <folder
                                 #   holding the repository root>/micromamba (original runs:
                                 #   /path/to/micromamba). Missing -> <root>/create_zkpenv.sh makes it
: "${MICROMAMBA:=}"              # micromamba binary; "" = search (see "environment" below)
: "${MAMBA_ROOT_PREFIX:=}"       # its root (envs/<CONDA_ENV>); "" = search
: "${PYTHON:=}"                  # "" = python of the activated env (else python3)
# ----------------------------------------------------------------------------

SETTINGS=(DATASETS_DIR ARTIFACTS_DIR RUNS_DIR TABLE_DIR SRS_DIR
  DATASET_NAME RAW_FILE RAW_SHEET COLUMN_MAP ROW_FILTER VALUE_MULT SOURCE RECEIVED_BY LICENCE
  DATASET_VERSION N_MAX REUSE_TABLE N_MC TABLE_SEED TAIL_POINTS TABLE_WORKERS TAILS HEARTBEAT SCALE_C0 SCALE_C1 SCALE_C2
  X_MAX X_MIN DECOMP_C0 DECOMP_C1 DECOMP_C2 LOGROWS_C0 LOGROWS_C1 LOGROWS_C2 CIRCUIT_TEST
  DEV_SRS SRS_MIN SRS_MAX DATASETS SIGMA0_SQ SIZES SAMPLE_SEED A_LEVELS SEED MOCK RUN_LABEL RUN_TAILS
  NEGATIVE_CONTROL ISOLATE_PROOFS RUN_ID
  NONCE SALT_KEY PINNED_VK DATA_COMMITMENT)

# ---- background job: start / status / logs / stop / resume / autostart ----
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
JOBS="$HERE/jobs"
AUTOSTART_TAG="# zk-chi2var-autostart $HERE"

job_pid()   { cat "$JOBS/job.pid" 2>/dev/null || true; }
job_state() { cat "$JOBS/job.state" 2>/dev/null || echo none; }
job_alive() { local p; p="$(job_pid)"; [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }

job_launch() {          # job_launch <pipeline args...>  (settings from jobs/job.env)
  mkdir -p "$JOBS" "$HERE/logs"
  local log="$HERE/logs/job_$(date +%Y%m%d_%H%M%S).log" a args=""
  for a in "$@"; do args+="$(printf %q "$a") "; done
  printf '%s\n' "$args" > "$JOBS/job.args"
  printf '%s\n' "$log" > "$JOBS/job.log"
  echo running > "$JOBS/job.state"
  rm -f "$JOBS/job.pid"
  touch "$JOBS/job.started"
  # new session (setsid): no SIGHUP from a closed terminal or SSH connection
  eval "setsid nohup env $(cat "$JOBS/job.env") USE_TMUX=no bash $(printf %q "$SELF") __job $args" \
    > "$log" 2>&1 < /dev/null &
  local i
  for i in $(seq 1 50); do [ -s "$JOBS/job.pid" ] && break; sleep 0.1; done
  echo "job started: PID $(job_pid)   steps: $*"
  echo "  log:    $log"
  echo "  status: $SELF status    stop: $SELF stop    follow: $SELF logs"
}

job_status() {
  local st; st="$(job_state)"
  if [ "$st" = none ]; then echo "no job has been started here"; return 0; fi
  if job_alive; then
    echo "state:   RUNNING  (PID $(job_pid), elapsed $(ps -o etime= -p "$(job_pid)" | tr -d ' '))"
  elif [ "$st" = running ]; then
    echo "state:   INTERRUPTED (process gone: server restart, crash or kill -9)"
    echo "         continue it with: $SELF resume"
  else
    echo "state:   $st"
  fi
  echo "steps:   $(cat "$JOBS/job.args" 2>/dev/null)"
  echo "started: $(date -r "$JOBS/job.started" '+%Y-%m-%d %H:%M:%S' 2>/dev/null)"
  echo "log:     $(cat "$JOBS/job.log" 2>/dev/null)"
  if crontab -l 2>/dev/null | grep -qF "$AUTOSTART_TAG"; then echo "autostart: on"; else echo "autostart: off"; fi
  echo "---- last log lines ----"
  grep -v "range-check" "$(cat "$JOBS/job.log" 2>/dev/null)" 2>/dev/null | tail -n 15 || true
}

job_stop() {
  if ! job_alive; then
    [ "$(job_state)" = running ] && echo stopped > "$JOBS/job.state"
    echo "no running job"; return 0
  fi
  local pid pg i; pid="$(job_pid)"
  pg="$(ps -o pgid= -p "$pid" | tr -d ' ')"
  echo stopped > "$JOBS/job.state"
  echo "stopping job PID $pid (process group $pg) ..."
  kill -TERM -- "-$pg" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for i in $(seq 1 30); do job_alive || break; sleep 1; done
  if job_alive; then kill -KILL -- "-$pg" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; fi
  echo "stopped. 'resume --force' would continue it later."
}

job_resume() {
  if job_alive; then echo "job is still running (PID $(job_pid)); nothing to resume"; return 0; fi
  local st; st="$(job_state)"
  if [ "$st" = none ]; then echo "no job to resume"; return 0; fi
  if [ "$st" != running ] && [ "${1:-}" != "--force" ]; then
    echo "last job is '$st' -- nothing to resume (use 'resume --force' to continue it anyway)"
    return 0
  fi
  local args run=""; args="$(cat "$JOBS/job.args")"
  # interrupted while signing a run it had made: sign only that run (reuses finished proofs)
  if [[ " $args " == *" sign "* ]]; then
    case "$RUNS_DIR" in /*) rdir="$RUNS_DIR" ;; *) rdir="$HERE/$RUNS_DIR" ;; esac
    run="$(find "$rdir" -maxdepth 1 -name 'chi2__*' -newer "$JOBS/job.started" \
           -exec test -f '{}/state.json' ';' ! -exec test -f '{}/sign_summary.json' ';' -print 2>/dev/null \
           | sort | tail -n 1)"
  fi
  [[ " $args " == *" --run "* ]] && run=""
  echo "resuming the interrupted job (settings frozen at start)"
  if [ -n "$run" ]; then
    job_launch sign --run "$(basename "$run")"
  else
    eval "set -- $args"
    job_launch "$@"
  fi
}

job_autostart() {
  local line="@reboot sleep 90 && cd $(printf %q "$HERE") && USE_TMUX=no bash $(printf %q "$SELF") resume >> $(printf %q "$HERE/logs/autostart.log") 2>&1 $AUTOSTART_TAG"
  local keep                     # read the whole crontab first, then write it back
  case "${1:-status}" in
    on)  command -v crontab >/dev/null || { echo "crontab not available on this machine" >&2; exit 10; }
         mkdir -p "$HERE/logs"
         keep="$(crontab -l 2>/dev/null | grep -vF "$AUTOSTART_TAG" || true)"
         { [ -n "$keep" ] && printf '%s\n' "$keep"; echo "$line"; } | crontab -
         echo "autostart on: after a reboot, an interrupted job resumes (log: logs/autostart.log)" ;;
    off) command -v crontab >/dev/null || { echo "autostart off"; return 0; }
         keep="$(crontab -l 2>/dev/null | grep -vF "$AUTOSTART_TAG" || true)"
         if [ -n "$keep" ]; then printf '%s\n' "$keep" | crontab -; else crontab -r 2>/dev/null || true; fi
         echo "autostart off" ;;
    status) if crontab -l 2>/dev/null | grep -qF "$AUTOSTART_TAG"; then echo "autostart: on"; else echo "autostart: off"; fi ;;
    *) echo "autostart on|off|status" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  start)
    shift
    if job_alive; then echo "a job is already running (PID $(job_pid)); '$SELF stop' first" >&2; exit 2; fi
    for a in "$@"; do
      case "$a" in data|build|run|sign|--force|--run) ;; *) [[ "${prev:-}" == --run ]] || { echo "start takes steps (data build run sign), --force, --run ID" >&2; exit 2; } ;; esac
      prev="$a"
    done
    (( $# )) || read -r -a STEPARGS <<< "$STEPS"
    mkdir -p "$JOBS"
    envs=""                          # freeze every setting now, so resume repeats the same job
    for v in "${SETTINGS[@]}" PYTHON CONDA_ENV MICROMAMBA MAMBA_ROOT_PREFIX ZK_HOME; do envs+="$v=$(printf %q "${!v}") "; done
    printf '%s\n' "$envs" > "$JOBS/job.env"
    if (( $# )); then job_launch "$@"; else job_launch "${STEPARGS[@]}"; fi
    exit 0 ;;
  status) job_status; exit 0 ;;
  logs)   log="$(cat "$JOBS/job.log" 2>/dev/null)"; [ -n "$log" ] || { echo "no job log"; exit 0; }
          exec tail -n 40 -f "$log" ;;
  stop)   job_stop; exit 0 ;;
  resume) job_resume "${2:-}"; exit 0 ;;
  autostart) job_autostart "${2:-status}"; exit 0 ;;
  __job)                             # internal: the detached job itself
    shift
    mkdir -p "$JOBS"; echo $$ > "$JOBS/job.pid"
    trap '' HUP
    # sign runs as its own process after build/run, so the proofs get all the memory
    first=(); has_sign=0; sign_extra=()
    while (( $# )); do
      case "$1" in
        sign) has_sign=1 ;;
        --run) sign_extra=(--run "$2"); shift ;;
        *) first+=("$1") ;;
      esac
      shift
    done
    rc=0
    if (( ${#first[@]} )); then USE_TMUX=no bash "$SELF" "${first[@]}" || rc=$?; fi
    if (( rc == 0 && has_sign )) && [ "$(job_state)" = running ]; then
      USE_TMUX=no bash "$SELF" sign "${sign_extra[@]}" || rc=$?
    fi
    if [ "$(job_state)" = running ]; then
      if (( rc == 0 )); then echo done > "$JOBS/job.state"; else echo "failed (exit $rc)" > "$JOBS/job.state"; fi
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] job finished, exit $rc"
    exit "$rc" ;;
  clean)                             # proving keys only; everything else is kept
    shift
    case "$ARTIFACTS_DIR" in /*) adir="$ARTIFACTS_DIR" ;; *) adir="$HERE/$ARTIFACTS_DIR" ;; esac
    if job_alive || pgrep -f "$HERE/run_setup_pro" >/dev/null 2>&1; then
      echo "a build / run / sign of this package is running; clean after it has finished" >&2
      exit 2
    fi
    mapfile -t PKS < <(find "$adir" -name pk.key -type f 2>/dev/null | sort)
    if (( ${#PKS[@]} == 0 )); then echo "no proving keys (pk.key) in $adir"; exit 0; fi
    total=0
    for f in "${PKS[@]}"; do
      sz=$(stat -c %s "$f"); total=$((total + sz))
      awk -v b="$sz" -v f="${f#$HERE/}" 'BEGIN { printf "  %7.1f GB  %s\n", b / 1e9, f }'
    done
    awk -v b="$total" -v n="${#PKS[@]}" 'BEGIN { printf "  %7.1f GB  in %d proving keys\n", b / 1e9, n }'
    if [[ "${1:-}" != "--yes" ]]; then
      echo "nothing deleted; '$SELF clean --yes' deletes these pk.key files only"
      echo "(vk.key, settings.json, network.compiled, model.onnx, manifest.json and runs/ are kept;"
      echo " sign makes a missing pk.key again with ezkl setup and checks its vk is byte-identical)"
      exit 0
    fi
    for f in "${PKS[@]}"; do
      sz=$(stat -c %s "$f")
      rm -f "$f"
      printf '%s\n' "pk.key ($sz bytes) removed on $(date '+%Y-%m-%d %H:%M:%S') by '$SELF clean' to save disk." \
        "vk.key, settings.json, network.compiled, model.onnx and manifest.json are kept, so proofs" \
        "made with this circuit can still be verified. sign makes pk.key again automatically (ezkl" \
        "setup from network.compiled and the same SRS) and checks that the new vk is byte-identical" \
        "to vk.key; if it is not, rebuild the circuit with 'build --force'." > "$(dirname "$f")/PK_REMOVED.txt"
    done
    df -h "$adir" | tail -n 1 | awk '{ print "deleted; free disk now " $4 }'
    exit 0 ;;
esac

# ---- command line ----
CMDS=(); EXTRA=()
while (( $# )); do
  case "$1" in
    data|build|run|sign|check|list|srs|verify|commit|pin) CMDS+=("$1") ;;
    --force) EXTRA+=(--force) ;;
    --run) shift; EXTRA+=(--run "${1:?--run needs a run id}") ;;
    *) echo "unknown argument '$1' (see --help)" >&2; exit 2 ;;
  esac
  shift
done
if (( ${#CMDS[@]} == 0 )); then read -r -a CMDS <<< "$STEPS"; fi

# ---- environment: activate CONDA_ENV (zkpenv) ----
# Searched in this order; the first that has envs/<CONDA_ENV> is used:
#   1. MICROMAMBA + MAMBA_ROOT_PREFIX as set above
#   2. <project root>/micromamba (nearest folder above this one holding
#      create_zkpenv.sh), or <project root>/<CONDA_ENV>/bin/activate (a venv)
#   3. micromamba on PATH with $MAMBA_ROOT_PREFIX, ~/micromamba, /opt/conda (Docker)
#   4. conda on PATH (conda activate)
# In the Docker image zkpenv is at /opt/conda/envs/zkpenv (see Dockerfile).
activate_env() {
  local root d mm pre
  root=""; d="$HERE"
  while [[ "$d" != "/" ]]; do
    [[ -f "$d/create_zkpenv.sh" ]] && { root="$d"; break; }
    d="$(dirname "$d")"
  done
  local cands=()                     # "micromamba-binary|root-prefix"
  [[ -n "$MICROMAMBA" ]] && cands+=("$MICROMAMBA|${MAMBA_ROOT_PREFIX:-$HOME/micromamba}")
  [[ -n "$root" ]] && cands+=("$root/micromamba/bin/micromamba|$root/micromamba")
  mm="$(command -v micromamba 2>/dev/null || true)"
  if [[ -n "$mm" && -x "$mm" ]]; then
    for pre in "$MAMBA_ROOT_PREFIX" "$HOME/micromamba" /opt/conda; do
      [[ -n "$pre" ]] && cands+=("$mm|$pre")
    done
  fi
  for c in "${cands[@]}"; do
    mm="${c%%|*}"; pre="${c#*|}"
    if [[ -x "$mm" && -d "$pre/envs/$CONDA_ENV" ]]; then
      export MAMBA_ROOT_PREFIX="$pre"
      set +u
      eval "$("$mm" shell hook --shell bash)"
      micromamba activate "$pre/envs/$CONDA_ENV" || { set -u; echo "could not activate $pre/envs/$CONDA_ENV" >&2; exit 10; }
      set -u
      echo "env: $pre/envs/$CONDA_ENV (micromamba)" >&2
      ENV_PY="$pre/envs/$CONDA_ENV/bin/python"   # this env's python, whatever PATH says
      return 0
    fi
  done
  if [[ -n "$root" && -f "$root/$CONDA_ENV/bin/activate" ]]; then
    set +u; source "$root/$CONDA_ENV/bin/activate"; set -u
    echo "env: $root/$CONDA_ENV (venv)" >&2
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    set +u
    eval "$(conda shell.bash hook)" && conda activate "$CONDA_ENV" 2>/dev/null \
      && { set -u; echo "env: $CONDA_ENV (conda)" >&2; return 0; }
    set -u
  fi
  echo "environment '$CONDA_ENV' not found." >&2
  if (( ${#cands[@]} )); then
    echo "Looked in:" >&2
    for c in "${cands[@]}"; do echo "  ${c#*|}/envs/$CONDA_ENV  (micromamba ${c%%|*})" >&2; done
  else
    echo "No micromamba found: MICROMAMBA is empty, no create_zkpenv.sh in a folder above" >&2
    echo "$HERE, and no micromamba or conda on PATH." >&2
  fi
  [[ -n "$root" ]] && echo "  $root/$CONDA_ENV (venv): not there either" >&2
  echo "Set MICROMAMBA and MAMBA_ROOT_PREFIX in the settings, create the env with" >&2
  echo "create_zkpenv.sh, or set CONDA_ENV=\"\" to use PYTHON as it is." >&2
  exit 10
}
# The SHARED zkpenv: ZK_HOME/envs/<CONDA_ENV>, with ZK_HOME = <folder holding root>/micromamba
# (root = the nearest folder above this one with create_zkpenv.sh; in the original runs
# /path/to/micromamba), whatever env your shell has active. Its SRS: ZK_HOME/srs.
# No env there (or no srs/ folder, or a library missing) -> <root>/create_zkpenv.sh makes it:
# micromamba, the env with the pinned libraries, and the public SRS SRS_MIN..SRS_MAX.
PAPER_ROOT=""; d="$HERE"
while [[ "$d" != "/" ]]; do
  [[ -f "$d/create_zkpenv.sh" ]] && { PAPER_ROOT="$d"; break; }
  d="$(dirname "$d")"
done
if [[ -z "$ZK_HOME" && -n "$PAPER_ROOT" ]]; then ZK_HOME="$(dirname "$PAPER_ROOT")/micromamba"; fi
make_zkpenv() {                      # make_zkpenv <reason>: <root>/create_zkpenv.sh for ZK_HOME
  if [[ -z "$PAPER_ROOT" ]]; then
    echo "$1, and no create_zkpenv.sh in a folder above $HERE to make it" >&2; exit 10
  fi
  echo "env: $1 -> running $PAPER_ROOT/create_zkpenv.sh (it skips what already exists)" >&2
  ZK_HOME="$ZK_HOME" CONDA_ENV="$CONDA_ENV" SRS_MIN="$SRS_MIN" SRS_MAX="$SRS_MAX" \
    bash "$PAPER_ROOT/create_zkpenv.sh" || { echo "create_zkpenv.sh failed (exit $?)" >&2; exit 10; }
}
ENV_PY=""
if [[ -n "$CONDA_ENV" && -n "$ZK_HOME" ]]; then
  if [[ ! -x "$ZK_HOME/envs/$CONDA_ENV/bin/python" ]]; then
    make_zkpenv "no env at $ZK_HOME/envs/$CONDA_ENV"
  elif [[ -z "$SRS_DIR" && ! -d "$ZK_HOME/srs" ]]; then
    make_zkpenv "no SRS folder at $ZK_HOME/srs"
  fi
  export MAMBA_ROOT_PREFIX="$ZK_HOME" CONDA_PREFIX="$ZK_HOME/envs/$CONDA_ENV" CONDA_DEFAULT_ENV="$CONDA_ENV"
  export PATH="$CONDA_PREFIX/bin:$PATH"
  ENV_PY="$CONDA_PREFIX/bin/python"
  echo "env: $CONDA_PREFIX (shared, ZK_HOME=$ZK_HOME)" >&2
elif [[ -n "$CONDA_ENV" ]]; then
  activate_env                       # no root folder above this one (e.g. Docker): search
fi
# SRS folder: next to the environment unless set
if [[ -z "$SRS_DIR" ]]; then
  SRS_DIR="artifacts/srs"
  for d in "$ZK_HOME" "${MAMBA_ROOT_PREFIX:-}"; do
    if [[ -n "$d" && -d "$d/srs" ]]; then SRS_DIR="$d/srs"; break; fi
  done
fi
if [[ "${DEV_SRS:-no}" =~ ^(yes|true|1)$ && "$SRS_DIR" == "${MAMBA_ROOT_PREFIX:-/nonexistent}/srs" ]]; then
  echo "DEV_SRS=yes would put an INSECURE locally made SRS into the shared folder $SRS_DIR," >&2
  echo "where every project would reuse it. For tests set e.g. SRS_DIR=artifacts/srs_dev." >&2
  exit 10
fi
echo "srs: $SRS_DIR" >&2

if [[ -z "$PYTHON" ]]; then
  hash -r
  if [[ -n "${ENV_PY:-}" && -x "$ENV_PY" ]]; then PYTHON="$ENV_PY"
  elif [[ -n "$CONDA_ENV" ]]; then PYTHON="$(command -v python || command -v python3)"
  else PYTHON="python3"; fi
fi

# ---- Python: numpy, scipy, torch, onnx and ezkl must import together ----
check_python() {
  "$PYTHON" -c "import numpy, scipy, torch, onnx, ezkl, psutil, openpyxl" >/dev/null 2>&1
}
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "PYTHON=$PYTHON not found" >&2; exit 10
fi
if ! check_python; then
  if PYTHONNOUSERSITE=1 check_python; then
    export PYTHONNOUSERSITE=1
    echo "note: packages in ~/.local clash with the system ones; ignoring ~/.local for this run" >&2
  elif [[ -n "$ZK_HOME" && "$PYTHON" == "$ZK_HOME/envs/$CONDA_ENV/bin/python" ]]; then
    make_zkpenv "a library is missing in $ZK_HOME/envs/$CONDA_ENV"
    if ! PYTHONNOUSERSITE=1 check_python; then
      echo "libraries still missing after create_zkpenv.sh:" >&2
      PYTHONNOUSERSITE=1 "$PYTHON" -c "import numpy, scipy, torch, onnx, ezkl, psutil, openpyxl" 2>&1 | tail -1 >&2 || true
      exit 10
    fi
    export PYTHONNOUSERSITE=1
  else
    echo "Python packages missing for $PYTHON. Install them with:" >&2
    echo "  $PYTHON -m pip install -r $HERE/requirements.txt" >&2
    "$PYTHON" -c "import numpy, scipy, torch, onnx, ezkl, psutil, openpyxl" 2>&1 | tail -1 >&2 || true
    exit 10
  fi
fi

ARGS=()
for v in "${SETTINGS[@]}"; do ARGS+=(--set "$v=${!v}"); done

export TORCH_ONNX_EXPORTER_LEGACY=1 KMP_DUPLICATE_LIB_OK=TRUE
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${CMDS[*]}  (python: $("$PYTHON" -c 'import sys; print(sys.executable)'))"
exec "$PYTHON" "$HERE/run_setup_pro.py" "${CMDS[@]}" --root "$HERE" "${ARGS[@]}" "${EXTRA[@]}"