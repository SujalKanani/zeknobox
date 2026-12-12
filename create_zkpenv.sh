#!/usr/bin/env bash
# ============================================================================
#  create_zkpenv.sh -- the Python environment and KZG SRS for every test in this repository
#
#  Makes ONE shared folder next to this repository (not inside it):
#      <folder holding the repository>/micromamba/
#          bin/micromamba          micromamba itself (downloaded if not on PATH)
#          envs/zkpenv/            Python 3.10 + every library the repository code imports
#          srs/kzg17..22.srs       the public KZG SRS (https://kzg.ezkl.xyz), sha256 checked
#  In the original runs that is /path/to/micromamba (already there: nothing is redone).
#
#  You normally never call this yourself: every test bash file (chi2_variance.sh,
#  f_test.sh, t_test_one_sample.sh, t_test_pooled.sh, t_test_welch.sh) calls it when
#  that folder, the env, the SRS folder or a library is missing.
#
#  Usage:   bash create_zkpenv.sh                     env + SRS (skips what is there)
#           SRS_ONLY=yes bash create_zkpenv.sh        SRS only
#           SKIP_SRS=yes bash create_zkpenv.sh        env only
#           ZK_HOME=/some/folder bash create_zkpenv.sh   another place
#  Needs:   bash, curl, tar with bzip2; ~3 GB disk for the env, ~1 GB for SRS 17..22.
#
#  Versions: the exact versions of the env the reported results were made with.
#  ezkl is pinned: proof format, instance layout and fixed-point rounding
#  are version specific, so another ezkl version can give other proofs.
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # repository root

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  awk 'NR>1 && /^# ====/ {n++; if (n==2) exit} NR>1 {sub(/^# ?/, ""); print}' "$0"; exit 0
fi

# ----------------------------- settings ------------------------------------
: "${ZK_HOME:=$(dirname "$HERE")/micromamba}"   # the shared folder (env + srs)
: "${CONDA_ENV:=zkpenv}"                        # env name: ZK_HOME/envs/<CONDA_ENV>
: "${PYTHON_VERSION:=3.10}"                     # reference env: Python 3.10
: "${SRS_MIN:=17}"                              # SRS files kzg<SRS_MIN>..kzg<SRS_MAX>
: "${SRS_MAX:=22}"                              #   (the circuits use logrows 17..22)
: "${SRS_URL:=https://kzg.ezkl.xyz}"            # public SRS host
: "${SRS_ONLY:=no}"                             # yes = SRS only, no env
: "${SKIP_SRS:=no}"                             # yes = env only, no SRS
: "${TORCH_INDEX:=https://download.pytorch.org/whl/cpu}"   # CPU build of torch
# ----------------------------------------------------------------------------

# Every library the repository's .py files import (run_setup_pro.py, circuit_c*.py,
# make_datasets_*.py, tests/, Plot_results/*.py), at the reference env's versions.
TORCH_PIN="torch==2.9.0"                        # from TORCH_INDEX (= 2.9.0+cpu)
PINS=(
  "ezkl==23.0.5"        # proofs (pinned: proof format / rounding are version specific)
  "numpy==2.1.2"
  "scipy==1.15.3"       # scipy reference p-values
  "onnx==1.19.1"        # circuit export
  "onnxruntime==1.23.2"
  "protobuf==7.36.2"    # onnx
  "psutil==7.2.2"       # memory / cpu numbers in timings.csv, heartbeat
  "openpyxl==3.1.5"     # dataset store (data.xlsx, registry.xlsx), results.xlsx
  "pandas==2.3.3"       # tests and Plot_results
  "pytest==9.2.0"       # tests
  "matplotlib==3.10.9"  # Plot_results: figures (aggregate_results.py, plot_iot.py)
)
IMPORTS="numpy, scipy, torch, onnx, ezkl, psutil, openpyxl, pandas, pytest, matplotlib"

# sha256 of the public SRS (the same table as PUBLIC_SRS_SHA256 in run_setup_pro.py:
# verify and sign accept no other SRS unless DEV_SRS=yes)
declare -A SRS_SHA=(
  [17]=41509f380362a8d14401c5ae92073154922fe23e45459ce6f696f58607655db7
  [18]=d0148475717a2ba269784a178cb0ab617bc77f16c58d4a3cbdfe785b591c7034
  [19]=d1a1655b4366a766d1578beb257849a92bf91cb1358c1a2c37ab180c5d3a204d
  [20]=54ef75911da76d7a6b7ea341998aaf66cb06c679c53e0a88a4fe070dd3add963
  [21]=486e044cf98704e07f41137d2b89698dc03d1fbf34d13b60902fea19a6013b4b
  [22]=1ee9b4396db3e4e2516ac5016626ab6ba967f091d5d23afbdb7df122a0bb9d0c
  [23]=748e48b9b6d06f9c82d26bf551d0af43ee2e801e4be56d7ccb20312e267fd1d6
  [24]=f94fa4afa2f5147680f907d4dd96a8826206c26bd3328cd379feaed614b234de
  [25]=dec49a69893fbcd66cd06296b2d936a6aceb431c130b2e52675fe4274b504f57
)

log() { echo "[$(date '+%H:%M:%S')] create_zkpenv: $*" >&2; }
die() { log "ERROR: $*"; exit 10; }

ENV_DIR="$ZK_HOME/envs/$CONDA_ENV"
ENV_PY="$ENV_DIR/bin/python"
log "folder: $ZK_HOME   env: $ENV_DIR   srs: $ZK_HOME/srs"
mkdir -p "$ZK_HOME"

# ---- 1. micromamba ----
find_micromamba() {
  if [[ -x "$ZK_HOME/bin/micromamba" ]]; then echo "$ZK_HOME/bin/micromamba"; return; fi
  command -v micromamba 2>/dev/null || true
}
get_micromamba() {
  local os arch plat
  os="$(uname -s)"; arch="$(uname -m)"
  case "$os/$arch" in
    Linux/x86_64)   plat=linux-64 ;;
    Linux/aarch64)  plat=linux-aarch64 ;;
    Darwin/x86_64)  plat=osx-64 ;;
    Darwin/arm64)   plat=osx-arm64 ;;
    *) die "no micromamba build known for $os/$arch; install micromamba and put it on PATH" ;;
  esac
  command -v curl >/dev/null || die "curl is needed to download micromamba"
  log "downloading micromamba ($plat) to $ZK_HOME/bin/micromamba"
  mkdir -p "$ZK_HOME/bin"
  curl -fsSL "https://micro.mamba.pm/api/micromamba/$plat/latest" \
    | tar -xj -C "$ZK_HOME" bin/micromamba \
    || die "micromamba download failed (https://micro.mamba.pm/api/micromamba/$plat/latest)"
  chmod +x "$ZK_HOME/bin/micromamba"
}

# ---- 2. the env ----
env_ok() { [[ -x "$ENV_PY" ]] && PYTHONNOUSERSITE=1 "$ENV_PY" -c "import $IMPORTS" >/dev/null 2>&1; }

make_env() {
  local mm
  if [[ ! -x "$ENV_PY" ]]; then
    mm="$(find_micromamba)"
    [[ -n "$mm" ]] || { get_micromamba; mm="$ZK_HOME/bin/micromamba"; }
    log "creating $ENV_DIR (python $PYTHON_VERSION, conda-forge) with $mm"
    MAMBA_ROOT_PREFIX="$ZK_HOME" "$mm" create -y -p "$ENV_DIR" -c conda-forge \
      "python=$PYTHON_VERSION" pip || die "micromamba create failed"
  else
    log "env exists: $ENV_DIR; a library is missing, installing the pinned ones"
  fi
  log "installing the pinned libraries into $ENV_DIR (installed ones are skipped)"
  PYTHONNOUSERSITE=1 "$ENV_PY" -m pip install --no-input "$TORCH_PIN" --index-url "$TORCH_INDEX" \
    || die "torch install failed (index $TORCH_INDEX)"
  PYTHONNOUSERSITE=1 "$ENV_PY" -m pip install --no-input "${PINS[@]}" \
    || die "pip install of the pinned libraries failed"
  env_ok || { PYTHONNOUSERSITE=1 "$ENV_PY" -c "import $IMPORTS" 2>&1 | tail -n 3 >&2
              die "the env was made but '$IMPORTS' do not import together"; }
  PYTHONNOUSERSITE=1 "$ENV_PY" - > "$ENV_DIR/zkpenv_versions.txt" <<'EOF'
import importlib.metadata as md, sys
print("python", sys.version.split()[0])
for p in ("ezkl", "numpy", "scipy", "torch", "onnx", "onnxruntime", "protobuf", "psutil",
          "openpyxl", "pandas", "pytest", "matplotlib"):
    try:
        print(p, md.version(p))
    except md.PackageNotFoundError:
        print(p, "MISSING")
EOF
  log "env ready; versions in $ENV_DIR/zkpenv_versions.txt:"
  sed 's/^/    /' "$ENV_DIR/zkpenv_versions.txt" >&2
}

# ---- 3. the public SRS ----
sha_of() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

get_srs() {
  local dir="$ZK_HOME/srs" k f want size fail=0 got=()
  mkdir -p "$dir"
  for k in $(seq "$SRS_MIN" "$SRS_MAX"); do
    f="$dir/kzg$k.srs"; want="${SRS_SHA[$k]:-}"
    if [[ -s "$f" ]]; then
      if [[ -z "$want" || "$(sha_of "$f")" == "$want" ]]; then log "srs kzg$k: present"; continue; fi
      log "srs kzg$k: present but not the public file (sha256) -- downloading again"
    fi
    command -v curl >/dev/null || die "curl is needed to download the SRS"
    log "srs kzg$k: downloading $SRS_URL/kzg$k.srs"
    if ! curl -fL --retry 3 -o "$f.partial" "$SRS_URL/kzg$k.srs"; then
      log "srs kzg$k: download FAILED ($SRS_URL)"; rm -f "$f.partial"; fail=1; continue
    fi
    size=$(wc -c < "$f.partial" | tr -d ' ')
    if (( size < (1 << k) * 32 )) || head -c 512 "$f.partial" | grep -qai '<html'; then
      log "srs kzg$k: not an SRS file ($size bytes; HTML or too small)"; rm -f "$f.partial"; fail=1; continue
    fi
    if [[ -n "$want" && "$(sha_of "$f.partial")" != "$want" ]]; then
      log "srs kzg$k: sha256 is not the public one"; rm -f "$f.partial"; fail=1; continue
    fi
    mv "$f.partial" "$f"
    got+=("kzg$k.srs")
    log "srs kzg$k: ok ($size bytes)"
  done
  if (( ${#got[@]} )); then          # SHA256SUMS: replace only the lines of new downloads
    {
      [[ -f "$dir/SHA256SUMS" ]] && grep -vE "  ($(IFS='|'; echo "${got[*]}"))\$" "$dir/SHA256SUMS" || true
      for f in "${got[@]}"; do
        k="${f//[!0-9]/}"; printf '%s  %s\n' "${SRS_SHA[$k]:-$(sha_of "$dir/$f")}" "$f"
      done
    } > "$dir/SHA256SUMS.new" && mv "$dir/SHA256SUMS.new" "$dir/SHA256SUMS"
  fi
  (( fail == 0 )) || die "some SRS files failed (see above); run again, or set SRS_URL"
}

if [[ "$SRS_ONLY" != "yes" ]]; then
  if env_ok; then log "env complete: $ENV_DIR (nothing to install)"; else make_env; fi
fi
if [[ "$SKIP_SRS" != "yes" ]]; then get_srs; fi
log "done: env $ENV_DIR, srs $ZK_HOME/srs"
