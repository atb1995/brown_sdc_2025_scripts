#!/usr/bin/env bash
# submit_runs.sh — unified submit entrypoint.
# Supports:
#   1) submit everything
#   2) submit by test case
#   3) submit by test case + family (imex|sdc|rk)
#
# Usage examples:
#   ./submit_runs.sh --all
#   ./submit_runs.sh --all --no-reference
#   ./submit_runs.sh --case w1
#   ./submit_runs.sh --case gw_convergence --family sdc
#   ./submit_runs.sh --case baroclinic_wave --family imex
#   FWSW_DATA_ROOT=/projects/u35z/fwsw_paper_data ./submit_runs.sh --all
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

print_help() {
  cat <<'EOF'
submit_runs.sh options:
  --all
  --case <w1|gravity_wave|gw_convergence|w6_convergence|moist_bubble|baroclinic_wave>
  --family <imex|sdc|rk>
  --no-reference
  --dry-run

Notes:
  - --family is valid with gw_convergence, w6_convergence, and baroclinic_wave.
  - For baroclinic_wave: sdc -> all SDC presets, imex -> ark3/ark4/ssp3.
  - --no-reference skips reference runs: w1_true, gravity_wave reference, and rk families in gw/w6 convergence.
EOF
}

run_cmd() {
  if $DRY_RUN; then
    echo "[DRY RUN] $*"
  else
    "$@"
  fi
}

submit_case_w1() {
  if $INCLUDE_REFERENCE; then
    run_cmd "${SCRIPT_DIR}/submit_w1_true.sh"
  else
    echo "Skipping w1 reference run (--no-reference)."
  fi
  run_cmd "${SCRIPT_DIR}/submit_w1.sh"
}

submit_case_gravity_wave() {
  if $INCLUDE_REFERENCE; then
    run_cmd "${SCRIPT_DIR}/submit_gravity_wave_ref.sh"
  else
    echo "Skipping gravity_wave reference run (--no-reference)."
  fi
}

submit_case_moist_bubble() {
  run_cmd "${SCRIPT_DIR}/submit_moist_bf.sh"
}

submit_case_gw_convergence() {
  local family="$1"
  case "$family" in
    all)
      run_cmd "${SCRIPT_DIR}/submit_imex_gw_all.sh"
      run_cmd "${SCRIPT_DIR}/submit_sdc_gw_all.sh"
      if $INCLUDE_REFERENCE; then
        run_cmd "${SCRIPT_DIR}/submit_rk_gw.sh"
      else
        echo "Skipping gw_convergence rk reference run (--no-reference)."
      fi
      ;;
    imex)
      run_cmd "${SCRIPT_DIR}/submit_imex_gw_all.sh"
      ;;
    sdc)
      run_cmd "${SCRIPT_DIR}/submit_sdc_gw_all.sh"
      ;;
    rk)
      if $INCLUDE_REFERENCE; then
        run_cmd "${SCRIPT_DIR}/submit_rk_gw.sh"
      else
        echo "Skipping gw_convergence rk reference run (--no-reference)."
      fi
      ;;
    *)
      echo "ERROR: Unsupported family '$family' for gw_convergence." >&2
      exit 1
      ;;
  esac
}

submit_case_w6_convergence() {
  local family="$1"
  case "$family" in
    all)
      run_cmd "${SCRIPT_DIR}/submit_imex_w6_all.sh"
      run_cmd "${SCRIPT_DIR}/submit_sdc_w6_all.sh"
      if $INCLUDE_REFERENCE; then
        run_cmd "${SCRIPT_DIR}/submit_rk_w6.sh"
      else
        echo "Skipping w6_convergence rk reference run (--no-reference)."
      fi
      ;;
    imex)
      run_cmd "${SCRIPT_DIR}/submit_imex_w6_all.sh"
      ;;
    sdc)
      run_cmd "${SCRIPT_DIR}/submit_sdc_w6_all.sh"
      ;;
    rk)
      if $INCLUDE_REFERENCE; then
        run_cmd "${SCRIPT_DIR}/submit_rk_w6.sh"
      else
        echo "Skipping w6_convergence rk reference run (--no-reference)."
      fi
      ;;
    *)
      echo "ERROR: Unsupported family '$family' for w6_convergence." >&2
      exit 1
      ;;
  esac
}

submit_case_baroclinic_wave() {
  local family="$1"
  case "$family" in
    all)
      run_cmd "${SCRIPT_DIR}/submit_baro.sh"
      ;;
    sdc)
      run_cmd "${SCRIPT_DIR}/submit_baro.sh" --sdc-family
      ;;
    imex)
      run_cmd "${SCRIPT_DIR}/submit_baro.sh" --imex-family
      ;;
    *)
      echo "ERROR: Unsupported family '$family' for baroclinic_wave (use sdc|imex|all)." >&2
      exit 1
      ;;
  esac
}

ALL=false
DRY_RUN=false
INCLUDE_REFERENCE=true
CASE=""
FAMILY="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all)
      ALL=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --no-reference)
      INCLUDE_REFERENCE=false
      shift
      ;;
    --case)
      CASE="${2:-}"
      shift 2
      ;;
    --family)
      FAMILY="${2:-}"
      shift 2
      ;;
    -h|--help)
      print_help
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      print_help
      exit 1
      ;;
  esac
done

if $ALL && [[ -n "$CASE" ]]; then
  echo "ERROR: Use either --all or --case, not both." >&2
  exit 1
fi

if ! $ALL && [[ -z "$CASE" ]]; then
  echo "ERROR: Provide --all or --case." >&2
  print_help
  exit 1
fi

if $ALL; then
  submit_case_w1
  submit_case_gravity_wave
  submit_case_gw_convergence all
  submit_case_w6_convergence all
  submit_case_moist_bubble
  submit_case_baroclinic_wave all
  exit 0
fi

case "$CASE" in
  w1)
    if [[ "$FAMILY" != "all" ]]; then
      echo "WARNING: ignoring --family for case w1." >&2
    fi
    submit_case_w1
    ;;
  gravity_wave)
    if [[ "$FAMILY" != "all" ]]; then
      echo "WARNING: ignoring --family for case gravity_wave." >&2
    fi
    submit_case_gravity_wave
    ;;
  gw_convergence)
    submit_case_gw_convergence "$FAMILY"
    ;;
  w6_convergence)
    submit_case_w6_convergence "$FAMILY"
    ;;
  moist_bubble)
    if [[ "$FAMILY" != "all" ]]; then
      echo "WARNING: ignoring --family for case moist_bubble." >&2
    fi
    submit_case_moist_bubble
    ;;
  baroclinic_wave)
    submit_case_baroclinic_wave "$FAMILY"
    ;;
  *)
    echo "ERROR: Unknown case '$CASE'." >&2
    print_help
    exit 1
    ;;
esac
