#!/usr/bin/env bash
# submit_baro.sh — Dry baroclinic channel, one job per scheme → Isambard 3
# SCHEME presets:
#   sdc33_gauss, sdc22_gauss, sdc22_radau, ark3, ark4, ssp3
# All run settings (nx, ny, nlayers, dt, tmax, M, k, qdelta_imp, ...) live in
# the "User configuration" block of run/run_dry_baroclinic.slurm.
#
# Usage: ./submit_baro.sh [--dry-run] [scheme flags]
#   Scheme flags:
#     --sdc          (alias for --sdc33-gauss)
#     --sdc33-gauss  --sdc22-gauss  --sdc22-radau
#     --ark3         --ark4          --ssp3
#   Family flags:
#     --sdc-family   --imex-family
#   No scheme flags → submit all presets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="$SCRIPT_DIR/run/run_dry_baroclinic.slurm"
LOG_DIR="$SCRIPT_DIR/logs"

DRY_RUN=false
RUN_SDC33_GAUSS=false
RUN_SDC22_GAUSS=false
RUN_SDC22_RADAU=false
RUN_ARK3=false
RUN_ARK4=false
RUN_SSP3=false
for arg in "$@"; do
  case $arg in
    --dry-run) DRY_RUN=true ;;
    --sdc-family)
      RUN_SDC33_GAUSS=true
      RUN_SDC22_GAUSS=true
      RUN_SDC22_RADAU=true
      ;;
    --imex-family)
      RUN_ARK3=true
      RUN_ARK4=true
      RUN_SSP3=true
      ;;
    --sdc|--sdc33-gauss) RUN_SDC33_GAUSS=true ;;
    --sdc22-gauss)       RUN_SDC22_GAUSS=true ;;
    --sdc22-radau)       RUN_SDC22_RADAU=true ;;
    --ark3)              RUN_ARK3=true ;;
    --ark4)    RUN_ARK4=true ;;
    --ssp3)    RUN_SSP3=true ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

if ! $RUN_SDC33_GAUSS && ! $RUN_SDC22_GAUSS && ! $RUN_SDC22_RADAU && ! $RUN_ARK3 && ! $RUN_ARK4 && ! $RUN_SSP3; then
  RUN_SDC33_GAUSS=true
  RUN_SDC22_GAUSS=true
  RUN_SDC22_RADAU=true
  RUN_ARK3=true
  RUN_ARK4=true
  RUN_SSP3=true
fi

mkdir -p "$LOG_DIR"

SCHEMES=()
$RUN_SDC33_GAUSS && SCHEMES+=(sdc33_gauss)
$RUN_SDC22_GAUSS && SCHEMES+=(sdc22_gauss)
$RUN_SDC22_RADAU && SCHEMES+=(sdc22_radau)
$RUN_ARK3        && SCHEMES+=(ark3)
$RUN_ARK4 && SCHEMES+=(ark4)
$RUN_SSP3 && SCHEMES+=(ssp3)

echo "FWSW dry baroclinic — $(date)"
for scheme in "${SCHEMES[@]}"; do
  job="fwsw_baro_${scheme}"
  if $DRY_RUN; then
    echo "[DRY RUN] sbatch -J $job --export=ALL,REPO_DIR=${REPO_DIR},SCHEME=${scheme} $SLURM"
  else
    jid=$(sbatch -J "$job" \
      --export=ALL,REPO_DIR="${REPO_DIR}",SCHEME="${scheme}" "$SLURM" | awk '{print $NF}')
    echo "  → ${scheme}  Job ID: $jid"
  fi
done
echo "Submitted ${#SCHEMES[@]} job(s). squeue -u \$USER"
