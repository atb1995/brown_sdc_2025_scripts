#!/usr/bin/env bash
# submit_baro.sh — Dry baroclinic channel, one job per scheme → Isambard 3
# SCHEME ∈ {sdc, ark4}; matched mesh/dt/tmax/output for the eyeball comparison.
# All run settings (nx, ny, nlayers, dt, tmax, M, k, qdelta_imp, ...) live in
# the "User configuration" block of fig4_dry_baroclinic.slurm.
#
# Usage: ./submit_baro.sh [--dry-run] [--sdc] [--ark4]
#   no scheme flags → submit both
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLURM="$SCRIPT_DIR/fig4_dry_baroclinic.slurm"
LOG_DIR="$SCRIPT_DIR/logs"

DRY_RUN=false
RUN_SDC=false
RUN_ARK4=false
for arg in "$@"; do
  case $arg in
    --dry-run) DRY_RUN=true ;;
    --sdc)     RUN_SDC=true ;;
    --ark4)    RUN_ARK4=true ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

if ! $RUN_SDC && ! $RUN_ARK4; then
  RUN_SDC=true
  RUN_ARK4=true
fi

mkdir -p "$LOG_DIR"

SCHEMES=()
$RUN_SDC  && SCHEMES+=(sdc)
$RUN_ARK4 && SCHEMES+=(ark4)

echo "FWSW dry baroclinic — $(date)"
for scheme in "${SCHEMES[@]}"; do
  job="fwsw_baro_${scheme}"
  if $DRY_RUN; then
    echo "[DRY RUN] sbatch -J $job --export=ALL,SCHEME=${scheme} $SLURM"
  else
    jid=$(sbatch -J "$job" \
      --export=ALL,SCHEME="${scheme}" "$SLURM" | awk '{print $NF}')
    echo "  → ${scheme}  Job ID: $jid"
  fi
done
echo "Submitted ${#SCHEMES[@]} job(s). squeue -u \$USER"
