#!/usr/bin/env bash
# submit_w1.sh — Williamson-1 convergence, one job per (dt, s, scheme) → Isambard 3
# IMP=1 → implicit (IMP), IMP=0 → explicit (EXP)
# Usage: ./submit_w1.sh [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="$SCRIPT_DIR/run/w1_conv.slurm"
LOG_DIR="$SCRIPT_DIR/logs"

DRY_RUN=false
for arg in "$@"; do
    case $arg in
        --dry-run) DRY_RUN=true ;;
        *) echo "Unknown argument: $arg"; exit 1 ;;
    esac
done

mkdir -p "$LOG_DIR"

DTS=(2400 1800 1200 900)
SS=(0 1 2)
IMPS=(1 0)   # 1=IMP, 0=EXP

echo "FWSW Williamson-1 — $(date)"
n=0
for imp in "${IMPS[@]}"; do
    [ "$imp" -eq 1 ] && tag=IMP || tag=EXP
    for dt in "${DTS[@]}"; do
        for s in "${SS[@]}"; do
            job="fwsw_w1_${tag}_dt${dt}_s${s}"
            out="$LOG_DIR/${job}_%j.out"
            err="$LOG_DIR/${job}_%j.err"
            if $DRY_RUN; then
                echo "[DRY RUN] sbatch -J $job --export=ALL,REPO_DIR=${REPO_DIR},DT=${dt},S=${s},IMP=${imp} $SLURM"
            else
                jid=$(sbatch -J "$job" -o "$out" -e "$err" \
                             --export=ALL,REPO_DIR="${REPO_DIR}",DT="${dt}",S="${s}",IMP="${imp}" "$SLURM" | awk '{print $NF}')
                echo "  → ${tag} dt=${dt} s=${s}  Job ID: $jid"
            fi
            n=$((n+1))
        done
    done
done
echo "Submitted $n jobs. squeue -u \$USER"
