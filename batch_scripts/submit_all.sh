#!/usr/bin/env bash
# submit_all.sh — Submit the FWSW paper suite to Isambard 3
#
# Usage:
#   ./submit_all.sh [--dry-run] [--w1] [--gw] [--gw-ref] [--moist] [--baro]
#
#   With no flags, all jobs are submitted.
#   With flags, only the selected groups are submitted.
#
# Examples:
#   ./submit_all.sh --dry-run --gw       # dry run of GW jobs only
#   ./submit_all.sh --gw-ref             # submit only GW reference solutions
#   ./submit_all.sh --w1 --baro          # submit W1 and baroclinic only
#   ./submit_all.sh                      # submit everything
# -----------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLURM_DIR="$SCRIPT_DIR"
LOG_DIR="$SCRIPT_DIR/logs"

DRY_RUN=false
RUN_W1=false
RUN_GW=false
RUN_GW_REF=false
RUN_MOIST=false
RUN_BARO=false

for arg in "$@"; do
    case $arg in
        --dry-run) DRY_RUN=true ;;
        --w1)      RUN_W1=true ;;
        --gw)      RUN_GW=true ;;
        --gw-ref)  RUN_GW_REF=true ;;
        --moist)   RUN_MOIST=true ;;
        --baro)    RUN_BARO=true ;;
        *) echo "Unknown argument: $arg"; exit 1 ;;
    esac
done

# If no group flags given, run everything
if ! $RUN_W1 && ! $RUN_GW && ! $RUN_GW_REF && ! $RUN_MOIST && ! $RUN_BARO; then
    RUN_W1=true
    RUN_GW=true
    RUN_GW_REF=true
    RUN_MOIST=true
    RUN_BARO=true
fi

if $DRY_RUN; then
    echo "=== DRY RUN — no jobs will be submitted ==="
fi

mkdir -p "$LOG_DIR"

FAKE_ID=10000000
submit() {
    local script="$1"
    if $DRY_RUN; then
        echo "[DRY RUN] sbatch $script"
        echo "Submitted batch job $((FAKE_ID++))"
    else
        sbatch "$script"
    fi
}

get_job_id() {
    echo "$1" | awk '{print $NF}'
}

echo "============================================"
echo " FWSW 2025 paper — batch submission"
echo " $(date)"
echo " Groups: w1=$RUN_W1  gw=$RUN_GW  gw-ref=$RUN_GW_REF  moist=$RUN_MOIST  baro=$RUN_BARO"
echo "============================================"

# ── W1: Williamson-1 ─────────────────────────────────────────────────────────
if $RUN_W1; then
    echo ""
    echo "── Williamson-1 ──────────────────────────────"
    echo "Submitting W1 true solution..."
    out=$(submit "$SLURM_DIR/w1_true.slurm")
    echo "  → Job ID: $(get_job_id "$out")"

    for dt in 2400 1800 1200 900; do
        for s in 0 1 2; do
            if $DRY_RUN; then
                echo "  [DRY RUN] sbatch --export=ALL,DT=${dt},S=${s} $SLURM_DIR/w1_conv.slurm"
            else
                out=$(sbatch --export=ALL,DT="${dt}",S="${s}" "$SLURM_DIR/w1_conv.slurm")
                echo "  → dt=${dt} s=${s} Job ID: $(get_job_id "$out")"
            fi
        done
    done
fi

# ── GW ref: Gravity wave reference solutions only ────────────────────────────
if $RUN_GW_REF; then
    echo ""
    echo "── Gravity wave reference solutions ──────────"
    for order in 1 3 5; do
        out=$(submit "$SLURM_DIR/fig2_gw_ref_o${order}.slurm")
        echo "  → ref o${order} Job ID: $(get_job_id "$out")"
    done
fi

# ── GW: Gravity wave convergence (full) ──────────────────────────────────────
if $RUN_GW; then
    echo ""
    echo "── Gravity wave (full) ───────────────────────"
    echo "Submitting GW example solution..."
    out=$(submit "$SLURM_DIR/fig2_gw_example.slurm")
    echo "  → Job ID: $(get_job_id "$out")"

    for order in 1 3 5; do
        out=$(submit "$SLURM_DIR/fig2_gw_ref_o${order}.slurm")
        echo "  → ref o${order} Job ID: $(get_job_id "$out")"
    done

    for order in 1 3 5; do
        out=$(submit "$SLURM_DIR/fig2_gw_conv_o${order}.slurm")
        echo "  → conv o${order} Job ID: $(get_job_id "$out")"
    done
fi

# ── Moist: Moist baroclinic front ────────────────────────────────────────────
if $RUN_MOIST; then
    echo ""
    echo "── Moist baroclinic front ────────────────────"
    out=$(submit "$SLURM_DIR/fig3_moist_bf.slurm")
    echo "  → Job ID: $(get_job_id "$out")"
fi

# ── Baro: Dry baroclinic channel ─────────────────────────────────────────────
if $RUN_BARO; then
    echo ""
    echo "── Dry baroclinic channel ────────────────────"
    out=$(submit "$SLURM_DIR/fig4_dry_baroclinic.slurm")
    echo "  → Job ID: $(get_job_id "$out")"
fi

echo ""
echo "============================================"
echo " Done. Monitor with: squeue -u \$USER"
echo "============================================"
