"""
W6 (Williamson 6) wallclock-vs-error Pareto plot, all schemes overlaid.

Computes L2 errors against a reference solution (loaded from a chkpt.h5),
pairs them with wallclock time from results_time_vs_error_*.csv files,
and produces a single log-log scatter plot (error vs wallclock) with each
point annotated by its total KSP iteration count.

dt=480s is excluded throughout (near-unstable, not representative).

Usage:
    python plot_w6_pareto.py --base /projects/u35z/w6_wallclock_err \
        --ref /projects/u35z/parallel_dc_test_cases/test_cases/rk4/shallow_water/results/williamson6_dt1_C128_RK4C128/chkpt.h5 \
        --sdc_mk 3,3 4,3 5,3

    --sdc_mk accepts one or more M,K pairs (comma-separated). If omitted, all
    SDC (M,K) combinations found on disk are included.

Directory layout expected:
    <base>/<scheme_dir>/results_time_vs_error_<scheme_dir>_C128.csv         (IMEX schemes)
    <base>/sdc/results_time_vs_error_sdc_C128_M{M}_K{K}_LU.csv              (SDC, one per (M,K))
    <base>/<scheme_dir>/results/williamson6_dt{dt_str}_C128_<scheme_dir>/chkpt.h5
    <base>/sdc/results/williamson6_dt{dt_str}_C128_sdc_M{M}_K{K}_LU/chkpt.h5
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt

NCELLS = 128
EXCLUDE_DTS = {480.0}  # near-unstable, excluded from all plots/tables

IMEX_SCHEME_DIRS = ["imex_ark3", "imex_ark4", "imex_ssp3"]

LABELS = {
    "imex_ark3": "IMEX ARK3",
    "imex_ark4": "IMEX ARK4",
    "imex_ssp3": "IMEX SSP3",

}

COLS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']


# -----------------------------------------
# --sdc_mk argument parsing
# -----------------------------------------

def parse_sdc_mk_arg(mk_strings):
    """
    Parse a list of 'M,K' strings into a set of (M, K) int tuples.
    Returns None if mk_strings is empty/None (meaning: include all).
    """
    if not mk_strings:
        return None
    pairs = set()
    for s in mk_strings:
        parts = s.split(",")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"--sdc_mk values must be M,K pairs (e.g. '3,3'). Got: '{s}'"
            )
        try:
            pairs.add((int(parts[0]), int(parts[1])))
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"--sdc_mk M and K must be integers. Got: '{s}'"
            )
    return pairs


# -----------------------------------------
# dt string handling
# -----------------------------------------

def dt_to_str(dt):
    if float(dt).is_integer():
        return str(int(dt))
    return ("%g" % dt).replace(".", "p")


# -----------------------------------------
# CSV parsing (key=value comma-separated lines)
# -----------------------------------------

def parse_result_line(line):
    line = line.strip()
    if not line or "=" not in line:
        return None
    fields = {}
    for part in line.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        fields[k.strip()] = v.strip()
    if "dt_s" not in fields:
        return None
    return fields


def load_csv_results(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r") as f:
        for line in f:
            parsed = parse_result_line(line)
            if parsed is not None:
                rows.append(parsed)
    return rows


def dedupe_last(rows, key_fields):
    deduped = {}
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        deduped[key] = row
    return list(deduped.values())


# -----------------------------------------
# Checkpoint loading / error computation
# -----------------------------------------

def load_chkpt(path):
    from firedrake import CheckpointFile
    with CheckpointFile(path, 'r') as f:
        mesh = f.load_mesh("firedrake_default")
        D = f.load_function(mesh, "D")
        u = f.load_function(mesh, "u")
        t = f.get_attr("/", "time")
        step = f.get_attr("/", "step")
    return D, u, mesh, t, step


def compute_errors(chkpt_path, D_true, u_true, t_true):
    from firedrake import Function, errornorm, norm

    if not os.path.exists(chkpt_path):
        print(f"  WARNING: checkpoint not found, skipping: {chkpt_path}")
        return None, None
    try:
        D, u, mesh, t, step = load_chkpt(chkpt_path)
        if t_true is not None and abs(t - t_true) > 1e-6 * abs(t_true):
            print(f"  WARNING: t={t} does not match reference t={t_true}, skipping: {chkpt_path}")
            return None, None
        D_ref = Function(D.function_space()).interpolate(D_true)
        u_ref = Function(u.function_space())
        u_ref.dat.data[:] = u_true.dat.data[:]
        err_D = errornorm(D_ref, D, mesh=mesh) / norm(D_ref, mesh=mesh)
        err_u = errornorm(u_ref, u, mesh=mesh) / norm(u_ref, mesh=mesh)
        return err_D, err_u
    except Exception as e:
        print(f"  WARNING: failed to process {chkpt_path}: {e}")
        return None, None


# -----------------------------------------
# Result directory naming
# -----------------------------------------

def imex_result_dir(base, scheme_dir, dt_str):
    return os.path.join(
        base, scheme_dir, "results",
        f"williamson6_dt{dt_str}_C{NCELLS}_{scheme_dir}", "chkpt.h5"
    )


def sdc_result_dir(base, dt_str, M, K, qdelta_imp):
    return os.path.join(
        base, "sdc", "results",
        f"williamson6_dt{dt_str}_C{NCELLS}_sdc_M{M}_K{K}_{qdelta_imp}", "chkpt.h5"
    )


# -----------------------------------------
# Data collection: one series per scheme (or per SDC (M,K))
# -----------------------------------------

def collect_imex_series(base, scheme_dir, D_true, u_true, t_true):
    csv_path = os.path.join(base, scheme_dir, f"results_time_vs_error_new2_{scheme_dir}_C{NCELLS}.csv")
    rows = load_csv_results(csv_path)
    if not rows:
        print(f"  No data for {scheme_dir} ({csv_path})")
        return []
    rows = dedupe_last(rows, key_fields=["dt_s"])

    points = []
    for row in rows:
        dt = float(row["dt_s"])
        if dt in EXCLUDE_DTS:
            continue
        dt_str = dt_to_str(dt)
        chkpt_path = imex_result_dir(base, scheme_dir, dt_str)
        print(f"  [{scheme_dir}] dt={dt}: checking {chkpt_path}")
        err_D, err_u = compute_errors(chkpt_path, D_true, u_true, t_true)
        if err_D is None:
            continue
        points.append({
            "dt": dt,
            "err_D": err_D,
            "err_u": err_u,
            "elapsed_s": float(row["elapsed_s"]),
            "ksp_its": int(row["ksp_its"]) if "ksp_its" in row else None,
        })
    return points


def collect_sdc_series(base, D_true, u_true, t_true, sdc_mk_filter=None):
    """
    Returns dict {label: points} for each (M,K) SDC variant found.
    sdc_mk_filter: set of (M, K) int tuples to include, or None for all.
    """
    sdc_csv_glob = os.path.join(base, "sdc", "results_time_vs_error_sdc_new2_C*_M*_K*_*.csv")
    sdc_csv_paths = sorted(glob.glob(sdc_csv_glob))
    series = {}

    for csv_path in sdc_csv_paths:
        fname = os.path.basename(csv_path)
        m = re.search(r"_M(\d+)_K(\d+)_([A-Za-z]+)\.csv$", fname)
        if not m:
            print(f"  WARNING: could not parse M/K/qdelta from filename: {fname}, skipping.")
            continue
        M, K, qdelta_imp = int(m.group(1)), int(m.group(2)), m.group(3)

        if sdc_mk_filter is not None and (M, K) not in sdc_mk_filter:
            print(f"  Skipping SDC M={M} K={K} ({qdelta_imp}): not in --sdc_mk filter")
            continue

        label = f"SDC M={M} K={K} ({qdelta_imp})"

        rows = load_csv_results(csv_path)
        if not rows:
            continue
        rows = dedupe_last(rows, key_fields=["dt_s", "M", "k", "qdelta_imp"])

        points = []
        for row in rows:
            dt = float(row["dt_s"])
            if dt in EXCLUDE_DTS:
                continue
            dt_str = dt_to_str(dt)
            chkpt_path = sdc_result_dir(base, dt_str, M, K, qdelta_imp)
            print(f"  [{label}] dt={dt}: checking {chkpt_path}")
            err_D, err_u = compute_errors(chkpt_path, D_true, u_true, t_true)
            if err_D is None:
                continue
            points.append({
                "dt": dt,
                "err_D": err_D,
                "err_u": err_u,
                "elapsed_s": float(row["elapsed_s"]),
                "ksp_its": int(row["ksp_its"]) if "ksp_its" in row else None,
            })
        if points:
            series[label] = points

    return series


# -----------------------------------------
# Plotting
# -----------------------------------------

def make_pareto_plot(all_series, field, ylabel, outpath, title):
    """
    all_series: dict {label: list of point-dicts}
    field: "err_D" or "err_u"
    """
    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=200)

    for i, (label, points) in enumerate(all_series.items()):
        if not points:
            continue
        points = sorted(points, key=lambda p: p["elapsed_s"])
        x = [p["elapsed_s"] for p in points]
        y = [p[field] for p in points]

        col = COLS[i % len(COLS)]
        mrk = MARKERS[i % len(MARKERS)]
        ls = '--' if label.startswith("IMEX") else '-'

        ax.loglog(x, y, color=col, marker=mrk, linestyle=ls,
                  linewidth=1.5, markersize=7, label=label, alpha=0.85)

        for p in points:
            ksp_label = f"{p['ksp_its']:,}, {int(p['dt'])}s" if p["ksp_its"] is not None else f"{int(p['dt'])}s"
            ax.annotate(
                ksp_label,
                xy=(p["elapsed_s"], p[field]),
                xytext=(5, 5), textcoords='offset points',
                fontsize=6.5, color=col, alpha=0.9
            )

    ax.set_xlabel('Wallclock time (s)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=12)
    ax.grid(False)
    ax.legend(loc='best', fontsize=8, framealpha=0.9, ncol=2)

    plt.tight_layout()
    plt.savefig(outpath, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()


# -----------------------------------------
# Main
# -----------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/projects/u35z/w6_wallclock_err",
                         help="Path to w6_wallclock_err directory")
    parser.add_argument("--ref",
                         default="/projects/u35z/parallel_dc_test_cases/test_cases/rk4/"
                                 "shallow_water/results/williamson6_dt1_C128_RK4C128/chkpt.h5",
                         help="Path to reference solution chkpt.h5")
    parser.add_argument("--sdc_mk", nargs="*", metavar="M,K",
                         help="SDC (M,K) pairs to include, e.g. --sdc_mk 3,3 4,3 5,3. "
                              "If omitted, all SDC combinations found on disk are included.")
    args = parser.parse_args()
    base = args.base

    sdc_mk_filter = parse_sdc_mk_arg(args.sdc_mk)
    if sdc_mk_filter is not None:
        print(f"SDC filter: including only M,K in {sorted(sdc_mk_filter)}")
    else:
        print("SDC filter: all (M,K) combinations included")

    print(f"Loading reference solution: {args.ref}")
    D_true, u_true, _, t_true, step_true = load_chkpt(args.ref)
    print(f"  Reference: t={t_true}, step={step_true}")
    print(f"  Excluding dt in {EXCLUDE_DTS} from all series (near-unstable)\n")

    all_series = {}

    for scheme_dir in IMEX_SCHEME_DIRS:
        label = LABELS.get(scheme_dir, scheme_dir)
        points = collect_imex_series(base, scheme_dir, D_true, u_true, t_true)
        if points:
            all_series[label] = points

    sdc_series = collect_sdc_series(base, D_true, u_true, t_true, sdc_mk_filter=sdc_mk_filter)
    all_series.update(sdc_series)

    make_pareto_plot(
        all_series, "err_D",
        ylabel=r'$\|D_{\Delta t} - D_\mathrm{true}\|_{L^2} / \|D_\mathrm{true}\|_{L^2}$',
        outpath=os.path.join(base, "w6_pareto_D_paper.png"),
        title="W6: Wallclock vs Error (D), labels = total KSP its"
    )
    make_pareto_plot(
        all_series, "err_u",
        ylabel=r'$\|u_{\Delta t} - u_\mathrm{true}\|_{L^2} / \|u_\mathrm{true}\|_{L^2}$',
        outpath=os.path.join(base, "w6_pareto_u.png"),
        title="W6: Wallclock vs Error (u), labels = total KSP its"
    )


if __name__ == "__main__":
    main()
