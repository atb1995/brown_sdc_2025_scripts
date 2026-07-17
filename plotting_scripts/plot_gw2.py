"""
SK (Skamarock-Klemp) nonhydrostatic gravity wave: wallclock-vs-error Pareto plot.

Computes L2 errors (u, rho, theta) against a reference solution, pairs them
with wallclock time from results_time_vs_error_*.csv files, and produces
log-log scatter plots (error vs wallclock) with each point annotated by its
total KSP iteration count.

Restricted to the 900x30 resolution and dt <= 10s only.

Result directory dt-string formatting on disk is inconsistent (e.g. "dt5" vs
"dt5p0", "dt40" vs "dt40p0"), so result directories are located by globbing
on the numeric dt value rather than reconstructing the string.

Usage:
    python plot_gw_pareto.py --base /projects/u35z/gw_wallclock_err \
        --ref /projects/u35z/gw_wallclock_err/results/sk_nonhydrostatic_0.33km_30L_dt0.1/chkpt.h5 \
        --sdc_mk 3,3 4,3 5,3

    --sdc_mk accepts one or more M,K pairs (comma-separated). If omitted, all
    SDC (M,K) combinations found on disk are included.

Directory layout expected:
    <base>/<scheme_dir>/results_time_vs_error_<scheme_dir>_900x30.csv        (IMEX schemes)
    <base>/sdc/results_time_vs_error_sdc_900x30_M{M}_K{K}_LU.csv             (SDC, one per (M,K))
    <base>/<scheme_dir>/results/sk_nonhydrostatic_dt*_900x30_<scheme_dir>/chkpt.h5
    <base>/sdc/results/sk_nonhydrostatic_dt*_900x30_sdc_M{M}_K{K}_LU/chkpt.h5
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt

RESOLUTION = "900x30"
MAX_DT = 10.0  # only dt <= this value is included

IMEX_SCHEME_DIRS = ["imex_ark3", "imex_ark4", "imex_ssp3"]

LABELS = {
    "imex_ark3": "IMEX ARK3",
    "imex_ark4": "IMEX ARK4",
    "imex_ssp3": "IMEX SSP3",
}

COLS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h']

FIELDS = ["theta"]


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


def fit_slope(dts, errs):
    """Least-squares fit of log(err) vs log(dt). Returns slope, or None if <2 points."""
    valid = [(dt, e) for dt, e in zip(dts, errs) if e is not None and e > 0]
    if len(valid) < 2:
        return None
    dts_v, errs_v = zip(*valid)
    slope, _ = np.polyfit(np.log(dts_v), np.log(errs_v), 1)
    return slope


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
        mesh = f.load_mesh("firedrake_default_extruded")
        funcs = {}
        for name in FIELDS:
            funcs[name] = f.load_function(mesh, name)
        t = f.get_attr("/", "time")
        step = f.get_attr("/", "step")
    return funcs, mesh, t, step


def compute_errors(chkpt_path, true_funcs, t_true):
    """Returns dict {field: rel_err} or None on failure."""
    from firedrake import Function, errornorm, norm

    if not os.path.exists(chkpt_path):
        print(f"  WARNING: checkpoint not found, skipping: {chkpt_path}")
        return None
    try:
        funcs, mesh, t, step = load_chkpt(chkpt_path)
        if t_true is not None and abs(t - t_true) > 1e-6 * abs(t_true):
            print(f"  WARNING: t={t} does not match reference t={t_true}, skipping: {chkpt_path}")
            return None
        errs = {}
        for name in FIELDS:
            ref = Function(funcs[name].function_space())
            if funcs[name].function_space() == true_funcs[name].function_space():
                ref.assign(true_funcs[name])
            else:
                ref.interpolate(true_funcs[name])
            errs[name] = errornorm(ref, funcs[name], mesh=mesh) / norm(ref, mesh=mesh)
        return errs
    except Exception as e:
        print(f"  WARNING: failed to process {chkpt_path}: {e}")
        return None


# -----------------------------------------
# Result directory location (glob-based, dt-string-agnostic)
# -----------------------------------------

def find_result_dir(base, scheme_dir, dt, suffix=""):
    """
    Find the result directory matching this scheme/dt, regardless of how the
    dt string was formatted on disk (e.g. 'dt5' vs 'dt5p0').
    suffix: extra string to require in the dirname, e.g. '_M3_K3_LU' for SDC.
    """
    results_root = os.path.join(base, scheme_dir, "results")
    pattern = os.path.join(results_root, f"sk_nonhydrostatic_dt*_{RESOLUTION}_{scheme_dir}{suffix}")
    candidates = glob.glob(pattern)

    for cand in candidates:
        name = os.path.basename(cand)
        m = re.search(r"_dt([0-9p]+)_", name)
        if not m:
            continue
        dt_str = m.group(1)
        try:
            dt_val = float(dt_str.replace("p", "."))
        except ValueError:
            continue
        if abs(dt_val - dt) < 1e-9:
            return os.path.join(cand, "chkpt.h5")
    return None


# -----------------------------------------
# Data collection
# -----------------------------------------

def collect_imex_series(base, scheme_dir, true_funcs, t_true):
    csv_path = os.path.join(base, scheme_dir, f"results_time_vs_error_paper_{scheme_dir}_{RESOLUTION}.csv")
    rows = load_csv_results(csv_path)
    if not rows:
        print(f"  No data for {scheme_dir} ({csv_path})")
        return []
    rows = dedupe_last(rows, key_fields=["dt_s"])

    points = []
    for row in rows:
        dt = float(row["dt_s"])
        if dt > MAX_DT:
            continue
        chkpt_path = find_result_dir(base, scheme_dir, dt)
        if chkpt_path is None:
            print(f"  WARNING: no result dir found for {scheme_dir} dt={dt}")
            continue
        print(f"  [{scheme_dir}] dt={dt}: checking {chkpt_path}")
        errs = compute_errors(chkpt_path, true_funcs, t_true)
        if errs is None:
            continue
        point = {
            "dt": dt,
            "elapsed_s": float(row["elapsed_s"]),
            "ksp_its": int(row["ksp_its"]) if "ksp_its" in row else None,
        }
        point.update(errs)
        points.append(point)
    return points


def collect_sdc_series(base, true_funcs, t_true, sdc_mk_filter=None):
    """
    sdc_mk_filter: set of (M, K) int tuples to include, or None for all.
    """
    sdc_csv_glob = os.path.join(base, "sdc", f"results_time_vs_error_sdc_paper_{RESOLUTION}_M*_K*_*.csv")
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
        suffix = f"_M{M}_K{K}_{qdelta_imp}"

        rows = load_csv_results(csv_path)
        if not rows:
            continue
        rows = dedupe_last(rows, key_fields=["dt_s", "M", "k", "qdelta_imp"])

        points = []
        for row in rows:
            dt = float(row["dt_s"])
            if dt > MAX_DT:
                continue
            chkpt_path = find_result_dir(base, "sdc", dt, suffix=suffix)
            if chkpt_path is None:
                print(f"  WARNING: no result dir found for {label} dt={dt}")
                continue
            print(f"  [{label}] dt={dt}: checking {chkpt_path}")
            errs = compute_errors(chkpt_path, true_funcs, t_true)
            if errs is None:
                continue
            point = {
                "dt": dt,
                "elapsed_s": float(row["elapsed_s"]),
                "ksp_its": int(row["ksp_its"]) if "ksp_its" in row else None,
            }
            point.update(errs)
            points.append(point)
        if points:
            series[label] = points

    return series


# -----------------------------------------
# Plotting
# -----------------------------------------

def make_pareto_plot(all_series, field, ylabel, outpath, title):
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
            # Label style matches plot_w6_pareto.py: KSP its + dt together.
            # NOTE: dt uses ':g' formatting (not int()) so fractional dt
            # values (e.g. 0.625) render correctly instead of truncating to 0.
            ksp_label = f"{p['ksp_its']:,}, {p['dt']:g}s" if p["ksp_its"] is not None else f"{p['dt']:g}s"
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


def make_table(label, points, out_lines):
    """
    points: list of dicts with keys dt, theta, elapsed_s, ksp_its
    Appends a markdown table (with slope footer) to out_lines.
    """
    points = sorted(points, key=lambda r: r["dt"])

    out_lines.append(f"\n### {label}\n")
    out_lines.append("| dt (s) | err_theta | elapsed_s | ksp_its |")
    out_lines.append("|---|---|---|---|")

    dts = [r["dt"] for r in points]
    errs = [r["theta"] for r in points]

    for r in points:
        err_str = f"{r['theta']:.4e}" if r["theta"] is not None else "—"
        elapsed_str = f"{r['elapsed_s']:.1f}" if r["elapsed_s"] is not None else "—"
        ksp_str = f"{r['ksp_its']:,}" if r["ksp_its"] is not None else "—"
        out_lines.append(f"| {r['dt']:g} | {err_str} | {elapsed_str} | {ksp_str} |")

    slope = fit_slope(dts, errs)
    slope_str = f"{slope:.2f}" if slope is not None else "—"
    out_lines.append(f"| **slope** | **{slope_str}** | | |")


# -----------------------------------------
# Main
# -----------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/projects/u35z/gw_wallclock_err",
                         help="Path to gw_wallclock_err directory")
    parser.add_argument("--ref",
                         default="/projects/u35z/gw_wallclock_err/results/"
                                 "sk_nonhydrostatic_0.33km_30L_dt0.1/chkpt.h5",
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
    true_funcs, _, t_true, step_true = load_chkpt(args.ref)
    print(f"  Reference: t={t_true}, step={step_true}")
    print(f"  Resolution: {RESOLUTION}, dt <= {MAX_DT}s only\n")

    all_series = {}

    for scheme_dir in IMEX_SCHEME_DIRS:
        label = LABELS.get(scheme_dir, scheme_dir)
        points = collect_imex_series(base, scheme_dir, true_funcs, t_true)
        if points:
            all_series[label] = points

    sdc_series = collect_sdc_series(base, true_funcs, t_true, sdc_mk_filter=sdc_mk_filter)
    all_series.update(sdc_series)

    print(f"\n=== Fitted convergence slopes (log err vs log dt) ===")
    out_lines = [f"# SK Gravity Wave ({RESOLUTION}, dt<={MAX_DT:g}s) Summary\n"]
    for label, points in all_series.items():
        if not points:
            continue
        points_sorted = sorted(points, key=lambda p: p["dt"])
        dts = [p["dt"] for p in points_sorted]
        for field in FIELDS:
            errs = [p[field] for p in points_sorted]
            slope = fit_slope(dts, errs)
            slope_str = f"{slope:.2f}" if slope is not None else "—"
            n_pts = sum(1 for e in errs if e is not None)
            print(f"  {label:<28} {field:<8} n={n_pts}  slope={slope_str}")
            print(f"    pts: {list(zip(dts, [f'{e:.3e}' if e is not None else None for e in errs]))}")

        make_table(label, points, out_lines)

    table_path = os.path.join(base, "gw_summary_table.md")
    with open(table_path, "w") as f:
        f.write("\n".join(out_lines))
    print(f"\nSaved table: {table_path}")

    for field in FIELDS:
        make_pareto_plot(
            all_series, field,
            ylabel=r'$\|\theta_{\Delta t} - \theta_\mathrm{true}\|_{L^2} / \|\theta_\mathrm{true}\|_{L^2}$',
            outpath=os.path.join(base, f"gw_pareto_{field}.png"),
            title=f"SK Gravity Wave ({RESOLUTION}, dt<={MAX_DT:g}s): Wallclock vs Error ({field}), labels = total KSP its"
        )


if __name__ == "__main__":
    main()
