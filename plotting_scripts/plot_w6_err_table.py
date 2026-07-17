"""
W6 (Williamson 6) summary tables: error, wallclock, and KSP iterations vs dt,
for each scheme, with a fitted convergence-order slope at the bottom of each table.

Reads timing/cost data from results_time_vs_error_*.csv files, and computes
L2 errors against a reference solution by loading the corresponding chkpt.h5
checkpoint for each (scheme, dt[, M, K, qdelta_imp]) run.

Usage:
    python plot_w6_summary.py --base /projects/u35z/w6_wallclock_err \
        --ref /projects/u35z/parallel_dc_test_cases/test_cases/rk4/shallow_water/results/williamson6_dt1_C128_RK4C128/chkpt.h5

Directory layout expected:
    <base>/<scheme_dir>/results_time_vs_error_<scheme_dir>_C128.csv         (IMEX schemes)
    <base>/sdc/results_time_vs_error_sdc_C128_M{M}_K{K}_LU.csv              (SDC, one per (M,K))
    <base>/<scheme_dir>/results/williamson6_dt{dt_str}_C128_<scheme_dir>/chkpt.h5
    <base>/sdc/results/williamson6_dt{dt_str}_C128_sdc_M{M}_K{K}_LU/chkpt.h5

Output:
    One markdown table per scheme (or per (M,K) for SDC) printed to stdout,
    and written to <base>/w6_summary_tables.md
    Columns: dt, err_D, err_u, elapsed_s, ksp_its
    Footer row: fitted slope of log(err) vs log(dt), for err_D and err_u separately
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

NCELLS = 128

# Scheme directories that have a single CSV (no M/K split)
IMEX_SCHEME_DIRS = ["imex_ark3", "imex_ark4", "imex_ark5", "imex_ssp3"]


# -----------------------------------------
# dt string handling
# -----------------------------------------

def dt_to_str(dt):
    """Match the directory-naming convention: integer dt -> '480', non-integer -> '1p875'."""
    if float(dt).is_integer():
        return str(int(dt))
    s = ("%g" % dt).replace(".", "p")
    return s


# -----------------------------------------
# CSV parsing
# -----------------------------------------

def parse_result_line(line):
    """
    Parse a line of the form:
    scheme=SDC,dt_s=120.000000,...,M=3,k=5,qdelta_imp=LU,ksp_its=119100
    or the CSV header line (skipped).
    Returns a dict of key -> value (strings), or None if not a RESULT-style line.
    """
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
    """
    Load a results_time_vs_error_*.csv file. Each data row is comma-separated
    key=value pairs (not a standard CSV despite the extension/header).
    Returns a list of dicts, in file order.
    """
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
    """
    Keep only the last occurrence of each unique combination of key_fields.
    rows: list of dicts. key_fields: list of dict keys to form the unique key.
    """
    deduped = {}
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        deduped[key] = row  # later occurrences overwrite earlier ones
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
    """Returns (err_D, err_u) normalised L2 errors, or (None, None) on failure."""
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
# Slope fitting
# -----------------------------------------

def fit_slope(dts, errs):
    """Least-squares fit of log(err) vs log(dt). Returns slope, or None if <2 points."""
    valid = [(dt, e) for dt, e in zip(dts, errs) if e is not None and e > 0]
    if len(valid) < 2:
        return None
    dts_v, errs_v = zip(*valid)
    slope, _ = np.polyfit(np.log(dts_v), np.log(errs_v), 1)
    return slope


# -----------------------------------------
# Table building / printing
# -----------------------------------------

def make_table(label, entries, out_lines):
    """
    entries: list of dicts with keys dt, err_D, err_u, elapsed_s, ksp_its
    Appends a markdown table (with slope footer) to out_lines.
    """
    entries = sorted(entries, key=lambda r: r["dt"])

    out_lines.append(f"\n### {label}\n")
    out_lines.append("| dt (s) | err_D | err_u | elapsed_s | ksp_its |")
    out_lines.append("|---|---|---|---|---|")

    dts = [r["dt"] for r in entries]
    errs_D = [r["err_D"] for r in entries]
    errs_u = [r["err_u"] for r in entries]

    for r in entries:
        err_D_str = f"{r['err_D']:.4e}" if r["err_D"] is not None else "—"
        err_u_str = f"{r['err_u']:.4e}" if r["err_u"] is not None else "—"
        elapsed_str = f"{r['elapsed_s']:.1f}" if r["elapsed_s"] is not None else "—"
        ksp_str = str(r["ksp_its"]) if r["ksp_its"] is not None else "—"
        out_lines.append(
            f"| {r['dt']:g} | {err_D_str} | {err_u_str} | {elapsed_str} | {ksp_str} |"
        )

    slope_D = fit_slope(dts, errs_D)
    slope_u = fit_slope(dts, errs_u)
    slope_D_str = f"{slope_D:.2f}" if slope_D is not None else "—"
    slope_u_str = f"{slope_u:.2f}" if slope_u is not None else "—"
    out_lines.append(f"| **slope** | **{slope_D_str}** | **{slope_u_str}** | | |")

    # Also print to stdout
    print(f"\n=== {label} ===")
    print(f"{'dt':>8} {'err_D':>12} {'err_u':>12} {'elapsed_s':>12} {'ksp_its':>10}")
    for r in entries:
        err_D_str = f"{r['err_D']:.4e}" if r["err_D"] is not None else "—"
        err_u_str = f"{r['err_u']:.4e}" if r["err_u"] is not None else "—"
        elapsed_str = f"{r['elapsed_s']:.1f}" if r["elapsed_s"] is not None else "—"
        ksp_str = str(r["ksp_its"]) if r["ksp_its"] is not None else "—"
        print(f"{r['dt']:>8g} {err_D_str:>12} {err_u_str:>12} {elapsed_str:>12} {ksp_str:>10}")
    print(f"slope: err_D={slope_D_str}, err_u={slope_u_str}")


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
    args = parser.parse_args()
    base = args.base

    print(f"Loading reference solution: {args.ref}")
    D_true, u_true, _, t_true, step_true = load_chkpt(args.ref)
    print(f"  Reference: t={t_true}, step={step_true}")

    out_lines = ["# W6 Wallclock / Error / Cost Summary\n"]

    # --- IMEX schemes (single CSV each) ---
    for scheme_dir in IMEX_SCHEME_DIRS:
        csv_path = os.path.join(base, scheme_dir, f"results_time_vs_error_{scheme_dir}_C{NCELLS}.csv")
        rows = load_csv_results(csv_path)
        if not rows:
            print(f"\n  No data found for {scheme_dir} ({csv_path}), skipping.")
            continue
        rows = dedupe_last(rows, key_fields=["dt_s"])

        entries = []
        for row in rows:
            dt = float(row["dt_s"])
            dt_str = dt_to_str(dt)
            chkpt_path = imex_result_dir(base, scheme_dir, dt_str)
            print(f"  [{scheme_dir}] dt={dt}: checking {chkpt_path}")
            err_D, err_u = compute_errors(chkpt_path, D_true, u_true, t_true)
            entries.append({
                "dt": dt,
                "err_D": err_D,
                "err_u": err_u,
                "elapsed_s": float(row["elapsed_s"]) if "elapsed_s" in row else None,
                "ksp_its": int(row["ksp_its"]) if "ksp_its" in row else None,
            })

        make_table(scheme_dir, entries, out_lines)

    # --- SDC schemes (one CSV per (M,K), LU only) ---
    sdc_csv_glob = os.path.join(base, "sdc", "results_time_vs_error_sdc_C*_M*_K*_*.csv")
    sdc_csv_paths = sorted(glob.glob(sdc_csv_glob))
    if not sdc_csv_paths:
        print(f"\n  No SDC CSVs found matching {sdc_csv_glob}")

    for csv_path in sdc_csv_paths:
        fname = os.path.basename(csv_path)
        m = re.search(r"_M(\d+)_K(\d+)_([A-Za-z]+)\.csv$", fname)
        if not m:
            print(f"  WARNING: could not parse M/K/qdelta from filename: {fname}, skipping.")
            continue
        M, K, qdelta_imp = m.group(1), m.group(2), m.group(3)

        rows = load_csv_results(csv_path)
        if not rows:
            continue
        rows = dedupe_last(rows, key_fields=["dt_s", "M", "k", "qdelta_imp"])

        entries = []
        for row in rows:
            dt = float(row["dt_s"])
            dt_str = dt_to_str(dt)
            chkpt_path = sdc_result_dir(base, dt_str, M, K, qdelta_imp)
            print(f"  [sdc M{M}_K{K}_{qdelta_imp}] dt={dt}: checking {chkpt_path}")
            err_D, err_u = compute_errors(chkpt_path, D_true, u_true, t_true)
            entries.append({
                "dt": dt,
                "err_D": err_D,
                "err_u": err_u,
                "elapsed_s": float(row["elapsed_s"]) if "elapsed_s" in row else None,
                "ksp_its": int(row["ksp_its"]) if "ksp_its" in row else None,
            })

        make_table(f"SDC M={M} K={K} qdelta_imp={qdelta_imp}", entries, out_lines)

    out_path = os.path.join(base, "w6_summary_tables.md")
    with open(out_path, "w") as f:
        f.write("\n".join(out_lines))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
