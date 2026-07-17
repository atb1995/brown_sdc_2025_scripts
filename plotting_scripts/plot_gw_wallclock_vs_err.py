"""
plot_gw_wallclock_vs_error.py

Plots wallclock time vs theta error and convergence for the SK gravity wave
test case, using the new gw_wallclock_err run structure.

True solution: rk4 at dt=0.1, from the old paper results directory.
Wallclock data: read from per-scheme CSVs in /lfs1i3/projects/u35z/gw_wallclock_err/
Checkpoint data: /lfs1i3/projects/u35z/gw_wallclock_err/{scheme}/results/{dirname}/chkpt.h5
"""

from firedrake import *
import matplotlib.pyplot as plt
import numpy as np
import os
import csv

# -----------------------------------------
# Configuration
# -----------------------------------------

OLD_BASE  = "/projects/u35z/parallel_dc_test_cases/test_cases"
NEW_BASE  = "/lfs1i3/projects/u35z/gw_wallclock_err"

# True solution (unchanged from old script)
TRUE_CHKPT = os.path.join(
    OLD_BASE, "rk4", "compressible_euler", "results",
    "sk_nonhydrostatic_1km_20L_dt0.1", "chkpt.h5"
)

NCOLUMNS = 300
NLAYERS  = 20

IMEX_SCHEMES = ["imex_ssp3", "imex_ars443", "imex_ark4"]
DTS          = [12.0, 6.0, 3.0, 1.5, 0.75, 0.5]

SDC_CONFIGS = [
    (2, 2, "BE"), (2, 2, "LU"),
    (2, 3, "BE"), (2, 3, "LU"),
    (3, 4, "BE"), (3, 4, "LU"),
    (3, 5, "BE"), (3, 5, "LU"),
    (4, 6, "BE"), (4, 6, "LU"),
]

SDC_CONFIGS = [
    (2, 2, "LU"),
    (2, 3, "LU"),
    (3, 4, "LU"),
    (3, 5, "LU"),
]


COLS  = ['r', 'b', 'g', 'm', 'c', 'orange', 'k', 'purple', 'brown', 'pink',
         'gray', 'olive', 'teal', 'navy', 'coral', 'lime', 'indigo', 'gold',
         'salmon', 'darkgreen']
MARKS = ['o', '^', 'x', 's', 'd', '*', '+', 'v', 'P', 'X',
         'h', 'D', '1', '2', '3', '4', '8', 'p', 'H', '<']

# -----------------------------------------
# Path helpers
# -----------------------------------------

def dt_str(dt):
    """Convert float dt to path string, e.g. 0.5 -> '0p5', 12.0 -> '12p0'."""
    s = f"{dt:g}"
    if "." not in s:
        s = s + "p0"
    else:
        s = s.replace(".", "p")
    return s

def imex_chkpt(scheme, dt):
    dirname = f"sk_nonhydrostatic_dt{dt_str(dt)}_{NCOLUMNS}x{NLAYERS}_{scheme}"
    return os.path.join(NEW_BASE, scheme, "results", dirname, "chkpt.h5")

def imex_csv(scheme):
    return os.path.join(
        NEW_BASE, scheme,
        f"results_time_vs_error_{scheme}_{NCOLUMNS}x{NLAYERS}.csv"
    )

def sdc_chkpt(M, K, qdelta_imp, dt):
    dirname = f"sk_nonhydrostatic_dt{dt_str(dt)}_{NCOLUMNS}x{NLAYERS}_sdc_M{M}_K{K}_{qdelta_imp}"
    return os.path.join(NEW_BASE, "sdc", "results", dirname, "chkpt.h5")

def sdc_csv(M, K, qdelta_imp):
    return os.path.join(
        NEW_BASE, "sdc",
        f"results_time_vs_error_sdc_{NCOLUMNS}x{NLAYERS}_M{M}_K{K}_{qdelta_imp}.csv"
    )

# -----------------------------------------
# Load true solution
# -----------------------------------------

def load_true_solution():
    print(f"Loading true solution from: {TRUE_CHKPT}")
    with CheckpointFile(TRUE_CHKPT, 'r') as f:
        mesh       = f.load_mesh("firedrake_default_extruded")
        theta_true = f.load_function(mesh, "theta")
        t          = f.get_attr("/", "time")
        step       = f.get_attr("/", "step")
    print(f"  t={t}, step={step}")
    return theta_true, float(t)

# -----------------------------------------
# Load wallclock times from CSV
# -----------------------------------------

def load_wallclock(csv_path):
    """Returns dict: {dt_float: elapsed_s}, taking max across all rows per dt.
    Handles CSV rows where values are in key=value format, e.g. dt_s=6.000000."""
    times = {}
    if not os.path.exists(csv_path):
        print(f"  WARNING: CSV not found: {csv_path}")
        return times
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if not row:
                continue
            try:
                d = {}
                for cell in row:
                    cell = cell.strip()
                    if '=' in cell:
                        k, v = cell.split('=', 1)
                        d[k.strip()] = v.strip()
                if 'dt_s' not in d or 'elapsed_s' not in d:
                    continue
                dt      = float(d['dt_s'])
                elapsed = float(d['elapsed_s'])
                if dt not in times or elapsed > times[dt]:
                    times[dt] = elapsed
            except Exception as e:
                print(f"  WARNING: Could not parse row {row}: {e}")
    return times

# -----------------------------------------
# Compute theta error for one checkpoint
# -----------------------------------------

def compute_error(chkpt_path, theta_true, t_true):
    if not os.path.exists(chkpt_path):
        return None
    try:
        with CheckpointFile(chkpt_path, 'r') as f:
            mesh  = f.load_mesh("firedrake_default_extruded")
            theta = f.load_function(mesh, "theta")
            t     = float(f.get_attr("/", "time"))
            print(t,  norm(theta))
        if abs(t - t_true) > 1.0:
            print(f"  WARNING: t={t} does not match t_true={t_true}, skipping")
            return None
        theta_ref = Function(theta.function_space()).interpolate(theta_true)
        error = errornorm(theta_ref, theta, mesh=mesh) / norm(theta_ref, mesh=mesh)
        return error
    except Exception as e:
        print(f"  WARNING: Failed {chkpt_path}: {e}")
        return None

# -----------------------------------------
# Plot: convergence (log dt vs log error)
# -----------------------------------------

def plot_convergence(all_data, fname):
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    for i, (label, pts) in enumerate(all_data.items()):
        pts = [(dt, err) for dt, err, _ in pts if err is not None]
        if len(pts) < 2:
            continue
        pts.sort()
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        c = COLS[i % len(COLS)]
        m = MARKS[i % len(MARKS)]
        ax.scatter(np.log(x), np.log(y), color=c, marker=m, zorder=5)
        ax.plot(np.log(x), np.log(y), color=c, linewidth=1.0, alpha=0.6, label=label)
        # Fit slope
        slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
        print(f"  {label}: slope = {slope:.2f}")
        xf = np.linspace(np.log(x.min()), np.log(x.max()), 50)
        ax.plot(xf, slope * xf + intercept, color=c, linestyle='--', linewidth=0.8)

    ax.set_xlabel(r'$\ln(\Delta t)$', fontsize=12)
    ax.set_ylabel(r'$\ln(\|\theta - \theta_\mathrm{true}\| / \|\theta_\mathrm{true}\|)$', fontsize=12)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved: {fname}")
    plt.close()

# -----------------------------------------
# Plot: wallclock vs error
# -----------------------------------------

def plot_wallclock_vs_error(all_data, fname):
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    for i, (label, pts) in enumerate(all_data.items()):
        pts = [(dt, err, wc) for dt, err, wc in pts
               if err is not None and wc is not None]
        if not pts:
            continue
        pts.sort(key=lambda p: p[2])  # sort by wallclock
        x = np.array([p[2] for p in pts])
        y = np.array([p[1] for p in pts])
        c = COLS[i % len(COLS)]
        m = MARKS[i % len(MARKS)]
        ls = '--' if label.startswith("imex") else '-'
        ax.scatter(x, y, color=c, marker=m, zorder=5)
        ax.plot(x, y, color=c, linestyle=ls, linewidth=1.0, alpha=0.6, label=label)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel("Wallclock time (s)", fontsize=12)
    ax.set_ylabel(r'$\|\theta - \theta_\mathrm{true}\| / \|\theta_\mathrm{true}\|$', fontsize=12)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved: {fname}")
    plt.close()

# -----------------------------------------
# Main
# -----------------------------------------

def main():
    theta_true, t_true = load_true_solution()

    # all_data: {label: [(dt, error, wallclock), ...]}
    all_data = {}

    # --- IMEX schemes ---
    for scheme in IMEX_SCHEMES:
        print(f"\n=== {scheme} ===")
        wallclock = load_wallclock(imex_csv(scheme))
        pts = []
        for dt in DTS:
            path = imex_chkpt(scheme, dt)
            print(f"  dt={dt}: {path}")
            err = compute_error(path, theta_true, t_true)
            wc  = wallclock.get(dt)
            if err is not None:
                print(f"    error={err:.4e}, wallclock={wc}")
            pts.append((dt, err, wc))
        all_data[scheme] = pts

    # --- SDC ---
    for M, K, qdelta_imp in SDC_CONFIGS:
        label = f"SDC_M{M}_K{K}_{qdelta_imp}"
        print(f"\n=== {label} ===")
        wallclock = load_wallclock(sdc_csv(M, K, qdelta_imp))
        pts = []
        for dt in DTS:
            path = sdc_chkpt(M, K, qdelta_imp, dt)
            print(f"  dt={dt}: {path}")
            err = compute_error(path, theta_true, t_true)
            wc  = wallclock.get(dt)
            if err is not None:
                print(f"    error={err:.4e}, wallclock={wc}")
            pts.append((dt, err, wc))
        all_data[label] = pts

    # --- Plots ---
    plot_convergence(all_data,          "gw_convergence_300x20.png")
    plot_wallclock_vs_error(all_data,   "gw_wallclock_vs_error_300x20.png")

if __name__ == "__main__":
    main()
