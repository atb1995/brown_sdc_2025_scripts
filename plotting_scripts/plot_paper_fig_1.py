"""
Plotting script for the paper figure 1.
This script loads the true solution and the computed solutions from checkpoint files,
computes the errors, and generates convergence plots for the errors.
The test case is the Williamson 1 advection problem on the sphere.

Plots both the EXP_SDC (Qdelta = FE) and IMP_SDC (Qdelta = LU) variants on the
same convergence axes, one colour per SDC(m,p) order, distinguished by
linestyle/marker fill between the two Qdelta choices.
"""
from firedrake import *
import matplotlib.pyplot as plt
import numpy as np
import os


def load_true_solution(file_path, true_data_name, file_name):
    true_data_path = os.path.join(file_path, true_data_name, file_name)
    print(f"Loading true solution from: {true_data_path}")
    with CheckpointFile(true_data_path, 'r') as afile:
        mesh = afile.load_mesh("firedrake_default")
        D_true = afile.load_function(mesh, "D")
        u_true = afile.load_function(mesh, "u")
        t = afile.get_attr("/", "time")
        step = afile.get_attr("/", "step")
        print(f"TIme and Step: {t,step}")
    return D_true, u_true, mesh, t


def compute_errors(data_names, file_path, file_name, true_data):
    errors_D = []
    errors_u = []
    D_true = true_data[0]
    u_true = true_data[1]
    mesh_true = true_data[2]
    t_true = true_data[3]

    for scheme_data_names in data_names:
        error_D_scheme = []
        error_u_scheme = []

        for data_name in scheme_data_names:
            data_path = os.path.join(file_path, data_name, file_name)
            print(f"Loading data from: {data_path}")
            with CheckpointFile(data_path, 'r') as afile:
                mesh = afile.load_mesh("firedrake_default")
                D = afile.load_function(mesh, "D")
                u = afile.load_function(mesh, "u")
                t = afile.get_attr("/", "time")
                step = afile.get_attr("/", "step")
                print(f"TIme and Step: {t,step}")
                D_sol = Function(D.function_space()).interpolate(D_true)
                u_sol = Function(u.function_space())
                u_sol.dat.data[:] = u_true.dat.data[:]

                error_D = errornorm(D_sol, D, mesh=mesh) / norm(D_sol, mesh=mesh)
                error_u = errornorm(u_sol, u, mesh=mesh) / norm(u_sol, mesh=mesh)
                error_D_scheme.append(error_D)
                error_u_scheme.append(error_u)
                print(f"Error D: {error_D}, Error u: {error_u}")
        if abs(t - t_true) < 1e-8:
            errors_D.append(error_D_scheme)
            errors_u.append(error_u_scheme)
        else:
            print(f"{t} and {t_true} do not match. Skipping error computation for {data_name}.")

    return errors_D, errors_u


def build_data_names(variant, scheme_indicies, ref_level, dts, degree):
    """Build the list-of-lists of checkpoint directory names for a given
    SDC variant (e.g. 'EXP_SDC' or 'IMP_SDC')."""
    data_names = []
    for k in scheme_indicies:
        data_name = [
            f"williamson_1_{variant}_paper7_ref{ref_level}_dt{dt}_k{k}_deg{degree}"
            for dt in dts
        ]
        data_names.append(data_name)
    return data_names


def plot_errors(dts, errors_by_variant, scheme_names, variant_styles, fig_title, cols):
    """
    errors_by_variant: dict mapping variant key -> list of error_D lists
                        (one list per scheme, same order as scheme_names)
    variant_styles: dict mapping variant key -> (linestyle, fillstyle, markers, math_label)
                     markers is a per-scheme list of marker shapes for that variant
                     (kept distinct from the other variant's markers, since the
                     cross marker 'x' has no open/filled distinction of its own)

    Plots actual dt / error values on log-log axes (rather than ln(dt)/ln(error))
    so tick labels render as powers of ten (e.g. 1e-5). The slope fit is done in
    log space either way, so fitted convergence orders are unchanged.
    """
    import matplotlib.ticker as mticker

    fig, ax = plt.subplots()
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 300

    dts = np.asarray(dts, dtype=float)

    for variant, errors_D in errors_by_variant.items():
        linestyle, fillstyle, markers, math_label = variant_styles[variant]
        for i, (scheme_name, error_D) in enumerate(zip(scheme_names, errors_D)):
            error_D = np.asarray(error_D, dtype=float)
            marker = markers[i]
            label = f'{scheme_name} ({math_label})'

            ax.scatter(
                dts, error_D, label=None, color=cols[i], marker=marker,
                facecolors=cols[i] if fillstyle == 'full' else 'none',
                edgecolors=cols[i],
            )

            # Fit done in log space (equivalent to the previous ln(dt)/ln(error) fit)
            slope, intercept = np.polyfit(np.log(dts), np.log(error_D), 1)
            print(f"[{variant}] {scheme_name} - Slope: {slope}, Intercept: {intercept}")
            fit_y = np.exp(intercept) * dts**slope
            ax.plot(
                dts, fit_y, color=cols[i], linestyle=linestyle,
                marker='None', linewidth=1.5,
                label=f'{label} (slope={slope:.2f})',
            )

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.set_xlabel(r'$\Delta t$', fontsize=12)
    ax.set_ylabel(r'$\mathrm{ln}(\left \| D_{\Delta t}-D_{true} \right \|) / \mathrm{ln}(D_{true})$', fontsize=12)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, labelspacing=0.1, fontsize='small')
    plt.tight_layout()
    plt.subplots_adjust(left=0.2, right=0.8, bottom=0.3)
    plt.savefig(fig_title)
    print(f"Figure saved as {fig_title}")


def main():
    # Configuration
    dt_true = 0.5
    ref_level = 5
    degree = 1
    scheme_indicies = [1, 2, 0]
    scheme_names = ["SDC(2,3)", "SDC(3,5)", "SDC(4,7)"]
    dts = [2400., 1800., 1200., 900.]
    cols = ['r', 'b', 'g']
    file_path = "../test_cases/results/"
    file_name = "chkpt.h5"
    true_data_name = f"williamson_1_true_paper7_ref{ref_level}_dt{dt_true}_deg{degree}"
    fig_title = f"../plots/paper_fig_1_ref{ref_level}.png"

    # Qdelta variants: directory prefix -> (linestyle, fillstyle, markers, math_label)
    # Markers are chosen per-variant so the third (cross) scheme still reads as
    # visually distinct between variants, since 'x' has no open/filled version.
    variants = {
        "EXP_SDC": ("-", "full", ['o', '^', '>'], r'$Q^{\mathtt{FE}}_{\nabla}$'),
        "IMP_SDC": ("--", "none", ['s', 'D', '<'], r'$Q^{\mathtt{LU}}_{\nabla}$'),
    }

    # Load true solution once
    true_data = load_true_solution(file_path, true_data_name, file_name)

    errors_D_by_variant = {}
    errors_u_by_variant = {}
    for variant in variants:
        data_names = build_data_names(variant, scheme_indicies, ref_level, dts, degree)
        errors_D, errors_u = compute_errors(data_names, file_path, file_name, true_data)
        errors_D_by_variant[variant] = errors_D
        errors_u_by_variant[variant] = errors_u

    plot_errors(dts, errors_D_by_variant, scheme_names, variants, fig_title, cols)


if __name__ == "__main__":
    main()