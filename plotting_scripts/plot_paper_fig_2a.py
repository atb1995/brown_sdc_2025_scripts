"""
Plotting script for figure 2 in the paper
This script loads the true solution and the computed solutions from checkpoint files,
computes the errors, and generates convergence plots for the errors.
The test case is the gravity wave test case.
The script also plots the gravity wave solution at a specific time.
"""

import matplotlib.pyplot as plt
from os.path import abspath, dirname
from firedrake import *
import numpy as np
from netCDF4 import Dataset
import os
import pandas as pd
from tomplot import (set_tomplot_style, plot_convergence,
                     only_minmax_ticklabels, tomplot_legend_ax,
                     tomplot_legend_fig,
                     set_tomplot_style, tomplot_contours, tomplot_cmap,
                     plot_contoured_field, add_colorbar_ax,
                     tomplot_field_title, extract_gusto_coords,
                     extract_gusto_field, apply_gusto_domain)


def load_true_solution(field_name, file_path, dx, dt, file_name):
    true_data_path = os.path.join(file_path+dx+ "_dt_"+dt, file_name)
    print(f"Loading true solution from: {true_data_path}")
    with CheckpointFile(true_data_path, 'r') as afile:

        mesh = afile.load_mesh("firedrake_default_extruded")
        field_true = afile.load_function(mesh, field_name)
        t = afile.get_attr("/", "time")
        step = afile.get_attr("/", "step")
        print(f"Time and Step: {t,step}")
    return field_true, mesh

def compute_errors(field_name, dxs, dts, file_path, file_name, true_data):
    errors = []
    field_true= true_data[0]
    mesh_true = true_data[1]
    for dx, dt in zip(dxs, dts):
        data_path = os.path.join(file_path+dx+ "_dt_"+dt, file_name)
        print(f"Loading data from: {data_path}")
        with CheckpointFile(data_path, 'r') as afile:
            mesh = afile.load_mesh("firedrake_default_extruded")
            field = afile.load_function(mesh, field_name)
            t = afile.get_attr("/", "time")
            step = afile.get_attr("/", "step")
            print(f"Time and Step: {t,step}")
            field_sol = Function(field.function_space())
            field_sol.interpolate(field_true)

            error = errornorm(field, field_sol, mesh=mesh)/norm(field_sol, mesh=mesh)
            errors.append(error)
            print(f"Error: {error}")

    return errors
# ---------------------------------------------------------------------------- #
# Some dummy data
# ---------------------------------------------------------------------------- #
# This should be replaced with your own data if you start from this example!
# This is not actually meaningful data, just some made up numbers
orders = [1, 3, 5]

field_name= "theta"

# ---------------------------------------------------------------------------- #
# Directory for results and plots
# ---------------------------------------------------------------------------- #
# When copying this example these should not be relative to this file
plot_dir = f'{abspath(dirname(__file__))}/'
plot_dir =  "../plots/"
plot_name = f'{plot_dir}/paper_fig_2a'
# ---------------------------------------------------------------------------- #
# Things that are likely the same for all plots
# ---------------------------------------------------------------------------- #
set_tomplot_style()
fig, ax = plt.subplots(1, 1, figsize=(8, 5))


# ---------------------------------------------------------------------------- #
# Plot gravity wave solution
# ---------------------------------------------------------------------------- #
results_dir = "../test_cases/results/skamarock_klemp_nonhydrostatic"

results_file_name = f'{results_dir}/field_output.nc'
# ---------------------------------------------------------------------------- #
# Things that should be altered based on the plot
# ---------------------------------------------------------------------------- #
# Specify lists for variables that are different between subplots
field_names = ['theta_perturbation']
colour_schemes = ['OrRd']
field_labels = [ r"$\theta' \ / $ K"]
# Things that are the same for both subplots
time_idxs = [-1]
contour_method = 'tricontour'
final_contours = np.linspace(-3.0e-3, 3.0e-3, 13)
final_contour_to_remove = 0.0
ylims = [0, 10.0]
x_offset = -3000.0*20/1000.0
xlims = [-x_offset, 300.0-x_offset]
for time_idx in time_idxs:
    # ---------------------------------------------------------------------------- #
    # Things that are likely the same for all plots
    # ---------------------------------------------------------------------------- #
    set_tomplot_style()
    data_file = Dataset(results_file_name, 'r')

    # Loop through subplots
    for i, (field_name, field_label, colour_scheme) in \
        enumerate(zip(field_names, field_labels, colour_schemes)):
        # ------------------------------------------------------------------------ #
        # Data extraction
        # ------------------------------------------------------------------------ #
        field_data = extract_gusto_field(data_file, field_name, time_idx=time_idx)

        coords_X, coords_Y = extract_gusto_coords(data_file, field_name)
        time = data_file['time'][time_idx]
        # Wave has wrapped around periodic boundary, so shift the coordinates
        coords_X = np.where(coords_X < xlims[0], coords_X + 300.0, coords_X)
        # Sort data given the change in coordinates
        data_dict = {
            'X': coords_X,
            'Y': coords_Y,
            'field': field_data
        }
        data_frame = pd.DataFrame(data_dict)
        data_frame.sort_values(by=['X', 'Y'], inplace=True)
        coords_X = data_frame['X'].values[:]
        coords_Y = data_frame['Y'].values[:]
        field_data = data_frame['field'].values[:]

        # ------------------------------------------------------------------------ #
        # Plot data
        # ------------------------------------------------------------------------ #
        cmap, lines = tomplot_cmap(
        final_contours, colour_scheme, remove_contour=final_contour_to_remove
        )
        cf, lines = plot_contoured_field(
        ax, coords_X, coords_Y, field_data, contour_method, final_contours,
        cmap=cmap, line_contours=lines
        )
        add_colorbar_ax(ax, cf, field_label, cbar_labelpad=-15)
        ax.set_ylabel(r'$z$ (km)', labelpad=-20)
        ax.set_xlabel(r'$x$ (km)', labelpad=8)
        ax.set_ylim(ylims)
        ax.set_yticks(ylims)
        ax.set_yticklabels(ylims)
# ---------------------------------------------------------------------------- #
# Save figure
# ---------------------------------------------------------------------------- #
print(f'Saving figure to {plot_name}')
fig.savefig(plot_name + ".png", bbox_inches='tight')
plt.close()


