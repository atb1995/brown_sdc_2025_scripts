"""
Plotting script for figure 4 in the paper
This script plots the temperature and pressure fields for the dry baroclinic
channel test case, comparing SDC(3,3) against IMEX-ARK4 side by side.
"""

import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
from os.path import abspath, dirname
from tomplot import (set_tomplot_style, tomplot_contours, tomplot_cmap,
                     plot_contoured_field, add_colorbar_ax,
                     tomplot_field_title, extract_gusto_coords,
                     reshape_gusto_data,
                     extract_gusto_vertical_slice,
                     extract_gusto_field, apply_gusto_domain)


def vertical_interpolation(field_data, coords_X, coords_Y, coords_Z, level):
    coords_X = coords_X[:, 0]
    coords_Y = coords_Y[:, 0]
    field_data_interp = np.zeros((field_data.shape[0],))
    for i in range(field_data.shape[0]):
        field_data_interp[i] = np.interp(level, coords_Z[i, :], field_data[i, :])
    field_data = field_data_interp
    return field_data, coords_X, coords_Y


# ---------------------------------------------------------------------------- #
# Directory for results and plots
# ---------------------------------------------------------------------------- #
# When copying this example these should not be relative to this file
plot_dir = "../plots"
plot_name = f'{plot_dir}/paper_fig_4'

# One (results_dir, column_label) pair per scheme, plotted left-to-right
# NOTE: fix the IMEX-ARK4 path below to match your actual results directory
schemes = [
    ("../test_cases/results/dry_baroclinic_channel_sdc", "SDC(3,3)"),
    ("../test_cases/results/dry_baroclinic_channel_ark4", "IMEX-ARK4"),
]

# ---------------------------------------------------------------------------- #
# Things that should be altered based on the plot
# ---------------------------------------------------------------------------- #
# Specify lists for variables that are different between rows
field_names = ['Temperature', 'Pressure_Vt']
colour_schemes = ['Greens', 'Greens']
field_labels = [r"$T \ / $ K", r"$P \ / $ Pa"]

# Things that are the same for all subplots
time_idxs = [-1]
levels = [0]
contour_method = 'tricontour'

# Font sizes (bumped up from tomplot defaults)
axis_label_fontsize = 20
title_fontsize = 20
tick_label_fontsize = 14

n_rows = len(field_names)
n_cols = len(schemes)

# Use GridSpec with a dedicated narrow column for the colorbar so that the
# two scheme columns are always forced to the same width, regardless of
# what the colorbar call does. width_ratios: [scheme_1, scheme_2, cbar]
fig = plt.figure(figsize=(30, 15))
gs = fig.add_gridspec(n_rows, n_cols + 1, width_ratios=[1, 1, 0.04], wspace=0.15)

ax = np.empty((n_rows, n_cols), dtype=object)
for row_idx in range(n_rows):
    for col_idx in range(n_cols):
        sharex_ax = ax[0, col_idx] if row_idx > 0 else None
        sharey_ax = ax[row_idx, 0] if col_idx > 0 else None
        ax[row_idx, col_idx] = fig.add_subplot(
            gs[row_idx, col_idx], sharex=sharex_ax, sharey=sharey_ax)

for time_idx in time_idxs:
    for level in levels:
        # ---------------------------------------------------------------------------- #
        # Things that are likely the same for all plots
        # ---------------------------------------------------------------------------- #
        set_tomplot_style()

        # Loop over rows (fields)
        for row_idx, (field_name, field_label, colour_scheme) in \
                enumerate(zip(field_names, field_labels, colour_schemes)):

            level_val = level

            # Loop over columns (schemes)
            for col_idx, (results_dir, scheme_label) in enumerate(schemes):
                results_file_name = f'{results_dir}/field_output.nc'
                data_file = Dataset(results_file_name, 'r')

                # ------------------------------------------------------------------------ #
                # Data extraction
                # ------------------------------------------------------------------------ #
                field_data = extract_gusto_field(data_file, field_name, time_idx=time_idx)
                coords_X, coords_Y, coords_Z = extract_gusto_coords(data_file, field_name)
                field_data_new, coords_X, coords_Y, coords_Z = reshape_gusto_data(
                    field_data, coords_X, coords_Y, coords_Z, other_arrays=None)

                time = data_file['time'][time_idx]
                z = 0.5
                field_data, coords_X, coords_Y = vertical_interpolation(
                    field_data_new, coords_X, coords_Y, coords_Z, z)

                # ------------------------------------------------------------------------ #
                # Plot data
                # ------------------------------------------------------------------------ #
                if field_name == 'Temperature':
                    contours = np.linspace(268, 306, 20)
                else:
                    contours = np.linspace(92600, 95800, 17)

                cmap, lines = tomplot_cmap(contours, colour_scheme)
                cf, _ = plot_contoured_field(
                    ax[row_idx, col_idx], coords_X, coords_Y, field_data, contour_method,
                    contours, cmap=cmap, line_contours=lines)

                # Column titles on the top row only
                if row_idx == 0:
                    ax[row_idx, col_idx].set_title(scheme_label, fontsize=title_fontsize)

                # y-label only on the left-most column of each row
                if col_idx == 0:
                    ax[row_idx, col_idx].set_ylabel('y / m', fontsize=axis_label_fontsize)

                # x-label only on the bottom row
                if row_idx == n_rows - 1:
                    ax[row_idx, col_idx].set_xlabel('x / m', fontsize=axis_label_fontsize)

                ax[row_idx, col_idx].tick_params(axis='both', labelsize=tick_label_fontsize)

                data_file.close()

            # One shared colorbar per row, in its own dedicated axis so it
            # never resizes the data axes (which keeps both columns the
            # same width)
            cbar_ax = fig.add_subplot(gs[row_idx, n_cols])
            cbar = fig.colorbar(cf, cax=cbar_ax)
            cbar.set_label(field_label, fontsize=axis_label_fontsize, labelpad=5)
            cbar.ax.tick_params(labelsize=tick_label_fontsize)

        # ---------------------------------------------------------------------------- #
        # Save figure
        # ---------------------------------------------------------------------------- #
        plot_name_new = plot_name + ".png"
        print(f'Saving figure to {plot_name_new}')
        fig.savefig(plot_name_new, bbox_inches='tight')
        plt.close()