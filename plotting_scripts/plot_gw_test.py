import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset
from tomplot import (set_tomplot_style, tomplot_contours, tomplot_cmap,
                     plot_contoured_field, add_colorbar_ax,
                     extract_gusto_coords, extract_gusto_field)

results_file = "/lfs1i3/projects/u35z/gw_wallclock_err/imex_ssp3/results/sk_nonhydrostatic_dt12p0_300x20_imex_ssp3/field_output.nc"

data_file = Dataset(results_file, 'r')
field_data = extract_gusto_field(data_file, 'theta_perturbation', time_idx=-1)
coords_X, coords_Y = extract_gusto_coords(data_file, 'theta_perturbation')
time = data_file['time'][-1]

set_tomplot_style()
fig, ax = plt.subplots(figsize=(12, 4))
contours = np.linspace(-3e-3, 3e-3, 13)
cmap, lines = tomplot_cmap(contours, 'OrRd', remove_contour=0.0)
plot_contoured_field(ax, coords_X, coords_Y, field_data, 'tricontour', contours, cmap=cmap, line_contours=lines)
ax.set_title(f'IMEX SSP3 dt=12, t={time:.0f}s')
ax.set_xlabel('x (km)')
ax.set_ylabel('z (km)')
plt.tight_layout()
plt.savefig('imex_ssp3_dt12_theta_pert.png', dpi=150)
print('Done')
