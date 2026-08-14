# brown_sdc_2025_scripts

Repository for scripts to run the test casese and plot the results for Brown 2025 paper: Fast-wave slow-wave spectral deferred correction methods applied to atmospheric problems.

## Requirements

1. A Firedrake/Gusto environment is available and activated in Slurm jobs.
2. `sbatch` is available on the target cluster.

The test case scripts in this repository use the `Gusto` model, which can be accessed here: [https://github.com/firedrakeproject/gusto]. The results have been run on branch https://github.com/firedrakeproject/gusto/tree/serial_sdc, commit hash 1773d08b1da61175191887c6dd2b4877dc9ed394.

The plotting scripts in this repository use the `tomplot` plotting
library, which can be accessed here: [https://github.com/tommbendall/tomplot]. Plotting scripts are avaliable in https://github.com/atb1995/brown_2025_plotting_scripts, and plot from the data structure outputted using this directory.

## Results gathering

Simply run  ./submit_runs.sh --all in the batch script directory to simulate all results. 

All batch scripts output in one configurable data root:

- Default: `/projects/u35z/fwsw_paper_data`
- Override: set `FWSW_DATA_ROOT` before submission

Example:

```bash
export FWSW_DATA_ROOT=/lfs1i3/projects/u35z/fwsw_paper_data
```

## Output Directory Layout

The expected structure is:

```text
fwsw_paper_data/
  w1/
  gravity_wave/
  gw_convergence/
    imex_ark3/
    imex_ark4/
    imex_ssp3/
    sdc/
    rk4/
  w6_convergence/
    imex_ark3/
    imex_ark4/
    imex_ssp3/
    sdc/
    rk4/
  moist_bubble/
  baroclinic_wave/
    sdc/
    imex/
```
Each run directory contains field/checkpoint outputs; timing CSVs and logs are stored alongside in each case-family directory.

## Other submit options

It is possible to submit single case jobs, and specific scheme families (sdc or imex):

```bash
cd batch_scripts
./submit_runs.sh --all
./submit_runs.sh --case w1
./submit_runs.sh --case gw_convergence --family sdc
./submit_runs.sh --case w6_convergence --family imex
./submit_runs.sh --case baroclinic_wave --family sdc
```

Supported case keys:

- `w1`
- `gravity_wave`
- `gw_convergence`
- `w6_convergence`
- `moist_bubble`
- `baroclinic_wave`

Supported families:

- `imex`
- `sdc`
- `rk`

Family behavior:

1. `gw_convergence` and `w6_convergence` support `imex`, `sdc`, and `rk` (reference solution).
2. `baroclinic_wave` supports `imex` and `sdc`.
3. `w1`, `gravity_wave`, and `moist_bubble` ignore `--family`.
