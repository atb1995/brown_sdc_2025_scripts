# central_solver_clean

Batch and test-case scripts for fast-wave slow-wave time-integration experiments.

## Requirements

1. A Firedrake/Gusto environment is available and activated in Slurm jobs.
2. `sbatch` is available on the target cluster.

## Unified Output Root

All batch scripts now write run products under one configurable data root:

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

Notes:

1. Baroclinic SDC presets (`sdc33_gauss`, `sdc22_gauss`, `sdc22_radau`) are grouped in `baroclinic_wave/sdc`.
2. Baroclinic IMEX schemes (`ark3`, `ark4`, `ssp3`) are grouped in `baroclinic_wave/imex`.
3. Each run directory contains field/checkpoint outputs; timing CSVs and logs are stored alongside in each case-family directory.

## Submit Structure

Use one orchestrator script for all workflows:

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

1. `gw_convergence` and `w6_convergence` support `imex`, `sdc`, and `rk`.
2. `baroclinic_wave` supports `imex` and `sdc`.
3. `w1`, `gravity_wave`, and `moist_bubble` ignore `--family`.

## Compatibility Wrappers

Existing submit wrappers remain available:

- `submit_w1.sh`, `submit_w1_true.sh`
- `submit_gravity_wave_ref.sh`
- `submit_imex_gw_all.sh`, `submit_sdc_gw_all.sh`, `submit_rk_gw.sh`
- `submit_imex_w6_all.sh`, `submit_sdc_w6_all.sh`, `submit_rk_w6.sh`
- `submit_moist_bf.sh`
- `submit_baro.sh`
