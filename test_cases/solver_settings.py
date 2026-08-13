"""
Centralized solver settings for all test cases in brown_sdc_2025_scripts.

Two public functions are provided:

  get_solver_settings(construct_dim=0)
      Return the standard nonlinear solver parameter dict used for all
      IMEX-RK and SDC solves.  The structure matches dry_baroclinic_channel,
      with snes_rtol = ksp_rtol = 1e-6 and all absolute tolerances set to a
      negligible 1e-50 so that rtol is always the binding convergence
      criterion.

      construct_dim : 1 for dry_baroclinic_channel (horizontal-patch
                      preconditioner), 0 for all other test cases.

  build_sdc_sweep_tols(k)
      Return a list of k per-sweep tolerance dicts for SDC.  Rtol values are
      drawn from the fixed tail [1e-4, 5e-5, 1e-5, 1e-6]; for k sweeps the
      last k entries are used, so the final sweep always uses 1e-6.  For
      k > 4, extra leading sweeps reuse 1e-4.  atol is negligible throughout.

  get_linear_solver_settings()
      Return the standard linear solver parameter dict for mass-matrix
      inversion inside SDC sweep loops.
"""

_NEGLIGIBLE_ATOL = 1e-7
_BASE_RTOL = 1e-6

# Fixed tail of per-sweep rtol values.  For k sweeps use the last k entries.
_SWEEP_TOL_TAIL = [1e-4, 1e-4, 1e-5, 1e-6]


def get_solver_settings(construct_dim=0, base_rtol=_BASE_RTOL, negligible_atol=_NEGLIGIBLE_ATOL):
    """
    Return the standard nonlinear solver parameter dict.

    Parameters
    ----------
    construct_dim : int
        ASMStarPC patch dimension.  Use 1 for dry_baroclinic_channel
        (horizontal patch), 0 for all other test cases (vertical patch).
    """
    return {
        "snes_type": "newtonls",
        "snes_linesearch_type": "basic",
        "snes_converged_reason": None,
        "snes_monitor": None,
        "snes_atol": negligible_atol,
        "snes_rtol": base_rtol,
        "td_lag_rebuild": 5,
        "mat_type": "aij",
        "ksp_type": "gmres",
        "ksp_norm_type": "unpreconditioned",
        "ksp_atol": negligible_atol,
        "ksp_rtol": base_rtol,
        "ksp_max_it": 100,
        "ksp_gmres_restart": 30,
        "ksp_converged_reason": None,
        "ksp_monitor_true_residual": None,
        "pc_type": "python",
        "pc_python_type": "firedrake.AssembledPC",
        "assembled": {
            "pc_type": "python",
            "pc_python_type": "firedrake.ASMStarPC",
            "ksp_converged_reason": None,
            "ksp_monitor_true_residual": None,
            "pc_star": {
                "construct_dim": 0,
                "sub_sub": {
                    "pc_type": "lu",
                    "pc_factor_mat_ordering_type": "rcm",
                    "pc_factor_reuse_ordering": None,
                    "pc_factor_reuse_fill": None,
                    "pc_factor_fill": 1.2,
                },
            },
        },
    }


def get_linear_solver_settings():
    """
    Return the standard linear solver parameter dict for the mass-matrix
    inversion inside SDC sweep loops.
    """
    return {
        "snes_type": "ksponly",
        "ksp_rtol": 1e-7,
        "ksp_type": "cg",
        "pc_type": "bjacobi",
        "sub_pc_type": "ilu",
    }


def build_sdc_sweep_tols(k, sweep_tol_tail=_SWEEP_TOL_TAIL, negligible_atol=_NEGLIGIBLE_ATOL, final_ksp_rtol = False):
    """
    Build per-sweep solver tolerances for SDC with k sweeps.

    Returns a list of k dicts.  Rtol values follow the fixed tail
    [1e-4, 1e-4, 1e-5, 1e-6]; for k sweeps the last k entries are used
    (so the final sweep always uses 1e-6).  For k > 4, extra leading
    sweeps reuse 1e-4.  atol is negligible throughout.

    Examples
    --------
    k=1  -> [1e-6]
    k=2  -> [1e-5, 1e-6]
    k=3  -> [1e-4, 1e-5, 1e-6]
    k=4  -> [1e-4, 1e-4, 1e-5, 1e-6]
    k=5  -> [1e-4, 1e-4, 1e-4, 1e-5, 1e-6]
    """
    n = len(sweep_tol_tail)
    final_rtol = sweep_tol_tail[-1]
    if k <= n:
        rtols = sweep_tol_tail[-k:]
    else:
        rtols = [sweep_tol_tail[0]] * (k - n) + sweep_tol_tail
    if final_ksp_rtol:
        tols = [
        {
            "snes_atol": negligible_atol,
            "snes_rtol": rtol,
            "ksp_atol": negligible_atol,
            "ksp_rtol": final_rtol,
        }
        for rtol in rtols
    ]
    else:
        tols = [
        {
            "snes_atol": negligible_atol,
            "snes_rtol": rtol,
            "ksp_atol": negligible_atol,
            "ksp_rtol": rtol,
        }
        for rtol in rtols
    ]
    return tols

