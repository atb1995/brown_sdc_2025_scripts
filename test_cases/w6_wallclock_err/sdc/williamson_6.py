"""
The Rossby-Haurwitz Wave test case (6) of Williamson et al. 1992.
A non-divergent wave pattern moves eastwardly, maintaining the wave structure.
The test case is on the sphere.

The setup implemented here uses the cubed sphere mesh with the degree 1 spaces.
"""
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from firedrake import (
    SpatialCoordinate, Constant,
    Function, sin, cos, FunctionSpace, grad, Ensemble, COMM_WORLD
)
from gusto import (
    Domain, IO, OutputParameters, GeneralCubedSphereMesh, RelativeVorticity,
    lonlatr_from_xyz, ShallowWaterEquations, ShallowWaterParameters, SSPRK3,
    DGUpwind, SemiImplicitQuasiNewton, ZonalComponent, MeridionalComponent,
    SubcyclingOptions, RungeKuttaFormulation, Timestepper, divergence, 
    pressure_gradient, gravity, coriolis, transport, time_derivative,
    implicit, explicit, split_continuity_form, IMEX_SSP3, Parallel_SDC, IMEX_Euler,
    SDC

)
import time
from gusto.solvers.solver_presets import hybridised_solver_parameters
from qmat import genQDeltaCoeffs
from mpi4py import MPI

def build_sweep_tolerances(
    K,
    final_atol=1e-3,
    initial_factor=100,   # how much looser the first sweep is
    rtol_scale=10.0,      # how much looser rtol is than atol
    ksp_scale=1.0         # match KSP to SNES by default
):
    """
    Build sweep-dependent tolerances for SDC.

    Parameters:
        K              : number of sweeps
        final_atol     : target accuracy (final sweep)
        initial_factor : how loose the first sweep is (multiplier of final_atol)
        rtol_scale     : rtol ≈ atol * rtol_scale
        ksp_scale      : ksp tolerances relative to snes

    Returns:
        List[dict] of length K
    """

    tolerances = []

    if K == 1:
        # degenerate case
        return [{
            "snes_atol": final_atol,
            "snes_rtol": final_atol * rtol_scale,
            "ksp_atol": final_atol * ksp_scale,
            "ksp_rtol": final_atol * ksp_scale,
        }]

    # geometric progression factor
    ratio = (1 / initial_factor) ** (1 / (K - 1))

    for k in range(K):
        # progressively tightening atol
        atol = final_atol * (initial_factor * (ratio ** k))

        tolerances.append({
            "snes_atol": atol,
            "snes_rtol": atol * rtol_scale,
            "ksp_atol": atol * ksp_scale,
            "ksp_rtol": atol * ksp_scale,
        })

    return tolerances


def str2bool(value):
    """
    Parse a CLI string ('True'/'False'/'true'/'false'/'1'/'0'/etc.) into a
    bool. Needed because argparse's type=bool would otherwise treat any
    non-empty string (including the literal text 'False') as True.
    """
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise ValueError(f"Cannot parse '{value}' as a boolean.")


williamson_6_defaults = {
    'ncells_per_edge': 32,     # number of cells per cubed sphere panel edge
    'dt': 900.0,               # 15 minutes
    'tmax': 14.*24.*60.*60.,   # 14 days
    'dumpfreq': 96,            # once per day with default options
    'dirname': 'williamson_6',
    "M": 2,                   # Number of SDC nodes
    "k": 2,                   # Number of SDC iterations
    "qdelta_imp": "LU",       # Implicit QDelta sweeper type
    "quad_type": "GAUSS",     # SDC node/quadrature type
    "final_update": True      # Whether to apply the final SDC update step
}


def williamson_6(
        ncells_per_edge=williamson_6_defaults['ncells_per_edge'],
        dt=williamson_6_defaults['dt'],
        tmax=williamson_6_defaults['tmax'],
        dumpfreq=williamson_6_defaults['dumpfreq'],
        dirname=williamson_6_defaults['dirname'],
        M=williamson_6_defaults['M'],
        k=williamson_6_defaults['k'],
        qdelta_imp=williamson_6_defaults['qdelta_imp'],
        quad_type=williamson_6_defaults['quad_type'],
        final_update=williamson_6_defaults['final_update']
):

    # ------------------------------------------------------------------------ #
    # Test case parameters
    # ------------------------------------------------------------------------ #

    radius = 6371220.       # radius of the planet, in m
    K = Constant(7.847e-6)  # Frequency parameter, in s^{-1}
    w = K                   # Set omega equal to K
    R = 4.                  # Wave number 4
    h0 = 8000.              # mean (and reference) depth, in m

    # ------------------------------------------------------------------------ #
    # Our settings for this set up
    # ------------------------------------------------------------------------ #

    degree = 1
    hdiv_family = 'RTCF'
    u_eqn_type = 'vector_advection_form'

    # ------------------------------------------------------------------------ #
    # Set up model objects
    # ----------------------------- ------------------------------------------- #

    #print(f"Ensemble size: {my_ensemble.size}, Rank: {my_ensemble.rank}, Sub-communicator size: {my_ensemble.comm.size}, Sub-communicator rank: {my_ensemble.comm.rank}")
    # print(f"Running with M={M}, k={k}")
    # print(f" my_ensemble.ensemble_comm.size: {my_ensemble.ensemble_comm.size}, my_ensemble.ensemble_comm.rank: {my_ensemble.ensemble_comm.rank}")
    # Domain
    mesh = GeneralCubedSphereMesh(radius, ncells_per_edge, degree=2)
    domain = Domain(mesh, dt, hdiv_family, degree)

    # Equation
    xyz = SpatialCoordinate(mesh)
    parameters = ShallowWaterParameters(mesh, H=h0)
    eqns = ShallowWaterEquations(
        domain, parameters, u_transport_option=u_eqn_type
    )

    # I/O and diagnostics
    output = OutputParameters(
        dirname=dirname, dumpfreq=dumpfreq, dump_nc=True, dumplist=['u', 'D'],
        checkpoint=True, checkpoint_method="checkpointfile", chkptfreq=dumpfreq
    )
    diagnostic_fields = [
        RelativeVorticity(), ZonalComponent('u'), MeridionalComponent('u')
    ]
    io = IO(domain, output, diagnostic_fields=diagnostic_fields)

    # Transport schemes
    eqns = split_continuity_form(eqns)
    transport_methods = [
        DGUpwind(eqns, "u"),
        DGUpwind(eqns, "D")
    ]
    eqns.label_terms(lambda t:  not any(t.has_label(time_derivative, transport)), implicit)
    eqns.label_terms(lambda t:  t.has_label(transport), explicit)
    linear_solver_parameters = {'snes_type': 'ksponly',
                            'ksp_rtol': 1e-5,
                            'ksp_rtol': 1e-7,
                            'ksp_type': 'cg',
                            'pc_type': 'bjacobi',
                            'sub_pc_type': 'ilu'}
    # Time stepper
    # Removed duplicate/overwritten nonlinear_solver_parameters assignment
    nonlinear_solver_parameters=  {
            "snes_converged_reason": None,
            'snes_type': 'newtontr',
            'ksp_type': 'preonly',
            'mat_type': 'aij',
            'pc_type': 'python',
            "snes_atol": 1e-5,
            "snes_rtol": 1e-5,
            "snes_monitor": None,
            'pc_python_type': 'firedrake.HybridizationPC',  # Uses Firedrake's
            'hybridization': {                              # hybridization PC
                'ksp_type': 'gmres',
                "ksp_converged_reason": None,
                "ksp_monitor_true_residual": None,
                'pc_type': 'gamg',  # AMG for trace system
                'ksp_rtol': 1e-8,
                'mg_levels': {
                    'ksp_type': 'chebyshev',
                    'ksp_max_it': 2,
                    'pc_type': 'bjacobi',
                    'sub_pc_type': 'ilu'
                }
            }
        }
    settings = {
            'snes_type': 'newtonls',
            'snes_max_it': 50,
            'snes_atol': 1e-4,
            'snes_rtol': 1e-4,
            
            'snes_monitor': None,
            'snes_converged_reason': None,
            'ksp_type': 'preonly',
            'mat_type': 'aij',
            'pc_type': 'python',
            'pc_python_type': 'firedrake.HybridizationPC',  # Uses Firedrake's
                'hybridization': {                              # hybridization PC
                    'ksp_type': 'gmres',
                    'ksp_max_it': 200,
                    'ksp_converged_reason': None,
                    'pc_type': 'gamg',  # AMG for trace system
                    'ksp_rtol': 1e-8,
                    'mg_levels': {
                        'ksp_type': 'chebyshev',
                        'ksp_max_it': 2,
                        'pc_type': 'bjacobi',
                        'sub_pc_type': 'ilu'
                    }
                }
        }
    settings = {
        'snes_type': 'newtonls',
        'snes_max_it': 50,
        'snes_atol': 1e-4,
        'snes_rtol': 1e-4,
        
        'snes_monitor': None,
        'snes_converged_reason': None,
        "mat_type": "aij",
        "ksp_type": "gmres",
        "ksp_converged_reason": None,
        "ksp_atol": 1e-5,
        "ksp_rtol": 1e-5,
        "ksp_max_it": 400,
        "pc_type": "python",
        "pc_python_type": "firedrake.AssembledPC",
        "assembled_pc_star_sub_sub_pc_type": "lu",
        "assembled_pc_type": "python",
        "assembled_pc_python_type": "firedrake.ASMStarPC",
        "assembled_pc_star_construct_dim": 0,
        "assembled_pc_star_sub_sub_pc_factor_mat_ordering_type": "rcm",
        "assembled_pc_star_sub_sub_pc_factor_reuse_ordering": None,
        "assembled_pc_star_sub_sub_pc_factor_reuse_fill": None,
        "assembled_pc_star_sub_sub_pc_factor_fill": 1.2
    }
    settings = {
        "snes_type": "newtonls",
        "mat_type": "aij",
        "snes_atol": 1e-7,
        "snes_rtol": 1e-6,
        "ksp_atol": 1e-7,
        "ksp_rtol": 1e-6,
        "snes_converged_reason": None,
        "snes_monitor": None,
        "ksp_type": "gmres",
        "ksp_max_it": 100,
        "ksp_gmres_restart": 30,
        "ksp_converged_reason": None,
        "ksp_monitor_true_residual": None,

        "pc_type": "python",
        "pc_python_type": "firedrake.AssembledPC",

        "assembled_pc_type": "python",
        "assembled_pc_python_type": "firedrake.ASMStarPC",
        "assembled_pc_star_construct_dim": 0,

        "assembled_pc_star_sub_sub_pc_type": "lu",
    }
    settings = {
        "snes_type": "newtonls",
        "td_lag_rebuild": 5,
        "mat_type": "aij",
        "snes_atol": 1e-7,
        "snes_rtol": 1e-6,
        "ksp_atol": 1e-7,
        "ksp_rtol": 1e-6,
        "ksp_type": "gmres",
        "ksp_norm_type": "unpreconditioned",
        "snes_converged_reason": None,
        "snes_monitor": None,
        "ksp_type": "gmres",
        "ksp_max_it": 100,
        "ksp_gmres_restart": 30,
        "ksp_converged_reason": None,
        "ksp_monitor_true_residual": None,

        "pc_type": "python",
        "pc_python_type": "firedrake.AssembledPC",

        "assembled_pc_type": "python",
        "assembled_pc_python_type": "firedrake.ASMStarPC",
        "assembled_pc_star_construct_dim": 0,

        "assembled_pc_star_sub_sub_pc_type": "lu",
    }
    tols = build_sweep_tolerances(
        K=k,
        final_atol=1e-6,          # matches ARK4's effective absolute convergence
        initial_factor=10**(k-2), # one decade per sweep
        rtol_scale=1.0,          # rtol = 1e-3, won't trigger before atol
        ksp_scale=1.0
    )
    #scheme = IMEX_Euler3(domain, subcycling_options=subcycling_opts)
    base_scheme = IMEX_Euler(domain, nonlinear_solver_parameters=settings, linear_solver_parameters=linear_solver_parameters)
    node_type = "LEGENDRE"
    qdelta_exp = "FE"

    # scheme =SDC(base_scheme, domain, M, k, quad_type, node_type, qdelta_imp,
    #                     qdelta_exp,final_update=False,
    #                     nonlinear_solver_parameters=settings,
    #                     linear_solver_parameters=linear_solver_parameters, initial_guess="copy")
    scheme =SDC(base_scheme, domain, M, k, quad_type, node_type, qdelta_imp,
                        qdelta_exp,final_update=final_update, formulation="Z2N",
                        nonlinear_solver_parameters=settings,
                        linear_solver_parameters=linear_solver_parameters, initial_guess="copy", sweep_tols=tols)
    stepper = Timestepper(eqns, scheme, io, transport_methods )
    # ------------------------------------------------------------------------ #
    # Initial conditions
    # ------------------------------------------------------------------------ #

    u0_field = stepper.fields("u")
    D0_field = stepper.fields("D")

    # Parameters
    g = parameters.g
    Omega = parameters.Omega

    lon, lat, _ = lonlatr_from_xyz(xyz[0], xyz[1], xyz[2])

    # Initialise the velocity field from streamfunction
    CG2 = FunctionSpace(mesh, 'CG', 2)
    psi = Function(CG2)
    psiexpr = (
        -radius**2 * w * sin(lat)
        + radius**2 * K * cos(lat)**R * sin(lat) * cos(R*lon)
    )
    psi.interpolate(psiexpr)
    uexpr = domain.perp(grad(psi))

    # Depth field
    A = (
        (w / 2) * (2 * Omega + w) * cos(lat)**2
        + 0.25 * K**2 * cos(lat)**(2 * R) * (
            (R + 1) * cos(lat)**2 + (2*R**2 - R - 2) - 2*R**2 * cos(lat)**(-2)
        )
    )
    B_frac = (2 * (Omega + w) * K) / ((R + 1) * (R + 2))
    B = B_frac * cos(lat)**R * ((R**2 + 2 * R + 2) - (R + 1)**2 * cos(lat)**2)
    C = (1 / 4) * K**2 * cos(lat)**(2 * R) * ((R + 1)*cos(lat)**2 - (R + 2))
    Dexpr = h0 * g + radius**2 * (A + B*cos(lon*R) + C * cos(2 * R * lon))

    # Obtain fields
    u0_field.project(uexpr)
    D0_field.interpolate(Dexpr / g)

    # Set reference profiles
    Dbar = Function(D0_field.function_space()).assign(D0_field)
    stepper.set_reference_profiles([('D', Dbar)])

    # ------------------------------------------------------------------------ #
    # Run
    # ------------------------------------------------------------------------ #
    start_time = MPI.Wtime()
    stepper.run(t=0, tmax=tmax)
    end_time = MPI.Wtime()
    ksp_its = stepper.scheme.total_ksp_its

    if COMM_WORLD.rank == 0:
        ncores_total = COMM_WORLD.size
        elapsed_s = end_time - start_time
        print(
            "RESULT,"
            f"scheme=SDC,"
            f"dt_s={dt:.6f},"
            f"tmax_s={tmax:.6f},"
            f"ncells_per_edge={ncells_per_edge},"
            f"elapsed_s={elapsed_s:.6f},"
            f"ncores_total={ncores_total},"
            f"ncores_spatial={ncores_total},"
            f"ncores_temporal=1,"
            f"M={M},"
            f"k={k},"
            f"qdelta_imp={qdelta_imp},"
            f"quad_type={quad_type},"
            f"ksp_its={ksp_its}"
        )



# ---------------------------------------------------------------------------- #
# MAIN
# ---------------------------------------------------------------------------- #


if __name__ == "__main__":

    parser = ArgumentParser(
        description=__doc__,
        formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--ncells_per_edge',
        help="The number of cells per edge of cubed sphere panel",
        type=int,
        default=williamson_6_defaults['ncells_per_edge']
    )
    parser.add_argument(
        '--dt',
        help="The time step in seconds.",
        type=float,
        default=williamson_6_defaults['dt']
    )
    parser.add_argument(
        "--tmax",
        help="The end time for the simulation in seconds.",
        type=float,
        default=williamson_6_defaults['tmax']
    )
    parser.add_argument(
        '--dumpfreq',
        help="The frequency at which to dump field output.",
        type=int,
        default=williamson_6_defaults['dumpfreq']
    )
    parser.add_argument(
        '--dirname',
        help="The name of the directory to write to.",
        type=str,
        default=williamson_6_defaults['dirname']
    )
    parser.add_argument(
        '--M',
        help="The number of SDC nodes.",
        type=int,
        default=williamson_6_defaults['M']
    )
    parser.add_argument(
        '--k',
        help="The number of SDC iterations.",
        type=int,
        default=williamson_6_defaults['k']
    )
    parser.add_argument(
        '--qdelta_imp',
        help="The implicit QDelta sweeper type (e.g. 'LU', 'BE').",
        type=str,
        default=williamson_6_defaults['qdelta_imp']
    )
    parser.add_argument(
        '--quad_type',
        help="The SDC node/quadrature type (e.g. 'GAUSS', 'RADAU-RIGHT').",
        type=str,
        default=williamson_6_defaults['quad_type']
    )
    parser.add_argument(
        '--final_update',
        help="Whether to apply the final SDC update step.",
        type=str2bool,
        default=williamson_6_defaults['final_update']
    )
    args, unknown = parser.parse_known_args()

    williamson_6(**vars(args))