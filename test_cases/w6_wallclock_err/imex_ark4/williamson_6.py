"""
The Rossby-Haurwitz Wave test case (6) of Williamson et al. 1992.
"""
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from firedrake import (
    SpatialCoordinate, Constant, Function, sin, cos, FunctionSpace, grad,
    COMM_WORLD
)
from gusto import (
    Domain, IO, OutputParameters, GeneralCubedSphereMesh, RelativeVorticity,
    lonlatr_from_xyz, ShallowWaterEquations, ShallowWaterParameters,
    DGUpwind, ZonalComponent, MeridionalComponent,
    Timestepper, transport, time_derivative,
    implicit, explicit, split_continuity_form,
    IMEXRungeKutta, SDC, IMEX_Euler
)
from mpi4py import MPI
import numpy as np
williamson_6_defaults = {
    'ncells_per_edge': 32,
    'dt': 900.0,
    'tmax': 86400.,  # 1 day
    'dumpfreq': 96,
    'dirname': 'williamson_6',
    'M': 2,
    'k': 2,
    'qdelta_imp': 'LU',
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
):

    radius = 6371220.
    K = Constant(7.847e-6)
    w = K
    R = 4.
    h0 = 8000.

    degree = 1
    hdiv_family = 'RTCF'
    u_eqn_type = 'vector_advection_form'

    mesh = GeneralCubedSphereMesh(radius, ncells_per_edge, degree=2)
    domain = Domain(mesh, dt, hdiv_family, degree)

    xyz = SpatialCoordinate(mesh)
    parameters = ShallowWaterParameters(mesh, H=h0)
    eqns = ShallowWaterEquations(domain, parameters, u_transport_option=u_eqn_type)

    output = OutputParameters(
        dirname=dirname, dumpfreq=dumpfreq, dump_nc=True, dumplist=['u', 'D'],
        checkpoint=True, checkpoint_method="checkpointfile", chkptfreq=dumpfreq
    )
    diagnostic_fields = [
        RelativeVorticity(), ZonalComponent('u'), MeridionalComponent('u')
    ]
    io = IO(domain, output, diagnostic_fields=diagnostic_fields)

    eqns = split_continuity_form(eqns)
    transport_methods = [DGUpwind(eqns, "u"), DGUpwind(eqns, "D")]

    settings = {
        "snes_type": "newtonls",
        "mat_type": "aij",
        "snes_atol": 1e-5,
        "snes_rtol": 1e-6,
        "ksp_atol": 1e-5,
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
        "ksp_norm_type": "unpreconditioned",
        "ksp_type": "gmres",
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
    linear_solver_parameters = {
        'snes_type': 'ksponly',
        'ksp_rtol': 1e-7,
        'ksp_type': 'cg',
        'pc_type': 'bjacobi',
        'sub_pc_type': 'ilu'
    }
    # settings = {
    #         'snes_type': 'newtonls',
    #         'snes_max_it': 50,
    #         'snes_atol': 1e-4,
    #         'snes_rtol': 1e-4,

    #         'snes_monitor': None,
    #         'snes_converged_reason': None,
    #         'ksp_type': 'preonly',
    #         'mat_type': 'aij',
    #         'pc_type': 'python',
    #         'pc_python_type': 'firedrake.HybridizationPC',  # Uses Firedrake's
    #             'hybridization': {                              # hybridization PC
    #                 'ksp_type': 'gmres',
    #                 'ksp_max_it': 200,
    #                 'pc_type': 'gamg',  # AMG for trace system
    #                 'ksp_rtol': 1e-8,
    #                 'mg_levels': {
    #                     'ksp_type': 'chebyshev',
    #                     'ksp_max_it': 2,
    #                     'pc_type': 'bjacobi',
    #                     'sub_pc_type': 'ilu'
    #                 }
    #             }
    #     }


    eqns.label_terms(lambda t: t.has_label(transport), explicit)
    eqns.label_terms(lambda t: not t.has_label(time_derivative) and not t.has_label(explicit), implicit)

    A_imp=np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1 / 4, 1 / 4, 0, 0, 0, 0],
            [8611 / 62500, -1743 / 31250, 1 / 4, 0, 0, 0],
            [5012029 / 34652500, -654441 / 2922500, 174375 / 388108, 1 / 4, 0, 0],
            [
                15267082809 / 155376265600,
                -71443401 / 120774400,
                730878875 / 902184768,
                2285395 / 8070912,
                1 / 4,
                0,
            ],
            [82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4],
        ],
        dtype=float,
    )
    A_exp=np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1 / 2, 0, 0, 0, 0, 0],
            [13861 / 62500, 6889 / 62500, 0, 0, 0, 0],
            [
                -116923316275 / 2393684061468,
                -2731218467317 / 15368042101831,
                9408046702089 / 11113171139209,
                0,
                0,
                0,
            ],
            [
                -451086348788 / 2902428689909,
                -2682348792572 / 7519795681897,
                12662868775082 / 11960479115383,
                3355817975965 / 11060851509271,
                0,
                0,
            ],
            [
                647845179188 / 3216320057751,
                73281519250 / 8382639484533,
                552539513391 / 3454668386233,
                3354512671639 / 8306763924573,
                4040 / 17871,
                0,
            ],
        ],
        dtype=float,
    )
    b_imp=np.array([82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4])
    b_exp=np.array([82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4])
    butcher_imp = np.vstack([A_imp, b_imp.reshape(1, -1)])
    butcher_exp = np.vstack([A_exp, b_exp.reshape(1, -1)])

    scheme = IMEXRungeKutta(domain, butcher_imp=butcher_imp, butcher_exp=butcher_exp,nonlinear_solver_parameters=settings, linear_solver_parameters=linear_solver_parameters)
    stepper = Timestepper(eqns, scheme, io, transport_methods)

    # ------------------------------------------------------------------------ #
    # Initial conditions
    # ------------------------------------------------------------------------ #

    u0_field = stepper.fields("u")
    D0_field = stepper.fields("D")

    g = parameters.g
    Omega = parameters.Omega
    lon, lat, _ = lonlatr_from_xyz(xyz[0], xyz[1], xyz[2])

    CG2 = FunctionSpace(mesh, 'CG', 2)
    psi = Function(CG2)
    psiexpr = (
        -radius**2 * w * sin(lat)
        + radius**2 * K * cos(lat)**R * sin(lat) * cos(R*lon)
    )
    psi.interpolate(psiexpr)
    uexpr = domain.perp(grad(psi))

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

    u0_field.project(uexpr)
    D0_field.interpolate(Dexpr / g)

    Dbar = Function(D0_field.function_space()).assign(D0_field)
    stepper.set_reference_profiles([('D', Dbar)])

    # ------------------------------------------------------------------------ #
    # Run
    # ------------------------------------------------------------------------ #

    start_time = MPI.Wtime()
    stepper.run(t=0, tmax=tmax)
    end_time = MPI.Wtime()

    scheme_name = "IMEX_ARK4"
    dt_val = dt
    tmax_val = tmax
    ncells = ncells_per_edge
    elapsed_s = end_time - start_time
    ksp_its = stepper.scheme.total_ksp_its


    if COMM_WORLD.rank == 0:
        #elapsed_s = end_time - start_time
        print(
        "RESULT,"
        f"scheme={scheme_name},"
        f"dt_s={dt_val:.6f},"
        f"tmax_s={tmax_val:.6f},"
        f"ncells_per_edge={ncells},"
        f"elapsed_s={elapsed_s:.6f},"
        f"ksp_its={ksp_its}"
        )

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__,
                            formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('--ncells_per_edge', type=int,
                        default=williamson_6_defaults['ncells_per_edge'])
    parser.add_argument('--dt', type=float, default=williamson_6_defaults['dt'])
    parser.add_argument('--tmax', type=float, default=williamson_6_defaults['tmax'])
    parser.add_argument('--dumpfreq', type=int, default=williamson_6_defaults['dumpfreq'])
    parser.add_argument('--dirname', type=str, default=williamson_6_defaults['dirname'])
    parser.add_argument('--M', type=int, default=williamson_6_defaults['M'])
    parser.add_argument('--k', type=int, default=williamson_6_defaults['k'])
    parser.add_argument('--qdelta_imp', type=str, choices=['BE', 'LU'],
                        default=williamson_6_defaults['qdelta_imp'],
                        help='Implicit QDelta matrix type for SDC (BE or LU)')
    args, unknown = parser.parse_known_args()
    williamson_6(**vars(args))
