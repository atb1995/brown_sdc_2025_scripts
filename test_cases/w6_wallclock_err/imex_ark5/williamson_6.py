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
from qmat.qcoeff.butcher import ARK548L2SAESDIRK2, ARK548L2SAERK2, ARK324L2SAERK, ARK324L2SAESDIRK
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
        "mat_type": "aij",
        "ksp_atol": 1e7,
        "ksp_rtol": 1e-4,
        "snes_atol": 1e7,
        "snes_rtol": 1e-4,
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
        "assembled_pc_star_sub_sub_pc_factor_mat_ordering_type": "rcm",
        "assembled_pc_star_sub_sub_pc_factor_reuse_ordering": None,
        "assembled_pc_star_sub_sub_pc_factor_reuse_fill": None,
        "assembled_pc_star_sub_sub_pc_factor_fill": 1.2
    }
    linear_solver_parameters = {
        'snes_type': 'ksponly',
        'ksp_rtol': 1e-7,
        'ksp_type': 'cg',
        'pc_type': 'bjacobi',
        'sub_pc_type': 'ilu'
    }

    eqns.label_terms(lambda t: t.has_label(transport), explicit)
    eqns.label_terms(lambda t: not t.has_label(time_derivative) and not t.has_label(explicit), implicit)

    dirk = ARK548L2SAESDIRK2()
    erk = ARK548L2SAERK2()

    A_imp  = dirk.A
    A_exp  = erk.A
    b_imp = dirk.b
    b_exp = erk.b
    b_imp_row = b_imp.reshape(1, -1)
    b_exp_row = b_exp.reshape(1, -1)
    butcher_imp = np.vstack([A_imp, b_imp_row])
    butcher_exp = np.vstack([A_exp, b_exp_row])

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
    scheme_name = "IMEX_ARK5"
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