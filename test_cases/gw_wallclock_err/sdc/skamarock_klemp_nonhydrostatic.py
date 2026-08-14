"""
This example uses the non-linear compressible Euler equations to solve the
vertical slice gravity wave test case of Skamarock and Klemp, 1994:
``Efficiency and Accuracy of the Klemp-Wilhelmson Time-Splitting Technique'',
MWR.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from solver_settings import get_solver_settings, build_sdc_sweep_tols, get_linear_solver_settings

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import itertools
from firedrake import (
    as_vector, SpatialCoordinate, PeriodicIntervalMesh, ExtrudedMesh, exp, sin,
    PETSc, Function, pi, COMM_WORLD, sqrt, Ensemble
)
import numpy as np
import time
from gusto import (
    Domain, IO, OutputParameters, TRBDF2QuasiNewton, SemiImplicitQuasiNewton,
    DGUpwind, logger, EmbeddedDGOptions, Perturbation, CompressibleParameters,
    CompressibleEulerEquations, HydrostaticCompressibleEulerEquations,
    compressible_hydrostatic_balance, RungeKuttaFormulation, SubcyclingOptions,
    RK4, Timestepper, vertical_transport, horizontal_transport, split_continuity_form,
    coriolis, transport, time_derivative, implicit, explicit, split_hv_advective_form, divergence, pressure_gradient, gravity,
    SDC, IMEX_Euler, ForwardEuler, SSPRK3, SUPGOptions, SplitDGUpwind
)
from mpi4py import MPI
PETSc.Sys.popErrorHandler()

skamarock_klemp_nonhydrostatic_defaults = {
    'ncolumns': 150,
    'nlayers': 10,
    'dt': 6.0,
    'tmax': 3000.,
    'dumpfreq': 250,
    'dirname': 'skamarock_klemp_nonhydrostatic',
    'hydrostatic': False,
    'timestepper': 'SIQN',
    'M': 3,
    'k': 2,
    'qdelta_imp': 'LU',
    'quad_type': 'GAUSS',
    'final_update': True
}

def skamarock_klemp_nonhydrostatic(
        ncolumns=skamarock_klemp_nonhydrostatic_defaults['ncolumns'],
        nlayers=skamarock_klemp_nonhydrostatic_defaults['nlayers'],
        dt=skamarock_klemp_nonhydrostatic_defaults['dt'],
        tmax=skamarock_klemp_nonhydrostatic_defaults['tmax'],
        dumpfreq=skamarock_klemp_nonhydrostatic_defaults['dumpfreq'],
        dirname=skamarock_klemp_nonhydrostatic_defaults['dirname'],
        hydrostatic=skamarock_klemp_nonhydrostatic_defaults['hydrostatic'],
        timestepper=skamarock_klemp_nonhydrostatic_defaults['timestepper'],
        M=skamarock_klemp_nonhydrostatic_defaults['M'],
        k=skamarock_klemp_nonhydrostatic_defaults['k'],
        qdelta_imp=skamarock_klemp_nonhydrostatic_defaults['qdelta_imp'],
        quad_type=skamarock_klemp_nonhydrostatic_defaults['quad_type'],
        final_update=skamarock_klemp_nonhydrostatic_defaults['final_update']
):

    # ------------------------------------------------------------------------ #
    # Test case parameters
    # ------------------------------------------------------------------------ #

    domain_width = 3.0e5
    domain_height = 1.0e4
    Tsurf = 300.
    wind_initial = 20.
    pert_width = 5.0e3
    deltaTheta = 1.0e-2
    N = 0.01

    # ------------------------------------------------------------------------ #
    # Our settings for this set up
    # ------------------------------------------------------------------------ #

    element_order = 1

    if timestepper == 'TR-BDF2':
        gamma = (1-sqrt(2)/2)
    else:
        alpha = 0.5

    # ------------------------------------------------------------------------ #
    # Set up model objects
    # ------------------------------------------------------------------------ #

    base_mesh = PeriodicIntervalMesh(ncolumns, domain_width)
    mesh = ExtrudedMesh(base_mesh, nlayers, layer_height=domain_height/nlayers)
    domain = Domain(mesh, dt, "CG", element_order)

    parameters = CompressibleParameters(mesh)
    if hydrostatic:
        eqns = HydrostaticCompressibleEulerEquations(domain, parameters)
    else:
        eqns = CompressibleEulerEquations(domain, parameters, u_transport_option="vector_advection_form")

    points_x = np.linspace(0., domain_width, 100)
    points_z = [domain_height/2.]
    points = np.array([p for p in itertools.product(points_x, points_z)])

    if hydrostatic and dirname == skamarock_klemp_nonhydrostatic_defaults['dirname']:
        dirname = f'hyd_switch_{dirname}'
    if timestepper == 'TR-BDF2' and (
        dirname == skamarock_klemp_nonhydrostatic_defaults['dirname']
        or dirname == f'hyd_switch_{skamarock_klemp_nonhydrostatic_defaults["dirname"]}'
    ):
        dirname = f'{dirname}_trbdf2'

    output = OutputParameters(dirname=dirname,
                    dumpfreq=dumpfreq,
                    checkpoint=True,
                    dump_nc=True,
                    dump_vtus=False,
                    checkpoint_method="checkpointfile",
                    chkptfreq=dumpfreq,
                    dumplist=['u','theta','rho'])

    diagnostic_fields = [Perturbation('theta')]
    io = IO(domain, output, diagnostic_fields=diagnostic_fields)

    eqns = split_continuity_form(eqns)
    eqns = split_hv_advective_form(eqns, "rho")
    eqns = split_hv_advective_form(eqns, "theta")
    opts = SUPGOptions(suboptions={"theta": [transport]})
    transport_methods = [DGUpwind(eqns, "u"),
                         SplitDGUpwind(eqns, "rho"),
                         SplitDGUpwind(eqns, "theta", ibp=SUPGOptions.ibp)]

    solver_parameters = get_solver_settings(construct_dim=0, base_rtol=1e-6, negligible_atol=1e-7)
    linear_solver_parameters = get_linear_solver_settings()
    eqns.label_terms(lambda t: not any(t.has_label(time_derivative, transport)), implicit)
    eqns.label_terms(lambda t: t.has_label(transport) and t.has_label(horizontal_transport), explicit)
    eqns.label_terms(lambda t: t.has_label(transport) and t.has_label(vertical_transport), implicit)
    eqns.label_terms(lambda t: t.has_label(transport) and not any(t.has_label(horizontal_transport, vertical_transport)), explicit)
    sweep_tols = build_sdc_sweep_tols(k)

    base_scheme = IMEX_Euler(domain, options=opts, nonlinear_solver_parameters=solver_parameters,
                             linear_solver_parameters=linear_solver_parameters)
    node_type = "LEGENDRE"
    qdelta_exp = "FE"

    scheme = SDC(base_scheme, domain, M, k, quad_type, node_type, qdelta_imp,
                 qdelta_exp, final_update=final_update, formulation="Z2N",
                 nonlinear_solver_parameters=solver_parameters,
                 linear_solver_parameters=linear_solver_parameters,
                 initial_guess="copy", sweep_tols=sweep_tols)
    stepper = Timestepper(eqns, scheme, io, transport_methods)

    # ------------------------------------------------------------------------ #
    # Initial conditions
    # ------------------------------------------------------------------------ #

    u0 = stepper.fields("u")
    rho0 = stepper.fields("rho")
    theta0 = stepper.fields("theta")

    Vt = domain.spaces("theta")
    Vr = domain.spaces("DG")

    g = parameters.g
    x, z = SpatialCoordinate(mesh)

    thetab = Tsurf*exp(N**2*z/g)
    theta_b = Function(Vt).interpolate(thetab)
    rho_b = Function(Vr)

    compressible_hydrostatic_balance(eqns, theta_b, rho_b)

    theta_pert = (
        deltaTheta * sin(pi*z/domain_height)
        / (1 + (x - domain_width/2)**2 / pert_width**2)
    )
    theta0.interpolate(theta_b + theta_pert)
    rho0.assign(rho_b)
    u0.project(as_vector([wind_initial, 0.0]))

    stepper.set_reference_profiles([('rho', rho_b), ('theta', theta_b)])

    # ------------------------------------------------------------------------ #
    # Run
    # ------------------------------------------------------------------------ #

    start_time = MPI.Wtime()
    stepper.run(t=0, tmax=tmax)
    end_time = MPI.Wtime()

    ksp_its = stepper.scheme.total_ksp_its
    snes_its = stepper.scheme.total_snes_its

    if COMM_WORLD.rank == 0:
        ncores_total = COMM_WORLD.size
        elapsed_s = end_time - start_time
        print(
            "RESULT,"
            f"scheme=SDC,"
            f"dt_s={dt:.6f},"
            f"tmax_s={tmax:.6f},"
            f"ncells_per_edge={ncolumns},"
            f"elapsed_s={elapsed_s:.6f},"
            f"ncores_total={ncores_total},"
            f"ncores_spatial={ncores_total},"
            f"ncores_temporal=1,"
            f"M={M},"
            f"k={k},"
            f"qdelta_imp={qdelta_imp},"
            f"ksp_its={ksp_its},"
            f"snes_its={snes_its}"
        )


# ---------------------------------------------------------------------------- #
# MAIN
# ---------------------------------------------------------------------------- #

if __name__ == "__main__":

    parser = ArgumentParser(
        description=__doc__,
        formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--ncolumns', type=int,
                        default=skamarock_klemp_nonhydrostatic_defaults['ncolumns'])
    parser.add_argument('--nlayers', type=int,
                        default=skamarock_klemp_nonhydrostatic_defaults['nlayers'])
    parser.add_argument('--dt', type=float,
                        default=skamarock_klemp_nonhydrostatic_defaults['dt'])
    parser.add_argument('--tmax', type=float,
                        default=skamarock_klemp_nonhydrostatic_defaults['tmax'])
    parser.add_argument('--dumpfreq', type=int,
                        default=skamarock_klemp_nonhydrostatic_defaults['dumpfreq'])
    parser.add_argument('--dirname', type=str,
                        default=skamarock_klemp_nonhydrostatic_defaults['dirname'])
    parser.add_argument('--hydrostatic', action="store_true",
                        default=skamarock_klemp_nonhydrostatic_defaults['hydrostatic'])
    parser.add_argument('--timestepper', type=str, choices=['SIQN', 'TR-BDF2'],
                        default=skamarock_klemp_nonhydrostatic_defaults['timestepper'])
    parser.add_argument('--M', type=int,
                        default=skamarock_klemp_nonhydrostatic_defaults['M'])
    parser.add_argument('--k', type=int,
                        default=skamarock_klemp_nonhydrostatic_defaults['k'])
    parser.add_argument('--qdelta_imp', type=str, choices=['BE', 'LU'],
                        default=skamarock_klemp_nonhydrostatic_defaults['qdelta_imp'],
                        help='Implicit QDelta matrix type for SDC (BE or LU)')
    parser.add_argument('--quad_type', type=str, choices=['GAUSS', 'RADAU-RIGHT'],
                        default=skamarock_klemp_nonhydrostatic_defaults['quad_type'],
                        help='Quadrature type for SDC (GAUSS or RADAU-RIGHT)')
    parser.add_argument('--final_update', action="store_true",
                        default=skamarock_klemp_nonhydrostatic_defaults['final_update'],
                        help='Whether to perform a final update in SDC')
    args, unknown = parser.parse_known_args()

    skamarock_klemp_nonhydrostatic(**vars(args))