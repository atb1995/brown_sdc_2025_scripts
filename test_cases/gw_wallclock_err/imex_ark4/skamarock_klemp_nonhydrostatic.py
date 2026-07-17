"""
This example uses the non-linear compressible Euler equations to solve the
vertical slice gravity wave test case of Skamarock and Klemp, 1994:
``Efficiency and Accuracy of the Klemp-Wilhelmson Time-Splitting Technique'',
MWR.

The domain is smaller than the "hydrostatic" gravity wave test, so that there
is difference between the hydrostatic and non-hydrostatic solutions. The test
can be run with and without a hydrostatic switch.

Potential temperature is transported using SUPG, and the degree 1 elements are
used.
"""
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import itertools
from firedrake import (
    as_vector, SpatialCoordinate, PeriodicIntervalMesh, ExtrudedMesh, exp, sin,
    PETSc, Function, pi, COMM_WORLD, sqrt
)
import numpy as np
from gusto import (
    Domain, IO, OutputParameters, TRBDF2QuasiNewton, SemiImplicitQuasiNewton,
    DGUpwind, logger, EmbeddedDGOptions, Perturbation, CompressibleParameters,
    CompressibleEulerEquations, HydrostaticCompressibleEulerEquations,
    compressible_hydrostatic_balance, RungeKuttaFormulation, SubcyclingOptions, 
    RK4, Timestepper, vertical_transport, horizontal_transport, split_continuity_form, SUPGOptions, SplitDGUpwind,
    coriolis, transport, time_derivative, implicit, explicit, split_hv_advective_form, divergence, pressure_gradient, gravity,
    IMEXRungeKutta
)
import time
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
    'timestepper': 'SIQN'
}


def skamarock_klemp_nonhydrostatic(
        ncolumns=skamarock_klemp_nonhydrostatic_defaults['ncolumns'],
        nlayers=skamarock_klemp_nonhydrostatic_defaults['nlayers'],
        dt=skamarock_klemp_nonhydrostatic_defaults['dt'],
        tmax=skamarock_klemp_nonhydrostatic_defaults['tmax'],
        dumpfreq=skamarock_klemp_nonhydrostatic_defaults['dumpfreq'],
        dirname=skamarock_klemp_nonhydrostatic_defaults['dirname'],
        hydrostatic=skamarock_klemp_nonhydrostatic_defaults['hydrostatic'],
        timestepper=skamarock_klemp_nonhydrostatic_defaults['timestepper']
):

    # ------------------------------------------------------------------------ #
    # Test case parameters
    # ------------------------------------------------------------------------ #

    domain_width = 3.0e5      # Width of domain (m)
    domain_height = 1.0e4     # Height of domain (m)
    Tsurf = 300.              # Temperature at surface (K)
    wind_initial = 20.        # Initial wind in x direction (m/s)
    pert_width = 5.0e3        # Width parameter of perturbation (m)
    deltaTheta = 1.0e-2       # Magnitude of theta perturbation (K)
    N = 0.01                  # Brunt-Vaisala frequency (1/s)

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

    # Domain -- 3D volume mesh
    base_mesh = PeriodicIntervalMesh(ncolumns, domain_width)
    mesh = ExtrudedMesh(base_mesh, nlayers, layer_height=domain_height/nlayers)
    domain = Domain(mesh, dt, "CG", element_order)

    # Equation
    parameters = CompressibleParameters(mesh)
    if hydrostatic:
        eqns = HydrostaticCompressibleEulerEquations(domain, parameters)
    else:
        eqns = CompressibleEulerEquations(domain, parameters, u_transport_option="vector_advection_form")

    # I/O
    points_x = np.linspace(0., domain_width, 100)
    points_z = [domain_height/2.]
    points = np.array([p for p in itertools.product(points_x, points_z)])

    # Adjust default directory name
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

    # Transport schemes
    # We include subcycling here for test coverage,
    # it is not necessary to subcycle for this test case!
    # subcycling_options = SubcyclingOptions(subcycle_by_courant=0.25)
    # theta_opts = EmbeddedDGOptions()
    # transported_fields = [
    #     SSPRK3(domain, "u", subcycling_options=subcycling_options),
    #     SSPRK3(
    #         domain, "rho", subcycling_options=subcycling_options,
    #         rk_formulation=RungeKuttaFormulation.linear
    #     ),
    #     SSPRK3(
    #         domain, "theta", subcycling_options=subcycling_options,
    #         options=theta_opts
    #     )
    # ]
    eqns = split_continuity_form(eqns)
    eqns = split_hv_advective_form(eqns, "rho")
    eqns = split_hv_advective_form(eqns, "theta")
    opts =SUPGOptions(suboptions={"theta": [transport]})
    transport_methods = [DGUpwind(eqns, "u"),
                    SplitDGUpwind(eqns, "rho"),
                    SplitDGUpwind(eqns, "theta", ibp=SUPGOptions.ibp)]

    nl_solver_parameters = {
    "snes_converged_reason": None,
    "snes_lag_preconditioner_persists":None,
    "snes_lag_preconditioner":-2,
    "snes_lag_jacobian": -2,
    "snes_lag_jacobian_persists": None,
    'ksp_ew': None,
    'ksp_ew_version': 1,
    "ksp_ew_threshold": 1e-2,
    "ksp_ew_rtol0": 1e-3,
    "mat_type": "aij",
    "ksp_type": "gmres",
    "ksp_converged_reason": None,
    "ksp_atol": 1e-4,
    "ksp_rtol": 1e-4,
    "snes_atol": 1e-4,
    "snes_rtol": 1e-4,
    "ksp_max_it": 400,
    "pc_type": "python",
    "pc_python_type": "firedrake.AssembledPC","assembled": {
        "pc_type": "python",
        "pc_python_type": "firedrake.ASMStarPC",
        "pc_star": {
            "construct_dim": 0,
            "sub_sub": {
                "pc_type": "lu",
                "pc_factor_mat_ordering_type": "rcm",
                "pc_factor_reuse_ordering": None,
                "pc_factor_reuse_fill": None,
                "pc_factor_fill": 1.2
            }
        },
    },}
    settings = {
        "snes_type": "newtonls",
        "td_lag_rebuild": 5,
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
    linear_solver_parameters = {'snes_type': 'ksponly',
                            'ksp_rtol': 1e-5,
                            'ksp_rtol': 1e-7,
                            'ksp_type': 'cg',
                            'pc_type': 'bjacobi',
                            'sub_pc_type': 'ilu'}
    eqns.label_terms(lambda t: not any(t.has_label(time_derivative, transport)), implicit)
    eqns.label_terms(lambda t: t.has_label(transport) and t.has_label(horizontal_transport), explicit)
    eqns.label_terms(lambda t: t.has_label(transport) and t.has_label(vertical_transport), implicit)
    eqns.label_terms(lambda t: t.has_label(transport) and not any(t.has_label(horizontal_transport, vertical_transport)), explicit)
    butcher_imp=np.array(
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
            [82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4]
        ],
        dtype=float,
    )
    butcher_exp=np.array(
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
            [82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4]
            
        ],
        dtype=float,
    )
    # b_imp=np.array([82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4]),
    # b_exp=np.array([82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4]),
    # butcher_imp = np.vstack([A_imp, b_imp.reshape(1, -1)])
    # butcher_exp = np.vstack([A_exp, b_exp.reshape(1, -1)])

    scheme = IMEXRungeKutta(domain, options=opts, butcher_imp=butcher_imp, butcher_exp=butcher_exp, nonlinear_solver_parameters=settings, linear_solver_parameters=linear_solver_parameters)
    stepper = Timestepper(eqns, scheme, io, transport_methods )


    # # Linear solver
    # # The use of advective-then-flux formulation and 2x2 Quasi-Newton iterations
    # # requires tau values to take implicit values for rho and theta
    # tau_values = {'rho': 1.0, 'theta': 1.0}
    # if hydrostatic and timestepper == 'TR-BDF2':
    #     raise ValueError('Hydrostatic equations not implmented for TR-BDF2')

    # # Time stepper
    # if timestepper == 'TR-BDF2':
    #     stepper = TRBDF2QuasiNewton(
    #         eqns, io, transported_fields, transport_methods,
    #         gamma=gamma, tau_values_tr=tau_values, tau_values_bdf=tau_values
    #     )

    # elif timestepper == 'SIQN':
    #     stepper = SemiImplicitQuasiNewton(
    #         eqns, io, transported_fields, transport_methods, alpha=alpha, tau_values=tau_values
    #     )
    # ------------------------------------------------------------------------ #
    # Initial conditions
    # ------------------------------------------------------------------------ #

    u0 = stepper.fields("u")
    rho0 = stepper.fields("rho")
    theta0 = stepper.fields("theta")

    # spaces
    Vt = domain.spaces("theta")
    Vr = domain.spaces("DG")

    # Thermodynamic constants required for setting initial conditions
    # and reference profiles
    g = parameters.g

    x, z = SpatialCoordinate(mesh)

    # N^2 = (g/theta)dtheta/dz => dtheta/dz = theta N^2g => theta=theta_0exp(N^2gz)
    thetab = Tsurf*exp(N**2*z/g)

    theta_b = Function(Vt).interpolate(thetab)
    rho_b = Function(Vr)

    # Calculate hydrostatic exner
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
    scheme_name = "IMEX_ARK4"
    dt_val = dt
    tmax_val = tmax
    ncells = ncolumns
    elapsed_s = end_time - start_time
    ksp_its = stepper.scheme.total_ksp_its
    print(
        "RESULT,"
        f"scheme={scheme_name},"
        f"dt_s={dt_val:.6f},"
        f"tmax_s={tmax_val:.6f},"
        f"ncells_per_edge={ncells},"
        f"elapsed_s={elapsed_s:.6f},"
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
        '--ncolumns',
        help="The number of columns in the vertical slice mesh.",
        type=int,
        default=skamarock_klemp_nonhydrostatic_defaults['ncolumns']
    )
    parser.add_argument(
        '--nlayers',
        help="The number of layers for the mesh.",
        type=int,
        default=skamarock_klemp_nonhydrostatic_defaults['nlayers']
    )
    parser.add_argument(
        '--dt',
        help="The time step in seconds.",
        type=float,
        default=skamarock_klemp_nonhydrostatic_defaults['dt']
    )
    parser.add_argument(
        "--tmax",
        help="The end time for the simulation in seconds.",
        type=float,
        default=skamarock_klemp_nonhydrostatic_defaults['tmax']
    )
    parser.add_argument(
        '--dumpfreq',
        help="The frequency at which to dump field output.",
        type=int,
        default=skamarock_klemp_nonhydrostatic_defaults['dumpfreq']
    )
    parser.add_argument(
        '--dirname',
        help="The name of the directory to write to.",
        type=str,
        default=skamarock_klemp_nonhydrostatic_defaults['dirname']
    )
    parser.add_argument(
        '--hydrostatic',
        help=(
            "Whether to use the hydrostatic switch to emulate the "
            + "hydrostatic equations. Otherwise use the full non-hydrostatic"
            + "equations."
        ),
        action="store_true",
        default=skamarock_klemp_nonhydrostatic_defaults['hydrostatic']
    )
    parser.add_argument(
        '--timestepper',
        help='Which time stepper to use, takes SIQN or TR-BDF2',
        type=str,
        choices=['SIQN', 'TR-BDF2'],
        default=skamarock_klemp_nonhydrostatic_defaults['timestepper']
    )
    args, unknown = parser.parse_known_args()

    skamarock_klemp_nonhydrostatic(**vars(args))
