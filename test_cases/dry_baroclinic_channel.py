"""
The dry baroclinic wave in a channel from the appendix of Ullrich, Reed &
Jablonowski, 2015:
``Analytical initial conditions and an analysis of baroclinic instability waves
in f - and beta-plane 3D channel models'', QJRMS.

This test emulates a dry baroclinic wave in a channel.

The setup here is for the order 1 finite elements, in a 3D slice which is
periodic in the x direction but with rigid walls in the y direction.

A single time integrator is selected via --scheme:
    sdc          : FWSW-SDC, user-specified (M, k, quad_type)
    sdc33_gauss  : FWSW-SDC preset, (M, k, quad_type) = (3, 3, GAUSS)
    sdc22_gauss  : FWSW-SDC preset, (M, k, quad_type) = (2, 2, GAUSS)
    sdc22_radau  : FWSW-SDC preset, (M, k, quad_type) = (2, 2, RADAU-RIGHT)
    ark3         : IMEX ARK3 (Kennedy & Carpenter ARK3(2)4L[2]SA)
    ark4         : IMEX ARK4 (Kennedy & Carpenter ARK4(3)6L[2]SA)
    ssp3         : IMEX SSP3


"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from solver_settings import get_solver_settings, build_sdc_sweep_tols, get_linear_solver_settings

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from firedrake import (
    PeriodicRectangleMesh, ExtrudedMesh, SpatialCoordinate, conditional, cos,
    sin, pi, sqrt, ln, exp, Constant, Function, as_vector, errornorm, norm,
    COMM_WORLD, DistributedMeshOverlapType
)
from firedrake.fml import subject, drop
from gusto import (
    Domain, CompressibleParameters, WaterVapour, CloudWater,
    CompressibleEulerEquations, OutputParameters, IO, logger, SSPRK3,
    DGUpwind, SemiImplicitQuasiNewton, compressible_hydrostatic_balance,
    Perturbation, SaturationAdjustment, ForwardEuler, thermodynamics,
    Temperature, Exner, Pressure, SplitDGUpwind,
    time_derivative, transport, implicit, explicit, split_continuity_form,
    horizontal_transport, vertical_transport,
    SDC, IMEX_Euler, Timestepper, IMEX_SSP3, SpongeLayerParameters, IMEX_ARK2,
    XComponent, YComponent, ZComponent, ImplicitMidpoint, prognostic, coriolis,
    split_hv_advective_form, TrapeziumRule, IMEXRungeKutta, MixedFSLimiter,
    ThetaLimiter, SUPGOptions)
import numpy as np
from mpi4py import MPI

dry_baroclinic_channel_defaults = {
    'scheme': 'sdc33_gauss',   # see --scheme help for available presets
    'nx': 200,                 # number of columns in x-direction
    'ny': 30,                  # number of columns in y-direction
    'nlayers': 30,             # number of layers in mesh
    'dt': 1800,                # 30 minutes
    'tmax': 18000,       # 12 days
    'dumpfreq': 48,            # corresponds to every 1 day with default opts
    'dirname': 'dry_baro_channel',  # base output directory (scheme appended)
    'M': 3,                    # SDC nodes
    'k': 3,                    # SDC sweeps
    'qdelta_imp': 'LU',        # SDC implicit Qdelta
    'quad_type': 'GAUSS',      # SDC quadrature type
    
}
dry_baroclinic_channel_defaults['rtol'] = 1e-6  # used in RESULT output only


def dry_baroclinic_channel(
        scheme=dry_baroclinic_channel_defaults['scheme'],
        nx=dry_baroclinic_channel_defaults['nx'],
        ny=dry_baroclinic_channel_defaults['ny'],
        nlayers=dry_baroclinic_channel_defaults['nlayers'],
        dt=dry_baroclinic_channel_defaults['dt'],
        tmax=dry_baroclinic_channel_defaults['tmax'],
        dumpfreq=dry_baroclinic_channel_defaults['dumpfreq'],
        dirname=dry_baroclinic_channel_defaults['dirname'],
        M=dry_baroclinic_channel_defaults['M'],
        k=dry_baroclinic_channel_defaults['k'],
        qdelta_imp=dry_baroclinic_channel_defaults['qdelta_imp'],
        quad_type=dry_baroclinic_channel_defaults['quad_type'],
):
    rtol = 1e-6  # standardised; set in solver_settings.py

    scheme = scheme.lower()
    valid_schemes = ('sdc', 'sdc33_gauss', 'sdc22_gauss', 'sdc22_radau', 'ark3', 'ark4', 'ssp3')
    if scheme not in valid_schemes:
        raise ValueError(f"--scheme must be one of {valid_schemes}, got {scheme!r}")

    # ------------------------------------------------------------------------ #
    # Parameters for test case
    # ------------------------------------------------------------------------ #
    Lx = 4.0e7                   # length of domain in x direction, in m
    Ly = 6.0e6                   # width of domain in y direction, in m
    H = 3.0e4                    # height of domain, in m
    omega = Constant(7.292e-5)   # planetary rotation rate, in 1/s
    phi0 = Constant(pi/4)        # latitude of centre of channel, in radians
    a = Constant(6.371229e6)     # radius of earth, in m
    b = Constant(2)              # vertical width parameter, dimensionless
    Ts = Constant(260.)          # surface temperature, in K
    T0 = Constant(288.)          # reference temperature, in K
    u0 = Constant(35.)           # reference zonal wind speed, in m/s
    Gamma = Constant(0.005)      # lapse rate, in K/m
    beta0 = Constant(0.0)        # beta-plane parameter, in 1/s
    q0 = Constant(0.016)         # specific humidity parameter, in kg/kg
    xc = 2.0e6                   # x coordinate for centre of perturbation, in m
    yc = 2.5e6                   # y coordinate for centre of perturbation, in m
    Lp = 6.0e5                   # width parameter for perturbation, in m
    up = Constant(1.0)           # strength of wind perturbation, in m/s
    sponge_depth = 6000.0        # depth of sponge layer, in m

    # ------------------------------------------------------------------------ #
    # Our settings for this set up
    # ------------------------------------------------------------------------ #
    element_order = 1
    u_eqn_type = 'vector_advection_form'
    max_iterations = 40          # max num of iterations for finding eta coords
    tolerance = 1e-10            # tolerance of error in finding eta coords

    # ------------------------------------------------------------------------ #
    # Set up model objects
    # ------------------------------------------------------------------------ #

    # Domain
    base_mesh = PeriodicRectangleMesh(
     nx, ny, Lx, Ly, "x", quadrilateral=True,
     distribution_parameters={
            "partition": True,
            "overlap_type": (DistributedMeshOverlapType.VERTEX, 1),
            "partitioner_type": "parmetis"
    })
    mesh = ExtrudedMesh(base_mesh, layers=nlayers, layer_height=H/nlayers)
    domain = Domain(mesh, dt, "RTCF", element_order)
    x, y, z = SpatialCoordinate(mesh)


    # Equation
    params = CompressibleParameters(mesh=mesh, Omega=omega*sin(phi0))
    eqns = CompressibleEulerEquations(
        domain, params, u_transport_option=u_eqn_type,
        no_normal_flow_bc_ids=[1, 2]
    )

    # Check number of optimal cores
    print("Opt Cores:", eqns.X.function_space().dim()/50000.)

    # FWSW splitting (identical for both schemes)
    eqns = split_continuity_form(eqns)
    eqns = split_hv_advective_form(eqns, "rho")
    eqns = split_hv_advective_form(eqns, "theta")
    eqns.label_terms(lambda t: not any(t.has_label(time_derivative, transport)), implicit)
    eqns.label_terms(lambda t: t.has_label(transport) and t.has_label(horizontal_transport), explicit)
    eqns.label_terms(lambda t: t.has_label(transport) and t.has_label(vertical_transport), implicit)
    eqns.label_terms(lambda t: t.has_label(transport) and not any(t.has_label(horizontal_transport, vertical_transport)), explicit)
    Vt = domain.spaces('theta')

    opts = SUPGOptions(suboptions={"theta": [transport]})

    # I/O  - scheme-specific directory so the two runs don't collide
    dirname = f"{dirname}_{scheme}"
    dumpfreq = 999
    dump_nc = False
    dump_vtus = False
    dumplist = []

    diagnostic_fields = []
    output = OutputParameters(
        dirname=dirname, dumpfreq=dumpfreq, dump_nc=dump_nc, dump_vtus=dump_vtus
    )
    diagnostic_fields = [Perturbation('theta'), Temperature(eqns), Pressure(eqns),
                         XComponent('u'), YComponent('u'), ZComponent('u')]
    io = IO(domain, output, diagnostic_fields=dumplist)

    transport_methods = [DGUpwind(eqns, "u"),
                         SplitDGUpwind(eqns, "rho"),
                         SplitDGUpwind(eqns, "theta", ibp=SUPGOptions.ibp)]

    negligible_atol = 1e-7
    base_rtol = 1e-6
    
    solver_parameters = {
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

    # Linear solver for the RHS mass-matrix inversion inside SDC's sweep loop.
    linear_solver_parameters = get_linear_solver_settings()
    # ------------------------------------------------------------------------ #
    # Time stepper
    # ------------------------------------------------------------------------ #
    if scheme in ('sdc', 'sdc33_gauss', 'sdc22_gauss', 'sdc22_radau'):
        if scheme == 'sdc33_gauss':
            M = 3
            k = 3
            quad_type = 'GAUSS'
            final_update = True
        elif scheme == 'sdc22_gauss':
            M = 2
            k = 2
            quad_type = 'GAUSS'
            final_update = True
        elif scheme == 'sdc22_radau':
            M = 2
            k = 2
            quad_type = 'RADAU-RIGHT'
            final_update = False

        node_type = "LEGENDRE"
        qdelta_exp = "FE"
        base_scheme = IMEX_Euler(
            domain, options=opts,
            nonlinear_solver_parameters=solver_parameters,
            linear_solver_parameters=linear_solver_parameters
        )
        sweep_tols = build_sdc_sweep_tols(
            k,
            final_ksp_rtol=False
        )
        if COMM_WORLD.rank == 0:
            logger.info(
                f"SDC: sweep_tols = {sweep_tols}"
            )
        time_scheme = SDC(
            base_scheme, domain, M, k, quad_type, node_type, qdelta_imp, qdelta_exp,
            formulation="Z2N", final_update=final_update,
            nonlinear_solver_parameters=solver_parameters,
            linear_solver_parameters=linear_solver_parameters,
            initial_guess="copy", sweep_tols=sweep_tols
        )
        scheme_name = f"SDC_M{M}_K{k}_{qdelta_imp}_{quad_type}"

    elif scheme == 'ark3':
        from qmat.qcoeff.butcher import ARK324L2SAERK, ARK324L2SAESDIRK
        erk = ARK324L2SAERK()
        dirk = ARK324L2SAESDIRK()
        butcher_imp = np.vstack([dirk.A, dirk.b.reshape(1, -1)])
        butcher_exp = np.vstack([erk.A, erk.b.reshape(1, -1)])
        time_scheme = IMEXRungeKutta(
            domain, options=opts,
            butcher_imp=butcher_imp, butcher_exp=butcher_exp,
            nonlinear_solver_parameters=solver_parameters,
            linear_solver_parameters=linear_solver_parameters
        )
        scheme_name = "IMEX_ARK3"

    elif scheme == 'ark4':
        # Kennedy & Carpenter ARK4(3)6L[2]SA
        butcher_imp = np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [1 / 4, 1 / 4, 0, 0, 0, 0],
                [8611 / 62500, -1743 / 31250, 1 / 4, 0, 0, 0],
                [5012029 / 34652500, -654441 / 2922500, 174375 / 388108, 1 / 4, 0, 0],
                [15267082809 / 155376265600, -71443401 / 120774400,
                 730878875 / 902184768, 2285395 / 8070912, 1 / 4, 0],
                [82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4],
                [82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4],
            ],
            dtype=float,
        )
        butcher_exp = np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [1 / 2, 0, 0, 0, 0, 0],
                [13861 / 62500, 6889 / 62500, 0, 0, 0, 0],
                [-116923316275 / 2393684061468, -2731218467317 / 15368042101831,
                 9408046702089 / 11113171139209, 0, 0, 0],
                [-451086348788 / 2902428689909, -2682348792572 / 7519795681897,
                 12662868775082 / 11960479115383, 3355817975965 / 11060851509271, 0, 0],
                [647845179188 / 3216320057751, 73281519250 / 8382639484533,
                 552539513391 / 3454668386233, 3354512671639 / 8306763924573,
                 4040 / 17871, 0],
                [82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4],
            ],
            dtype=float,
        )
        time_scheme = IMEXRungeKutta(
            domain, options=opts,
            butcher_imp=butcher_imp, butcher_exp=butcher_exp,
            nonlinear_solver_parameters=solver_parameters,
            linear_solver_parameters=linear_solver_parameters
        )
        scheme_name = "IMEX_ARK4"

    else:  # ssp3
        time_scheme = IMEX_SSP3(
            domain, options=opts,
            nonlinear_solver_parameters=solver_parameters,
            linear_solver_parameters=linear_solver_parameters
        )
        scheme_name = "IMEX_SSP3"

    # Time stepper
    stepper = Timestepper(eqns, time_scheme, io, transport_methods)

    # ------------------------------------------------------------------------ #
    # Initial conditions
    # ------------------------------------------------------------------------ #

    # Physical parameters
    beta0 = 2 * omega * cos(phi0) / a
    beta0 = Constant(0.)
    Rd = params.R_d
    Rv = params.R_v
    f0 = 2 * omega * sin(phi0)
    y0 = Constant(Ly / 2)
    g = params.g
    p0 = params.p_0

    # Initial conditions
    u = stepper.fields("u")
    rho = stepper.fields("rho")
    theta = stepper.fields("theta")

    # spaces
    Vu = u.function_space()
    Vt = theta.function_space()
    Vr = rho.function_space()

    # set up background state expressions
    eta = Function(Vt).interpolate(Constant(1e-7))
    Phi = Function(Vt).interpolate(g * z)
    T = Function(Vt)
    Phi_prime = u0 / 2 * (
        (f0 - beta0 * y0) * (y - (Ly / 2) - (Ly / (2 * pi)) * sin(2*pi*y/Ly))
        + beta0 / 2*(
            y**2 - (Ly * y / pi) * sin(2*pi*y/Ly)
            - (Ly**2 / (2 * pi**2)) * cos(2*pi*y/Ly) - (Ly**2 / 3)
            - (Ly**2 / (2 * pi**2))
        )
    )
    Phi_expr = (
        T0 * g / Gamma * (1 - eta ** (Rd * Gamma / g))
        + Phi_prime * ln(eta) * exp(-(ln(eta) / b) ** 2)
    )

    Tv_expr = (
        T0 * eta ** (Rd * Gamma / g) + Phi_prime / Rd * exp(-(ln(eta) / b)**2)
        * ((2 / b**2) * (ln(eta)) ** 2 - 1)
    )
    u_expr = as_vector(
        [-u0 * (sin(pi*y/Ly))**2 * ln(eta) * eta ** (-ln(eta) / b ** 2),
         0.0, 0.0]
    )
    T_expr = Tv_expr

    # do Newton method to obtain eta
    eta_new = Function(Vt)
    F = -Phi + Phi_expr
    dF = -Rd * Tv_expr / eta
    for _ in range(max_iterations):
        eta_new.interpolate(eta - F/dF)
        if errornorm(eta_new, eta) / norm(eta) < tolerance:
            eta.assign(eta_new)
            break
        eta.assign(eta_new)

    # make mean u and theta
    u.project(u_expr)
    T.interpolate(T_expr)
    theta.interpolate(
        thermodynamics.theta(params, T_expr, p0 * eta)
    )
    Phi_test = Function(Vt).interpolate(Phi_expr)
    logger.info(
        f"Error-norm for setting up p: {errornorm(Phi_test, Phi) / norm(Phi)}"
    )

    # Calculate hydrostatic fields
    compressible_hydrostatic_balance(
        eqns, theta, rho, solve_for_rho=True
    )

    # make mean fields
    rho_b = Function(Vr).assign(rho)
    u_b = stepper.fields("ubar", space=Vu, dump=False).project(u)
    theta_b = Function(Vt).assign(theta)

    # define perturbation
    r = sqrt((x - xc) ** 2 + (y - yc) ** 2)
    u_pert = Function(Vu).project(as_vector([up * exp(-(r / Lp)**2), 0.0, 0.0]))

    # define initial u
    u.assign(u_b+u_pert)

    # initialise fields
    stepper.set_reference_profiles(
        [('rho', rho_b), ('theta', theta_b)]
    )

    # ------------------------------------------------------------------------ #
    # Run
    # ------------------------------------------------------------------------ #
    start_time = MPI.Wtime()
    stepper.run(t=0, tmax=tmax)
    end_time = MPI.Wtime()

    first_step_time = stepper.first_step_time
    wall_time = end_time - start_time
    first_step_wall_time = first_step_time - start_time
    from_first_step_wall_time = wall_time - first_step_wall_time
    ksp_its = stepper.scheme.total_ksp_its
    snes_its = stepper.scheme.total_snes_its

    if COMM_WORLD.rank == 0:
        ncores_total = COMM_WORLD.size
        is_sdc = scheme.startswith('sdc')
        M_out = M if is_sdc else 'NA'
        k_out = k if is_sdc else 'NA'
        q_out = qdelta_imp if is_sdc else 'NA'
        quad_out = quad_type if is_sdc else 'NA'
        print(
            "RESULT,"
            f"scheme={scheme_name},"
            f"dt_s={dt:.6f},"
            f"tmax_s={tmax:.6f},"
            f"nx={nx},"
            f"ny={ny},"
            f"nlayers={nlayers},"
            f"elapsed_s={from_first_step_wall_time:.6f},"
            f"ncores_total={ncores_total},"
            f"M={M_out},"
            f"k={k_out},"
            f"qdelta_imp={q_out},"
            f"quad_type={quad_out},"
            f"rtol={rtol},"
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
    parser.add_argument(
        '--scheme',
        help=(
            "Time integrator: 'sdc' (manual SDC via --M/--k/--quad_type), "
            "'sdc33_gauss', 'sdc22_gauss', 'sdc22_radau', "
            "'ark3', 'ark4', or 'ssp3'."
        ),
        type=str,
        choices=['sdc', 'sdc33_gauss', 'sdc22_gauss', 'sdc22_radau', 'ark3', 'ark4', 'ssp3'],
        default=dry_baroclinic_channel_defaults['scheme']
    )
    parser.add_argument(
        '--nx',
        help="The number of columns in the x-direction.",
        type=int,
        default=dry_baroclinic_channel_defaults['nx']
    )
    parser.add_argument(
        '--ny',
        help="The number of columns in the y-direction.",
        type=int,
        default=dry_baroclinic_channel_defaults['ny']
    )
    parser.add_argument(
        '--nlayers',
        help="The number of layers for the mesh.",
        type=int,
        default=dry_baroclinic_channel_defaults['nlayers']
    )
    parser.add_argument(
        '--dt',
        help="The time step in seconds.",
        type=float,
        default=dry_baroclinic_channel_defaults['dt']
    )
    parser.add_argument(
        "--tmax",
        help="The end time for the simulation in seconds.",
        type=float,
        default=dry_baroclinic_channel_defaults['tmax']
    )
    parser.add_argument(
        '--dumpfreq',
        help="The frequency (in time steps) at which to dump field output.",
        type=int,
        default=dry_baroclinic_channel_defaults['dumpfreq']
    )
    parser.add_argument(
        '--dirname',
        help="Base name of the output directory (scheme is appended).",
        type=str,
        default=dry_baroclinic_channel_defaults['dirname']
    )
    parser.add_argument(
        '--M',
        help="Number of SDC quadrature nodes (SDC only).",
        type=int,
        default=dry_baroclinic_channel_defaults['M']
    )
    parser.add_argument(
        '--k',
        help="Number of SDC sweeps (SDC only).",
        type=int,
        default=dry_baroclinic_channel_defaults['k']
    )
    parser.add_argument(
        '--qdelta_imp',
        help="Implicit QDelta matrix type for SDC (SDC only).",
        type=str,
        choices=['BE', 'LU'],
        default=dry_baroclinic_channel_defaults['qdelta_imp']
    )
    parser.add_argument(
        '--quad_type',
        help="Quadrature type for SDC (SDC only).",
        type=str,
        choices=['GAUSS', 'RADAU-RIGHT'],
        default=dry_baroclinic_channel_defaults['quad_type']
    )
    args, unknown = parser.parse_known_args()

    dry_baroclinic_channel(**vars(args))