"""
True solution for the Williamson 1 test case (advection of gaussian hill).

Runs at high resolution (ref_level=5) with a small timestep (dt=0.5s) using
SSPRK3 to generate a reference solution for convergence testing.
"""

from gusto import *
from firedrake import (CubedSphereMesh, SpatialCoordinate,
                       as_vector, pi, sqrt, min_value, errornorm, norm, cos, sin,
                       acos, grad, curl, div, conditional)
import sys

# ---------------------------------------------------------------------------- #
# Test case parameters
# ---------------------------------------------------------------------------- #

day = 24.*60.*60.
tmax = 1*day
ndumps = 1

R = 6371220.
H = 5960.
dt_true = 0.5

ref_level = 5
degree = 1

mesh = CubedSphereMesh(radius=R, refinement_level=ref_level, degree=2)
x = SpatialCoordinate(mesh)

# ---------------------------------------------------------------------------- #
# Set up model objects
# ---------------------------------------------------------------------------- #
domain = Domain(mesh, dt_true, 'RTCF', degree)
V = domain.spaces('DG')
eqns = AdvectionEquation(domain, V, "D")

# I/O
dirname = "williamson_1_true_paper7_ref%s_dt%s_deg%s" % (ref_level, dt_true, degree)
dumpfreq = int(tmax / (ndumps*dt_true))
output = OutputParameters(dirname=dirname,
                        dumpfreq=dumpfreq,
                        checkpoint=True,
                        dump_nc=True,
                        dump_vtus=False,
                        checkpoint_method="checkpointfile",
                        chkptfreq=dumpfreq,
                        dumplist_latlon=['D'])
io = IO(domain, output)

solver_parameters = {'snes_type': 'ksponly',
                     'ksp_type': 'cg',
                     'pc_type': 'bjacobi',
                     'sub_pc_type': 'ilu'}

scheme = SSPRK3(domain, solver_parameters=solver_parameters)
transport_methods = [DGUpwind(eqns, "D")]
stepper = PrescribedTransport(eqns, scheme, io, prescribed_transporting_velocity=False,
                               transport_method=transport_methods)

# ---------------------------------------------------------------------------- #
# Initial conditions
# ---------------------------------------------------------------------------- #
u0 = stepper.fields('u')
D0 = stepper.fields('D')

u_max = 2*pi*R/(12*day)
D_max = 1000.
lamda, theta, _ = lonlatr_from_xyz(x[0], x[1], x[2])
lamda_c = 3.*pi/2.
theta_c = 0.
alpha = 0.

CG2 = FunctionSpace(mesh, 'CG', degree+1)
psi = Function(CG2)
psiexpr = -R*u_max*(sin(theta)*cos(alpha)-cos(alpha)*cos(theta)*sin(alpha))
psi.interpolate(psiexpr)
uexpr = domain.perp(grad(psi))
c_dist = R*acos(sin(theta_c)*sin(theta) + cos(theta_c)*cos(theta)*cos(lamda-lamda_c))
Dexpr = conditional(c_dist < R/3., 0.5*D_max*(1.+cos(3.*pi*c_dist/R)), 0.0)

u0.project(uexpr)
D0.interpolate(Dexpr)

# ---------------------------------------------------------------------------- #
# Run
# ---------------------------------------------------------------------------- #
stepper.run(t=0, tmax=tmax)
