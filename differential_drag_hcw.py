import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)


# -----------------------------
# Physical constants & settings
# -----------------------------
mu_earth = 3.986004418e14       # [m^3/s^2] Earth's gravitational parameter
R_earth = 6371e3                # [m] Earth radius
h_orbit = 500e3                 # [m] orbital altitude
a = R_earth + h_orbit           # [m] orbital radius (assume circular)

n = np.sqrt(mu_earth / a**3)    # [rad/s] mean motion
T_orbit = 2.0 * np.pi / n       # [s] orbital period
n_orbits = 5                    # number of orbits to simulate
t_final = n_orbits * T_orbit

# CubeSat properties
m = 1.3                         # [kg] mass of each CubeSat
Cd = 2.2                        # [-] drag coefficient (typical)
A_A = 0.01                      # [m^2] drag area of Satellite A
A_B = 0.04                      # [m^2] drag area of Satellite B

# ---------------------------------
# Exponential atmospheric density model
# ---------------------------------
def atmospheric_density(h):
    """
    Simple exponential model around 500 km.
    h : altitude above Earth's surface [m]
    Returns density [kg/m^3].
    """
    # Reference at 500 km (order-of-magnitude typical quiet conditions)
    rho0 = 1.0e-12   # [kg/m^3] at h0
    h0 = 500e3       # [m] reference altitude
    H = 60e3         # [m] scale height

    return rho0 * np.exp(-(h - h0) / H)


# ---------------------------------
# HCW equations with differential drag forcing
# ---------------------------------
def hcw_with_diff_drag(t, state, n, a, m, Cd, A_A, A_B, R_earth):
    """
    Hill-Clohessy-Wiltshire equations plus differential drag forcing.

    State vector:
        state = [x, y, z, xdot, ydot, zdot]
    where (x, y, z) are relative coordinates of B w.r.t. A
    in the LVLH frame centered on A:
        x : radial (outward from Earth)
        y : along-track (direction of motion)
        z : cross-track (normal to orbital plane)

    We assume both spacecraft are on nearly the same circular orbit;
    drag acts opposite the along-track direction.
    """
    x, y, z, xdot, ydot, zdot = state

    # Radius and altitude of the reference orbit (A),
    # with small correction from radial relative position x.
    r = a + x
    h = r - R_earth

    # Circular-orbit speed at this radius
    v_circ = n * r

    # Atmospheric density at this altitude
    rho = atmospheric_density(h)

    # Drag accelerations (magnitudes) for A and B: (1/2) * rho * v^2 * Cd * A / m
    a_drag_A = 0.5 * rho * v_circ**2 * Cd * A_A / m
    a_drag_B = 0.5 * rho * v_circ**2 * Cd * A_B / m

    # Drag acts opposite along-track velocity.
    # In the LVLH frame, +y is along-track for the unperturbed orbit.
    # Absolute accelerations: a_A_y = -a_drag_A, a_B_y = -a_drag_B
    # Relative acceleration in y: a_rel_y = a_B_y - a_A_y = -(a_drag_B - a_drag_A)
    delta_a_y = -(a_drag_B - a_drag_A)

    # HCW base dynamics (no perturbations)
    xddot = 3 * n**2 * x + 2 * n * ydot
    yddot = -2 * n * xdot
    zddot = -n**2 * z

    # Add differential drag forcing in along-track direction
    yddot += delta_a_y

    return [xdot, ydot, zdot, xddot, yddot, zddot]


# -----------------------------
# Initial conditions
# -----------------------------
# Start with the two CubeSats co-located and co-moving; any separation
# then comes purely from differential drag.
x0 = 0.0     # [m]
y0 = 0.0     # [m]
z0 = 0.0     # [m]
xdot0 = 0.0  # [m/s]
ydot0 = 0.0  # [m/s]
zdot0 = 0.0  # [m/s]

state0 = [x0, y0, z0, xdot0, ydot0, zdot0]

# Time grid for output
num_points = 3000
t_eval = np.linspace(0.0, t_final, num_points)

# -----------------------------
# Integrate the equations of motion
# -----------------------------
solution = solve_ivp(
    hcw_with_diff_drag,
    (0.0, t_final),
    state0,
    t_eval=t_eval,
    args=(n, a, m, Cd, A_A, A_B, R_earth),
    rtol=1e-9,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError("Integration failed: " + solution.message)

x = solution.y[0]
y = solution.y[1]
z = solution.y[2]

# Relative distance over time
rel_distance = np.sqrt(x**2 + y**2 + z**2)
print(f"Final relative separation after {n_orbits} orbits: {rel_distance[-1]:.3f} m")

# -----------------------------
# 3D plot of relative trajectory
# -----------------------------
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

ax.plot(x, y, z, label='CubeSat B relative to A', color='tab:blue')

# Mark origin (CubeSat A)
ax.scatter([0], [0], [0], color='red', s=50, label='CubeSat A (origin)')

ax.set_xlabel('Radial x [m]')
ax.set_ylabel('Along-track y [m]')
ax.set_zlabel('Cross-track z [m]')
ax.set_title(f'Relative Trajectory over {n_orbits} Orbits (Differential Drag)')
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.show()