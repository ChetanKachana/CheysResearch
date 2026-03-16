import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

class CubeSatDetumbleSimulator:
    def __init__(self, J, k_bdot, max_dipole=0.1):
        """
        :param J: 3x3 Inertia Matrix (kg*m^2)
        :param k_bdot: B-dot controller gain
        :param max_dipole: Maximum magnetic dipole moment the magnetorquers can produce (A*m^2)
        """
        self.J = np.array(J)
        self.invJ = np.linalg.inv(self.J)
        self.k_bdot = k_bdot
        self.max_dipole = max_dipole
        
    def get_inertial_b_field(self, t):
        """
        Simulates the changing Earth magnetic field as the CubeSat orbits.
        Assumes a 90-minute Low Earth Orbit (LEO).
        """
        orbital_period = 5400.0  # 90 minutes in seconds
        omega_orbit = 2 * np.pi / orbital_period
        B0 = 3e-5  # Average LEO magnetic field strength (~30 microTesla)
        
        # Simplified time-varying magnetic field mimicking an inclined orbit
        Bx = B0 * np.cos(omega_orbit * t)
        By = B0 * np.sin(omega_orbit * t)
        Bz = B0 * 0.5 * np.sin(2 * omega_orbit * t)
        return np.array([Bx, By, Bz])

    def quaternion_to_rotation_matrix(self, q):
        """ Converts quaternion [q0, q1, q2, q3] to a Direction Cosine Matrix. """
        q0, q1, q2, q3 = q
        return np.array([
            [1 - 2*(q2**2 + q3**2), 2*(q1*q2 + q0*q3), 2*(q1*q3 - q0*q2)],
            [2*(q1*q2 - q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 + q0*q1)],
            [2*(q1*q3 + q0*q2), 2*(q2*q3 - q0*q1), 1 - 2*(q1**2 + q2**2)]
        ])

    def equations_of_motion(self, t, state):
        # Unpack state
        q = state[0:4]
        omega = state[4:7]

        # Normalize quaternion to prevent integration drift
        q = q / np.linalg.norm(q)
        q0, q1, q2, q3 = q
        wx, wy, wz = omega

        # 1. Kinematics (Quaternion derivatives)
        Omega_mat = np.array([
            [0,  -wx, -wy, -wz],
            [wx,   0,  wz, -wy],
            [wy, -wz,   0,  wx],
            [wz,  wy, -wx,   0]
        ])
        dq_dt = 0.5 * Omega_mat @ q

        # 2. Magnetic Field in Body Frame
        B_inertial = self.get_inertial_b_field(t)
        R_IB = self.quaternion_to_rotation_matrix(q) # Inertial to Body
        B_body = R_IB @ B_inertial

        # 3. B-Dot Control Law
        # Approximate rate of change of B in body frame: B_dot = -omega x B
        B_dot_body = -np.cross(omega, B_body)
        
        # Commanded dipole moment: m = -k * B_dot
        m = -self.k_bdot * B_dot_body
        
        # Saturation: Real magnetorquers have physical limits
        m = np.clip(m, -self.max_dipole, self.max_dipole)

        # 4. Control Torque generation: tau = m x B
        tau_ctrl = np.cross(m, B_body)

        # 5. Dynamics (Euler's equations of rigid body motion)
        # J_inv * (tau - omega x (J * omega))
        gyroscopic_torque = np.cross(omega, self.J @ omega)
        dw_dt = self.invJ @ (tau_ctrl - gyroscopic_torque)

        return np.concatenate((dq_dt, dw_dt))

    def run(self, t_span, dt, initial_omega):
        """ Run the ODE solver """
        # Initial state: [q0, q1, q2, q3, wx, wy, wz]
        # Start unrotated (identity quaternion) and tumbling
        state0 = [1.0, 0.0, 0.0, 0.0] + initial_omega 
        t_eval = np.arange(t_span[0], t_span[1], dt)
        
        print("Simulating CubeSat Detumbling...")
        sol = solve_ivp(self.equations_of_motion, t_span, state0, 
                        t_eval=t_eval, method='RK45')
        return sol


# ==========================================
# SIMULATION EXECUTION & PLOTTING
# ==========================================
if __name__ == "__main__":
    # 1. Adjustable Parameters (Ideal for a standard 3U CubeSat)
    # Inertia tensor (diagonal assuming symmetry)
    Ixx = 0.015
    Iyy = 0.015
    Izz = 0.003
    J_cubesat = np.diag([Ixx, Iyy, Izz])
    
    # Controller gain (tuned based on B-field magnitude and Inertia)
    # Since B is ~1e-5, B_dot is tiny. We need a large k_bdot.
    k_gain = 5e4 
    
    # 2. Setup initial tumbling rates (rad/s)
    # Roughly 10-15 degrees per second tumbling after deployer ejection
    initial_tumbling_rate = [0.2, -0.15, 0.3]  

    # 3. Initialize & Run
    sim = CubeSatDetumbleSimulator(J=J_cubesat, k_bdot=k_gain, max_dipole=0.2)
    
    # Simulate for 3 orbits (16200 seconds)
    sol = sim.run(t_span=(0, 16200), dt=10, initial_omega=initial_tumbling_rate)

    # 4. Extract data and plot
    times_mins = sol.t / 60.0 # Convert to minutes for easier reading
    omegas = sol.y[4:7, :]

    plt.figure(figsize=(10, 6))
    plt.plot(times_mins, np.degrees(omegas[0, :]), label=r'$\omega_x$ (Roll rate)', color='r')
    plt.plot(times_mins, np.degrees(omegas[1, :]), label=r'$\omega_y$ (Pitch rate)', color='g')
    plt.plot(times_mins, np.degrees(omegas[2, :]), label=r'$\omega_z$ (Yaw rate)', color='b')
    
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.title("CubeSat B-Dot Detumbling Stabilization")
    plt.xlabel("Time (Minutes)")
    plt.ylabel("Angular Velocity (Degrees/sec)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()