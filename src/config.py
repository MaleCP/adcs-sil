"""Parameters of the mission. Everything is in SI units unless the name says otherwise."""
import numpy as np

# ---------- Earth ----------
MU = 3.986004418e14          # gravitational parameter [m^3/s^2]
R_E = 6378.137e3             # Earth radius [m]
W_EARTH = 7.2921159e-5       # Earth rotation rate [rad/s]
B0 = 3.12e-5                 # equatorial field strength of the dipole model [T]
DIPOLE_TILT = np.deg2rad(11.0)   # tilt of the magnetic dipole w.r.t. the rotation axis

# ---------- Orbit (chief) ----------
ALT = 500e3
A_ORBIT = R_E + ALT
INCL = np.deg2rad(97.4)      # sun-synchronous at 500 km
RAAN0 = 0.0
N_ORBIT = np.sqrt(MU / A_ORBIT**3)     # mean motion [rad/s]
T_ORBIT = 2 * np.pi / N_ORBIT

# ---------- Satellite (3U CubeSat, both satellites identical) ----------
MASS = 4.0
J = np.diag([0.0333, 0.0333, 0.0067])  # [kg m^2], z is the long axis
M_RES = np.array([0.006, 0.006, 0.006])  # residual magnetic dipole [A m^2]

# ---------- Actuators ----------
U_W_MAX = 2e-3               # max wheel torque per axis [N m]
H_W_MAX = 15e-3              # max wheel momentum per axis [N m s]
M_MTQ_MAX = 0.2              # max magnetorquer dipole per axis [A m^2]

# ---------- Simulation rates ----------
DT_SIM = 0.01                # truth plant step: 100 Hz
DT_FSW = 0.1                 # flight software step: 10 Hz

# ---------- Formation (safety ellipse in the chief LVLH frame) ----------
ELLIPSE_A = 250.0            # radial semi-axis [m]; along-track amplitude is 2A
ELLIPSE_B = 250.0            # cross-track amplitude [m]

# ---------- Flight software gains ----------
K_BDOT = 3e4                 # B-dot gain [A m^2 s / T], chosen with scripts/tune_bdot.py

# Pointing controller (PID on the error quaternion, tuned like a 2nd order system)
OMEGA_N = 0.1                # natural frequency [rad/s]
ZETA = 0.7                   # damping ratio
KI_C = 1e-4                  # integral gain c = Ki/(2J) [1/s^3]; stability needs c < 2*zeta*omega_n^3
K_AW = 1.0                   # anti-windup back-calculation rate [1/s]
Q_INT = 0.05                 # the integral term is only active if |q_e,v| < Q_INT (about 6 deg)

# Momentum dumping with the magnetorquers
K_H = 1e-3                   # dumping rate [1/s]

# Mode switch: B-dot -> pointing when the rate stays below this for N_SWITCH FSW ticks
W_SWITCH = 1.0               # [deg/s]
N_SWITCH = 50                # 50 ticks at 10 Hz = 5 s

# ---------- M4: sensors, models and estimator ----------
SUN_DIR_ECI = np.array([1.0, 0.0, 0.0])   # Sun direction (inertial, constant over a few orbits).
                                          # It lies in the orbit plane: beta = 0, longest eclipse
GYRO_ARW = 1.7e-4            # gyro noise density [rad/s/sqrt(Hz)]
GYRO_BIAS_RW = 1e-7          # gyro bias random walk [rad/s^1.5]
GYRO_BIAS0 = np.deg2rad(0.05)  # initial bias, 1 sigma per axis [rad/s]
MAG_NOISE = 100e-9           # magnetometer noise [T]
MAG_BIAS = 300e-9            # magnetometer fixed bias, 1 sigma [T]
SUN_NOISE = np.deg2rad(0.5)  # Sun sensor error, 1 sigma [rad]
# the flight software uses an imperfect onboard model of the magnetic field
DIPOLE_TILT_MODEL = np.deg2rad(10.0)
B0_MODEL = 3.0e-5
# complementary filter gains (TRIAD vs gyro)
KP_EST = 0.01                # [1/s]
KI_EST = KP_EST**2 / 4       # [1/s^2], critically damped
TRIAD_MIN_SIN = 0.5          # skip TRIAD if sin(angle between Sun and B) is smaller

# ---------- M5: formation flying ----------
REL_POS_NOISE = 1.0          # inter-satellite relative position measurement noise [m], 1 sigma
ALPHA_REL = 0.02             # relative-state filter gains (alpha-beta with CW prediction)
BETA_REL = 0.0002
