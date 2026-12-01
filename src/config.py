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
