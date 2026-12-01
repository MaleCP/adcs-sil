"""TRUTH PLANT: the simulated physical universe.

Nothing in the flight software is allowed to import this module. The plant is
integrated at DT_SIM (100 Hz) and only talks to the rest of the code through
sensors.py (outputs) and actuators.py (inputs).
"""
import numpy as np
from . import config as cfg
from .utils import (skew, quat_normalize, quat_to_dcm, quat_xi, rk4_step, lvlh_dcm)


# =====================================================================
# Orbit
# =====================================================================
def circular_orbit_initial_state(a=cfg.A_ORBIT, incl=cfg.INCL, raan=cfg.RAAN0, u0=0.0):
    """Position and velocity (ECI) of a circular orbit; u0 is the argument of latitude."""
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(incl), np.sin(incl)
    cu, su = np.cos(u0), np.sin(u0)
    # unit vectors: radial and along-track directions in ECI
    r_hat = np.array([cO * cu - sO * su * ci,
                      sO * cu + cO * su * ci,
                      su * si])
    t_hat = np.array([-cO * su - sO * cu * ci,
                      -sO * su + cO * cu * ci,
                      cu * si])
    v_circ = np.sqrt(cfg.MU / a)
    return a * r_hat, v_circ * t_hat


def two_body_derivative(state):
    """state = [r, v] -> [v, -mu r / |r|^3]."""
    r, v = state[:3], state[3:]
    return np.concatenate([v, -cfg.MU * r / np.linalg.norm(r)**3])


def propagate_two_body(r, v, dt):
    s = rk4_step(two_body_derivative, np.concatenate([r, v]), dt)
    return s[:3], s[3:]


# =====================================================================
# Relative orbit (Clohessy-Wiltshire, closed form)
# =====================================================================
def cw_propagate(rel0, t, n=cfg.N_ORBIT):
    """Exact solution of the CW equations. rel0 = [x, y, z, xd, yd, zd] in the chief
    LVLH frame (x radial, y along-track, z cross-track). Returns the state at time t."""
    x0, y0, z0, xd0, yd0, zd0 = rel0
    s, c = np.sin(n * t), np.cos(n * t)
    x = (4 - 3 * c) * x0 + s / n * xd0 + 2 / n * (1 - c) * yd0
    y = 6 * (s - n * t) * x0 + y0 - 2 / n * (1 - c) * xd0 + (4 * s - 3 * n * t) / n * yd0
    z = z0 * c + zd0 / n * s
    xd = 3 * n * s * x0 + c * xd0 + 2 * s * yd0
    yd = 6 * n * (c - 1) * x0 - 2 * s * xd0 + (4 * c - 3) * yd0
    zd = -z0 * n * s + zd0 * c
    return np.array([x, y, z, xd, yd, zd])


def safety_ellipse_initial_state(alpha=0.0, A=cfg.ELLIPSE_A, B=cfg.ELLIPSE_B, n=cfg.N_ORBIT):
    """Bounded (no drift) relative orbit: x = A cos(th), y = -2A sin(th), z = B cos(th + beta)
    with th = n t + alpha. The no-drift condition is yd0 = -2 n x0.
    Here beta = 0, so z = B cos(th)."""
    x0, y0, z0 = A * np.cos(alpha), -2 * A * np.sin(alpha), B * np.cos(alpha)
    xd0, yd0, zd0 = -A * n * np.sin(alpha), -2 * A * n * np.cos(alpha), -B * n * np.sin(alpha)
    return np.array([x0, y0, z0, xd0, yd0, zd0])


def lvlh_to_eci(rel, r_c, v_c):
    """Convert a relative state in chief LVLH into absolute ECI position/velocity."""
    D = lvlh_dcm(r_c, v_c)                         # inertial -> LVLH
    w_lvlh = np.cross(r_c, v_c) / np.linalg.norm(r_c)**2   # orbital angular velocity (ECI)
    rho_i = D.T @ rel[:3]
    rho_dot_i = D.T @ rel[3:] + np.cross(w_lvlh, rho_i)
    return r_c + rho_i, v_c + rho_dot_i


# =====================================================================
# Environment: magnetic field and disturbance torques
# =====================================================================
def magnetic_field_eci(r, t):
    """Tilted dipole model. The dipole axis rotates with the Earth.
    The dipole moment points roughly to the geographic south, hence the minus sign."""
    m_hat = -np.array([np.sin(cfg.DIPOLE_TILT) * np.cos(cfg.W_EARTH * t),
                       np.sin(cfg.DIPOLE_TILT) * np.sin(cfg.W_EARTH * t),
                       np.cos(cfg.DIPOLE_TILT)])
    rn = np.linalg.norm(r)
    r_hat = r / rn
    return cfg.B0 * (cfg.R_E / rn)**3 * (3 * (m_hat @ r_hat) * r_hat - m_hat)


def gravity_gradient_torque(r_body, J=cfg.J):
    """r_body: position vector of the satellite expressed in the body frame."""
    rn = np.linalg.norm(r_body)
    r_hat = r_body / rn
    return 3 * cfg.MU / rn**3 * np.cross(r_hat, J @ r_hat)


# =====================================================================
# Attitude of one satellite (rigid body + 3 reaction wheels)
# =====================================================================
class SatelliteAttitude:
    """State: quaternion q (inertial->body), body rate w, wheel momentum hw (body axes).

    dynamics:   J w_dot = -w x (J w + hw) - u_w + tau_gg + tau_res + tau_mtq
                hw_dot  = u_w
    """

    def __init__(self, q0, w0, hw0=None, J=cfg.J, m_res=cfg.M_RES,
                 disturbances=True):
        self.J = J
        self.J_inv = np.linalg.inv(J)
        self.m_res = m_res
        self.disturbances = disturbances
        self.q = quat_normalize(np.array(q0, dtype=float))
        self.w = np.array(w0, dtype=float)
        self.hw = np.zeros(3) if hw0 is None else np.array(hw0, dtype=float)

    # ------------------------------------------------------------
    def _derivative(self, x, r_eci, b_eci, u_w, m_mtq):
        q, w, hw = x[:4], x[4:7], x[7:10]
        C = quat_to_dcm(q)
        b_body = C @ b_eci
        tau = -u_w + np.cross(m_mtq, b_body)
        if self.disturbances:
            tau = tau + gravity_gradient_torque(C @ r_eci, self.J) + np.cross(self.m_res, b_body)
        w_dot = self.J_inv @ (-np.cross(w, self.J @ w + hw) + tau)
        q_dot = 0.5 * quat_xi(q) @ w
        return np.concatenate([q_dot, w_dot, u_w])

    def step(self, dt, r_eci, t, u_w=np.zeros(3), m_mtq=np.zeros(3)):
        """Advance one plant step. r_eci and t are held constant during the step
        (the orbit changes very little in 10 ms)."""
        b_eci = magnetic_field_eci(r_eci, t)
        x = np.concatenate([self.q, self.w, self.hw])
        x = rk4_step(lambda s: self._derivative(s, r_eci, b_eci, u_w, m_mtq), x, dt)
        self.q = quat_normalize(x[:4])
        self.w, self.hw = x[4:7], x[7:10]

    # ------------------------------------------------------------
    def angular_momentum_eci(self):
        """Total angular momentum (body + wheels) in the inertial frame.
        It is constant if only internal torques act."""
        return quat_to_dcm(self.q).T @ (self.J @ self.w + self.hw)

    def kinetic_energy(self):
        return 0.5 * self.w @ self.J @ self.w


# =====================================================================
# Complete truth plant: chief + deputy
# =====================================================================
class TruthPlant:
    def __init__(self, q0_chief, w0_chief, q0_dep, w0_dep,
                 rel0=None, u0=0.0, disturbances=True):
        self.t = 0.0
        self.r_c, self.v_c = circular_orbit_initial_state(u0=u0)
        self.rel0 = safety_ellipse_initial_state() if rel0 is None else np.array(rel0, float)
        self.rel = self.rel0.copy()
        self.chief = SatelliteAttitude(q0_chief, w0_chief, disturbances=disturbances)
        self.deputy = SatelliteAttitude(q0_dep, w0_dep, disturbances=disturbances)

    def deputy_eci(self):
        return lvlh_to_eci(self.rel, self.r_c, self.v_c)

    def step(self, dt, cmd_chief=None, cmd_dep=None):
        """cmd_* = (u_w, m_mtq), already saturated by actuators.py."""
        cmd_chief = (np.zeros(3), np.zeros(3)) if cmd_chief is None else cmd_chief
        cmd_dep = (np.zeros(3), np.zeros(3)) if cmd_dep is None else cmd_dep
        r_d, _ = self.deputy_eci()
        self.chief.step(dt, self.r_c, self.t, *cmd_chief)
        self.deputy.step(dt, r_d, self.t, *cmd_dep)
        self.r_c, self.v_c = propagate_two_body(self.r_c, self.v_c, dt)
        self.t += dt
        self.rel = cw_propagate(self.rel0, self.t)
