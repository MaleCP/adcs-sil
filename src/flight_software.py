"""FLIGHT SOFTWARE: runs on the "onboard computer" at DT_FSW (10 Hz).

RULE: this file must never import the plant or the sensor models, and never read a
true state. Its only inputs are the sensor packets and its only outputs are
actuator commands.

Modes:  DETUMBLE (B-dot, magnetorquers only)  ->  POINTING (nadir, wheels + dumping)
"""
import numpy as np
from . import config as cfg
from . import models
from .utils import (lvlh_dcm, cross3, quat_mult, quat_inv, quat_to_dcm, dcm_to_quat, quat_normalize)


# =====================================================================
# Reference attitude: chief pointing at nadir
# =====================================================================
def nadir_reference(r, v):
    """Reference quaternion (inertial -> reference body) and reference angular rate
    (written in the reference body frame), from the orbit position r and velocity v.
    Body z points to the Earth, body y is minus the orbit normal, x completes
    (it points roughly along the velocity)."""
    z_b = -r / np.linalg.norm(r)
    h = np.cross(r, v)
    y_b = -h / np.linalg.norm(h)
    x_b = np.cross(y_b, z_b)
    C_ref = np.vstack([x_b, y_b, z_b])             # rows = body axes in the inertial frame
    w_inertial = h / np.dot(r, r)                  # orbital angular velocity vector
    return dcm_to_quat(C_ref), C_ref @ w_inertial


# =====================================================================
# Formation: relative navigation and line-of-sight reference (deputy)
# =====================================================================
class RelativeNav:
    """Smooths the noisy relative position measurement and gives a relative velocity.
    State x = [rho, rho_dot] in the chief LVLH frame. Each tick it is propagated with the
    Clohessy-Wiltshire solution and corrected with fixed alpha-beta gains:
        x <- CW(x, dt);   x_pos += alpha * r;   x_vel += beta/dt * r;   r = rho_meas - x_pos"""

    def __init__(self, dt=cfg.DT_FSW, alpha=cfg.ALPHA_REL, beta=cfg.BETA_REL, n=cfg.N_ORBIT):
        self.dt, self.alpha, self.beta, self.n = dt, alpha, beta, n
        self.x = None

    def update(self, rho_meas):
        if self.x is None:                     # first sample: position only, velocity unknown
            self.x = np.concatenate([rho_meas, np.zeros(3)])
            return self.x
        self.x = models.cw_propagate(self.x, self.dt, self.n)
        r = rho_meas - self.x[:3]
        self.x[:3] += self.alpha * r
        self.x[3:] += self.beta / self.dt * r
        return self.x


def _los_dcm_lvlh(rho):
    """Reference attitude (LVLH -> body) that points body +z at the chief.
    Line of sight u = -rho/|rho|; body y = u x (radial axis), body x completes the triad."""
    u = -rho / np.linalg.norm(rho)
    y = cross3(u, np.array([1.0, 0.0, 0.0]))
    y = y / np.linalg.norm(y)                  # fails only if u is radial (never on our ellipse)
    return np.vstack([cross3(y, u), y, u])


def los_reference(x_rel, r_dep, v_dep, dt, n):
    """Reference quaternion (inertial -> body) and rate (body frame) that make the deputy
    point +z at the chief. x_rel: filtered relative state [rho, rho_dot] in LVLH.
    The LVLH frame is built from the deputy's own r, v (it differs from the chief's one by
    about rho/a = 4e-5 rad, which is negligible)."""
    D = lvlh_dcm(r_dep, v_dep)                 # inertial -> LVLH
    C_L = _los_dcm_lvlh(x_rel[:3])             # LVLH -> reference body
    C_next = _los_dcm_lvlh(models.cw_propagate(x_rel, dt, n)[:3])
    S = -((C_next - C_L) / dt) @ C_L.T         # = skew(w_rel): rate of the reference vs LVLH
    w_rel = np.array([S[2, 1], S[0, 2], S[1, 0]])
    w_ref = w_rel + C_L @ np.array([0.0, 0.0, n])     # + rotation of the LVLH frame itself
    return dcm_to_quat(C_L @ D), w_ref


# =====================================================================
# Attitude estimation: TRIAD + gyro (complementary filter)
# =====================================================================
def triad(s_b, b_b, s_i, b_i):
    """TRIAD attitude from two vector pairs. The Sun (more accurate) is the primary vector.
    s_b, b_b: measured in the body frame.  s_i, b_i: known in the inertial frame.
    Returns the quaternion (inertial -> body), or None if the vectors are almost parallel."""
    def frame(v1, v2):
        t1 = v1 / np.linalg.norm(v1)
        t2 = cross3(v1, v2)
        n2 = np.linalg.norm(t2)
        if n2 < cfg.TRIAD_MIN_SIN * np.linalg.norm(v1) * np.linalg.norm(v2):
            return None
        t2 = t2 / n2
        return np.column_stack([t1, t2, cross3(t1, t2)])
    Mb, Mi = frame(s_b, b_b), frame(s_i, b_i)
    if Mb is None or Mi is None:
        return None
    return dcm_to_quat(Mb @ Mi.T)


class AttitudeEstimator:
    """Complementary filter: the gyro propagates the attitude, TRIAD corrects it, and the
    same correction is used to estimate the gyro bias.

        e      = 2 * vector part of (q_triad (x) q_hat^-1)     (attitude error, body frame)
        w_corr = gyro - bias_hat + Kp * e
        bias_hat <- bias_hat - Ki * e * dt

    In eclipse there is no Sun vector: no TRIAD, so it runs on the gyro alone."""

    def __init__(self, dt=cfg.DT_FSW, kp=cfg.KP_EST, ki=cfg.KI_EST):
        self.dt, self.kp, self.ki = dt, kp, ki
        self.q = None                          # not initialised until the first TRIAD
        self.bias = np.zeros(3)
        self.triad_used = False                # telemetry

    def update(self, gyro, s_b, b_b, t, r_eci):
        w = gyro - self.bias
        q_t = None
        if s_b is not None:                    # Sun available (not in eclipse)
            b_i = models.magnetic_field_eci(r_eci, t, cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL)
            q_t = triad(s_b, b_b, cfg.SUN_DIR_ECI, b_i)
        self.triad_used = q_t is not None
        w_corr = w
        if self.q is None:
            if q_t is None:
                return w                       # still no Sun: cannot start yet
            self.q = q_t                       # first fix; it is then propagated like any other
        elif q_t is not None:
            q_err = quat_mult(q_t, quat_inv(self.q))
            if q_err[3] < 0:
                q_err = -q_err
            e = 2 * q_err[:3]
            w_corr = w + self.kp * e
            self.bias = self.bias - self.ki * e * self.dt
        th = np.linalg.norm(w_corr) * self.dt
        if th > 0:
            dq = np.concatenate([w_corr / np.linalg.norm(w_corr) * np.sin(th / 2), [np.cos(th / 2)]])
            self.q = quat_normalize(quat_mult(dq, self.q))     # body-rate propagation
        return w


# =====================================================================
# Controllers
# =====================================================================
class BDotController:
    """Detumbling law  m = -k * b_dot.
    b_dot is the time derivative of the measured magnetic field (body frame), computed by
    finite differences and smoothed with a first-order low-pass filter, because the
    derivative amplifies the magnetometer noise."""

    def __init__(self, k, dt=cfg.DT_FSW, tau_filter=2.0):
        self.k = k
        self.dt = dt
        self.alpha = dt / (tau_filter + dt)    # filter coefficient (0..1)
        self.b_prev = None
        self.bdot_filt = np.zeros(3)

    def update(self, b_meas):
        if self.b_prev is None:                # first sample: nothing to differentiate yet
            self.b_prev = b_meas.copy()
            return np.zeros(3)
        bdot_raw = (b_meas - self.b_prev) / self.dt
        self.b_prev = b_meas.copy()
        self.bdot_filt += self.alpha * (bdot_raw - self.bdot_filt)
        return -self.k * self.bdot_filt        # magnetic dipole command [A m^2]


class PointingController:
    """Non-linear quaternion feedback with an integral term and anti-windup.

    error quaternion   q_e = q (x) q_ref^-1       (rotation from reference to actual body)
    rate error         w_e = w - C(q_e) w_ref
    desired torque     tau = -Kp q_e,v - Kd w_e - Ki xi
    wheel torque       u   = -tau - w x (J w + h_w)     (cancels the gyroscopic term)
    The sign of q_e,4 is used to always take the short way round.
    The integral term is only active for small errors (|q_e,v| < Q_INT): during a large slew
    it would just accumulate and cause a big overshoot. On top of that, back-calculation
    anti-windup bleeds the integrator whenever the wheel torque saturates."""

    def __init__(self, J=cfg.J, wn=cfg.OMEGA_N, zeta=cfg.ZETA, c=cfg.KI_C,
                 k_aw=cfg.K_AW, u_max=cfg.U_W_MAX):
        self.J = J
        Jd = np.diag(J)
        self.Kp = 2 * wn**2 * Jd
        self.Kd = 2 * zeta * wn * Jd
        self.Ki = 2 * c * Jd
        self.k_aw = k_aw
        self.u_max = u_max
        self.xi = np.zeros(3)                  # integral state
        self.q_e = np.array([0, 0, 0, 1.0])    # last error quaternion (for telemetry)

    def update(self, q, w, hw, q_ref, w_ref, dt):
        q_e = quat_mult(q, quat_inv(q_ref))
        if q_e[3] < 0:                         # shortest rotation
            q_e = -q_e
        self.q_e = q_e
        w_e = w - quat_to_dcm(q_e) @ w_ref
        tau = -self.Kp * q_e[:3] - self.Kd * w_e - self.Ki * self.xi
        u_cmd = -tau - cross3(w, self.J @ w + hw)
        u_sat = np.clip(u_cmd, -self.u_max, self.u_max)
        if np.linalg.norm(q_e[:3]) > cfg.Q_INT:
            self.xi[:] = 0.0                   # large error: integral switched off
        else:                                  # small error: integrate + anti-windup
            self.xi += dt * (q_e[:3] + self.k_aw * (u_sat - u_cmd) / self.Ki)
        return u_sat


def momentum_dumping(b, hw, k_h=cfg.K_H):
    """Magnetic dipole that produces a torque -k_h * hw (only the part of hw that is
    perpendicular to b can be dumped, since m x b is always perpendicular to b)."""
    return -(k_h / (b @ b)) * cross3(b, hw)


# =====================================================================
# Top level
# =====================================================================
class FlightSoftware:
    def __init__(self, k_bdot=cfg.K_BDOT, start_mode="DETUMBLE", dt=cfg.DT_FSW, reference="nadir"):
        """reference: "nadir" (chief) or "chief" (deputy: point +z at the other satellite)."""
        self.mode = start_mode
        self.dt = dt
        self.reference = reference
        self.relnav = RelativeNav(dt=dt)
        self.bdot = BDotController(k_bdot, dt=dt)
        self.pointing = PointingController()
        self.est = AttitudeEstimator(dt=dt)
        self._below = 0                        # consecutive ticks with low rate
        self.q_hat = None                      # latest attitude estimate (telemetry)

    def _attitude(self, packet):
        """Attitude and rate used by the controller: the exact ones if the packet has them
        (ideal sensors, M3 tests), otherwise the ones from the estimator."""
        if "q" in packet:
            return packet["q"], packet["w"]
        w_hat = self.est.update(packet["gyro"], packet["sun_body"], packet["b_body"],
                                packet["t"], packet["r_eci"])
        return self.est.q, w_hat

    def step(self, packet):
        """packet: dict with the sensor readings. Returns a dict with the commands."""
        b = packet["b_body"]
        if self.reference == "chief" and "rho_meas" in packet:
            self.relnav.update(packet["rho_meas"])            # keep it converging from the start
        q_hat, w_hat = self._attitude(packet) if ("q" in packet or "gyro" in packet) else (None, None)
        self.q_hat = q_hat
        # ---- mode logic ----
        if self.mode == "DETUMBLE" and w_hat is not None:
            if np.linalg.norm(w_hat) < np.deg2rad(cfg.W_SWITCH):
                self._below += 1
            else:
                self._below = 0
            # with the estimator, only switch while TRIAD is working (Sun visible), so we do not
            # start pointing in eclipse with a gyro-only estimate that has not converged yet
            healthy = q_hat is not None and ("q" in packet or self.est.triad_used)
            if self._below >= cfg.N_SWITCH and healthy:
                self.mode = "POINTING"
        # ---- commands ----
        if self.mode == "DETUMBLE":
            return {"u_w": np.zeros(3), "m_mtq": self.bdot.update(b), "mode": self.mode}
        if self.reference == "chief":
            q_ref, w_ref = los_reference(self.relnav.x, packet["r_eci"], packet["v_eci"], self.dt, cfg.N_ORBIT)
        else:
            q_ref, w_ref = nadir_reference(packet["r_eci"], packet["v_eci"])
        u = self.pointing.update(q_hat, w_hat, packet["hw"], q_ref, w_ref, self.dt)
        m = momentum_dumping(b, packet["hw"])
        return {"u_w": u, "m_mtq": m, "mode": self.mode}
