"""Sensor models. They take the TRUE value from the plant and return what the onboard
computer would actually receive: true value + bias + noise.
The flight software only ever sees the output of these functions."""
import numpy as np
from . import config as cfg
from . import models
from .utils import quat_to_dcm


class Magnetometer:
    """Three-axis magnetometer in the body frame.
    sigma: white noise per axis [T] (1 sigma). bias: constant offset [T]."""

    def __init__(self, sigma=cfg.MAG_NOISE, bias_sigma=cfg.MAG_BIAS, seed=1):
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma
        self.bias = self.rng.normal(0.0, bias_sigma, 3)   # fixed for the whole run

    def measure(self, b_body_true):
        return b_body_true + self.bias + self.rng.normal(0.0, self.sigma, 3)


class Gyro:
    """Rate gyro: w_meas = w + bias + noise, with the bias drifting as a random walk.
    Sampled once per FSW tick (dt = time between calls)."""

    def __init__(self, dt=cfg.DT_FSW, arw=cfg.GYRO_ARW, bias_rw=cfg.GYRO_BIAS_RW,
                 bias0=cfg.GYRO_BIAS0, seed=2):
        self.rng = np.random.default_rng(seed)
        self.dt, self.arw, self.bias_rw = dt, arw, bias_rw
        self.bias = self.rng.normal(0.0, bias0, 3)    # true bias (for plots only)

    def measure(self, w_true):
        self.bias = self.bias + self.bias_rw * np.sqrt(self.dt) * self.rng.normal(size=3)
        noise = self.arw / np.sqrt(self.dt) * self.rng.normal(size=3)
        return w_true + self.bias + noise


class SunSensor:
    """Sun direction in the body frame (unit vector) with an angular error.
    Returns None while the satellite is in eclipse."""

    def __init__(self, sigma=cfg.SUN_NOISE, seed=3):
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma

    def measure(self, s_body_true, eclipsed):
        if eclipsed:
            return None
        s = s_body_true + self.sigma * self.rng.normal(size=3)
        return s / np.linalg.norm(s)


class SensorSuite:
    """Everything the flight software receives, packed in one dictionary.
    ideal_attitude=True (used in M3 tests): the packet contains the exact attitude "q" and
    rate "w". ideal_attitude=False (M4): only gyro, magnetometer and Sun sensor, so the FSW
    has to estimate the attitude itself.
    Wheel momentum comes from the wheel tachometers, and r, v, t from an onboard orbit
    solution / clock; these are exact here."""

    def __init__(self, ideal_attitude=False, dt=cfg.DT_FSW, seed=0):
        """seed: use a different one for each satellite so their noise and biases differ."""
        self.mag = Magnetometer(seed=1 + 10 * seed)
        self.gyro = Gyro(dt=dt, seed=2 + 10 * seed)
        self.sun = SunSensor(seed=3 + 10 * seed)
        self.rng_rel = np.random.default_rng(4 + 10 * seed)
        self.ideal_attitude = ideal_attitude

    def measure(self, sat, r_eci, v_eci, t, rho_true=None):
        """rho_true: true relative position of this satellite w.r.t. the chief in the chief LVLH
        frame (only for the deputy). It is returned with noise, like an inter-satellite link."""
        C = quat_to_dcm(sat.q)
        b_true = C @ models.magnetic_field_eci(r_eci, t)
        eclipsed = models.in_eclipse(r_eci)
        packet = {"t": t, "b_body": self.mag.measure(b_true), "hw": sat.hw.copy(),
                  "r_eci": r_eci.copy(), "v_eci": v_eci.copy(),
                  "gyro": self.gyro.measure(sat.w),
                  "sun_body": self.sun.measure(C @ cfg.SUN_DIR_ECI, eclipsed)}
        if rho_true is not None:
            packet["rho_meas"] = rho_true + cfg.REL_POS_NOISE * self.rng_rel.normal(size=3)
        if self.ideal_attitude:
            packet["q"] = sat.q.copy()
            packet["w"] = sat.w.copy()
        return packet
