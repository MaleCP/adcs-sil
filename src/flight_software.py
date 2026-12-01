"""FLIGHT SOFTWARE: runs on the "onboard computer" at DT_FSW (10 Hz).

RULE: this file must never import environment_plant.py or read any true state.
Its only inputs are the sensor packets and its only outputs are actuator commands.
"""
import numpy as np
from . import config as cfg


class BDotController:
    """Detumbling law  m = -k * b_dot.
    b_dot is the time derivative of the measured magnetic field (in the body frame).
    It is computed by finite differences and smoothed with a first-order low-pass
    filter, because the magnetometer noise gets amplified by the derivative."""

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


class FlightSoftware:
    """Top-level FSW. For now it has a single mode (DETUMBLE); the pointing mode and
    the estimator will be added in the next milestones."""

    def __init__(self, k_bdot):
        self.mode = "DETUMBLE"
        self.bdot = BDotController(k_bdot)

    def step(self, packet):
        """packet: dict with the sensor readings. Returns a dict with the commands."""
        m_cmd = self.bdot.update(packet["b_body"])
        return {"u_w": np.zeros(3), "m_mtq": m_cmd}
