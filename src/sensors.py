"""Sensor models. They take the TRUE value from the plant and return what the onboard
computer would actually receive: true value + bias + noise.
The flight software only ever sees the output of these functions."""
import numpy as np


class Magnetometer:
    """Three-axis magnetometer in the body frame.
    sigma: white noise per axis [T] (1 sigma). bias: constant offset [T]."""

    def __init__(self, sigma=100e-9, bias_sigma=300e-9, seed=1):
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma
        self.bias = self.rng.normal(0.0, bias_sigma, 3)   # fixed for the whole run

    def measure(self, b_body_true):
        return b_body_true + self.bias + self.rng.normal(0.0, self.sigma, 3)


class SensorSuite:
    """Everything the flight software receives, packed in one dictionary.
    For milestone M3 the attitude and rate are IDEAL (exact): "q" and "w". In M4 they are
    replaced by gyro + TRIAD measurements and the FSW estimator.
    The magnetometer is already noisy. Wheel momentum comes from the wheel tachometers and
    r, v from an onboard orbit solution (GPS), both exact here."""

    def __init__(self, ideal_attitude=True):
        self.mag = Magnetometer()
        self.ideal_attitude = ideal_attitude

    def measure(self, sat, r_eci, v_eci, b_body_true):
        packet = {"b_body": self.mag.measure(b_body_true),
                  "hw": sat.hw.copy(), "r_eci": r_eci.copy(), "v_eci": v_eci.copy()}
        if self.ideal_attitude:
            packet["q"] = sat.q.copy()
            packet["w"] = sat.w.copy()
        return packet
