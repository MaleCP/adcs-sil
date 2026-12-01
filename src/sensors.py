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
