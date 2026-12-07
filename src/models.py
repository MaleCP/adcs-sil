"""Models shared by the truth plant and by the flight software (pure functions, no state).
The plant uses the "true" parameters; the FSW calls the same function with its own,
slightly different, onboard parameters (model error)."""
import numpy as np
from . import config as cfg


def magnetic_field_eci(r, t, tilt=cfg.DIPOLE_TILT, b0=cfg.B0):
    """Tilted dipole model. The dipole axis rotates with the Earth.
    The dipole moment points roughly to the geographic south, hence the minus sign."""
    m_hat = -np.array([np.sin(tilt) * np.cos(cfg.W_EARTH * t),
                       np.sin(tilt) * np.sin(cfg.W_EARTH * t),
                       np.cos(tilt)])
    rn = np.linalg.norm(r)
    r_hat = r / rn
    return b0 * (cfg.R_E / rn)**3 * (3 * (m_hat @ r_hat) * r_hat - m_hat)


def in_eclipse(r, s_hat=cfg.SUN_DIR_ECI):
    """Cylindrical shadow: behind the Earth (w.r.t. the Sun) and within one Earth radius."""
    along = r @ s_hat
    return along < 0 and np.linalg.norm(r - along * s_hat) < cfg.R_E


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
