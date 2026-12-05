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
