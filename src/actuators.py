"""Actuator models: this is where the flight software commands get limited.
The FSW asks for a wheel torque and a magnetic dipole, the actuators give back what
the hardware can really do."""
import numpy as np
from . import config as cfg


def limit_wheels(u_cmd, hw, u_max=cfg.U_W_MAX, h_max=cfg.H_W_MAX):
    """Clip the torque, and stop pushing a wheel that is already at its momentum limit."""
    u = np.clip(u_cmd, -u_max, u_max)
    for i in range(3):
        if hw[i] >= h_max and u[i] > 0:
            u[i] = 0.0
        if hw[i] <= -h_max and u[i] < 0:
            u[i] = 0.0
    return u


def limit_magnetorquers(m_cmd, m_max=cfg.M_MTQ_MAX):
    return np.clip(m_cmd, -m_max, m_max)
