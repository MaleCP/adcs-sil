"""Gain sweep for the B-dot law (uses a coarse 0.1 s plant step to be fast).
Run:  python -m scripts.tune_bdot"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import config as cfg
from src.environment_plant import (SatelliteAttitude, circular_orbit_initial_state,
                                   propagate_two_body, magnetic_field_eci)
from src.utils import quat_to_dcm
from src.sensors import Magnetometer
from src.flight_software import FlightSoftware
from src.actuators import limit_magnetorquers


def run(k, n_orbits=2.0, dt=0.1):
    sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([10, 10, 10]))
    r, v = circular_orbit_initial_state()
    mag, fsw = Magnetometer(), FlightSoftware(k)
    t, m, ts, ws = 0.0, np.zeros(3), [], []
    for i in range(int(n_orbits * cfg.T_ORBIT / dt)):
        b = quat_to_dcm(sat.q) @ magnetic_field_eci(r, t)       # dt = DT_FSW here
        m = limit_magnetorquers(fsw.step({"b_body": mag.measure(b)})["m_mtq"])
        sat.step(dt, r, t, m_mtq=m)
        r, v = propagate_two_body(r, v, dt)
        t += dt
        if i % 100 == 0:
            ts.append(t / cfg.T_ORBIT); ws.append(np.rad2deg(np.linalg.norm(sat.w)))
    return np.array(ts), np.array(ws)


if __name__ == "__main__":
    plt.figure(figsize=(8, 5))
    for k in (1e4, 3e4, 1e5, 3e5):
        ts, ws = run(k)
        hit = ts[np.argmax(ws < 0.5)] if np.any(ws < 0.5) else float("nan")
        print(f"k = {k:.0e}: first below 0.5 deg/s at {hit:.2f} orbits")
        plt.semilogy(ts, ws, label=f"k = {k:.0e}")
    plt.axhline(0.5, color="r", ls="--")
    plt.xlabel("orbits"); plt.ylabel("|w| [deg/s]"); plt.legend(); plt.grid(alpha=0.3)
    plt.title("B-dot gain sweep"); plt.tight_layout()
    plt.savefig("results/m2_bdot_gain_sweep.png", dpi=150)
