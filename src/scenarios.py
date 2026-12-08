"""SIL scenarios (the "test harness"): each stage builds the truth plant, the sensors and the
flight software, closes the loop, saves a figure in results/ and returns its metrics.

The flight software never sees anything of the truth plant: only sensors.py packets go in
and actuator commands come out (see sil_loop)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as cfg
from . import models
from .environment_plant import (TruthPlant, SatelliteAttitude, circular_orbit_initial_state,
                                propagate_two_body, gravity_gradient_torque, magnetic_field_eci)
from .utils import quat_to_dcm, quat_mult, quat_inv, quat_from_axis_angle, cross3
from .sensors import Magnetometer, SensorSuite
from .flight_software import FlightSoftware, nadir_reference
from .actuators import limit_magnetorquers, limit_wheels
from .formation_utils import cw_vs_nonlinear

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def stage_m1_free_tumble(n_orbits=1):
    """Uncontrolled tumbling CubeSat with disturbances on, to look at the truth plant."""
    sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([5, -3, 4]))
    r, v = circular_orbit_initial_state()
    dt, t = 0.1, 0.0          # slow rates here, so a coarser step is fine for the demo
    log = {k: [] for k in ("t", "w", "tau_gg", "tau_res", "b")}
    for k in range(int(n_orbits * cfg.T_ORBIT / dt)):
        if k % 10 == 0:                      # log at 1 Hz
            C = quat_to_dcm(sat.q)
            b = magnetic_field_eci(r, t)
            log["t"].append(t)
            log["w"].append(np.rad2deg(sat.w))
            log["tau_gg"].append(np.linalg.norm(gravity_gradient_torque(C @ r)))
            log["tau_res"].append(np.linalg.norm(cross3(cfg.M_RES, C @ b)))
            log["b"].append(np.linalg.norm(b) * 1e6)
        sat.step(dt, r, t)
        r, v = propagate_two_body(r, v, dt)
        t += dt
    t_orb = np.array(log["t"]) / 60
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t_orb, np.array(log["w"]))
    ax[0].set_ylabel("body rate [deg/s]"); ax[0].legend(["x", "y", "z"])
    ax[1].semilogy(t_orb, log["tau_gg"], label="gravity gradient")
    ax[1].semilogy(t_orb, log["tau_res"], label="residual dipole")
    ax[1].set_ylabel("disturbance torque [N m]"); ax[1].legend()
    ax[2].plot(t_orb, log["b"])
    ax[2].set_ylabel("|B| [uT]"); ax[2].set_xlabel("time [min]")
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle("M1: uncontrolled tumble with disturbances (1 orbit)")
    fig.tight_layout(); fig.savefig(f"{OUT}/m1_free_tumble.png", dpi=150); plt.close(fig)
    return {"b_min_uT": float(min(log["b"])), "b_max_uT": float(max(log["b"])),
            "gravity_gradient_max_Nm": float(max(log["tau_gg"])),
            "residual_dipole_max_Nm": float(max(log["tau_res"]))}


def stage_m1_formation(n_orbits=5):
    t, err, sep = cw_vs_nonlinear(n_orbits=n_orbits)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t / cfg.T_ORBIT, err)
    ax[0].set_ylabel("|CW - nonlinear| [m]")
    ax[1].plot(t / cfg.T_ORBIT, sep)
    ax[1].axhline(250, color="r", ls="--", label="250 m limit")
    ax[1].set_ylabel("separation [m]"); ax[1].set_xlabel("orbits"); ax[1].legend()
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle("M1: CW model vs nonlinear two-body relative motion")
    fig.tight_layout(); fig.savefig(f"{OUT}/m1_cw_vs_nonlinear.png", dpi=150); plt.close(fig)
    print(f"M1 CW vs nonlinear, {n_orbits} orbits: max error {err.max()*100:.1f} cm; "
          f"separation min {sep.min():.0f} m")
    return {"cw_max_error_cm": float(err.max() * 100), "min_separation_m": float(sep.min())}


def stage_m2_detumble(n_orbits=1.2, dt=cfg.DT_SIM):
    """B-dot detumbling. The plant runs at 100 Hz, the flight software at 10 Hz.
    Every 10 plant steps the FSW reads the (noisy) magnetometer and sends a new command,
    which is held constant until the next FSW call (zero-order hold)."""
    sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([10, 10, 10]))   # initial tumble
    r, v = circular_orbit_initial_state()
    mag = Magnetometer()
    fsw = FlightSoftware(k_bdot=cfg.K_BDOT)
    t = 0.0
    n_fsw = max(1, round(cfg.DT_FSW / dt))          # plant steps per FSW step (= 10 at 100 Hz)
    log_every = max(1, round(1.0 / dt))             # log once per second
    m_applied = np.zeros(3)
    log = {"t": [], "w": [], "m": []}
    for k in range(int(n_orbits * cfg.T_ORBIT / dt)):
        if k % n_fsw == 0:                          # ---- flight software tick ----
            b_true_body = quat_to_dcm(sat.q) @ magnetic_field_eci(r, t)
            packet = {"b_body": mag.measure(b_true_body)}      # only noisy data goes in
            cmd = fsw.step(packet)
            m_applied = limit_magnetorquers(cmd["m_mtq"])      # hardware limits
        sat.step(dt, r, t, m_mtq=m_applied)                    # ---- truth plant ----
        r, v = propagate_two_body(r, v, dt)
        t += dt
        if k % log_every == 0:                      # truth values, for plots only
            log["t"].append(t); log["w"].append(np.rad2deg(sat.w)); log["m"].append(m_applied.copy())
    t_min = np.array(log["t"]) / 60
    w = np.array(log["w"]); w_norm = np.linalg.norm(w, axis=1)
    below = np.where(w_norm < 0.5)[0]
    t_hit = None
    for i in below:                                  # first time it stays below 0.5 deg/s
        if np.all(w_norm[i:] < 0.5):
            t_hit = log["t"][i]; break
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t_min, w); ax[0].set_ylabel("body rate [deg/s]"); ax[0].legend(["x", "y", "z"])
    ax[1].semilogy(t_min, w_norm, label="|w|")
    ax[1].axhline(0.5, color="r", ls="--", label="0.5 deg/s requirement")
    ax[1].set_ylabel("|w| [deg/s]"); ax[1].legend()
    ax[2].plot(t_min, np.array(log["m"])); ax[2].set_ylabel("magnetorquer dipole [A m^2]")
    ax[2].axhline(cfg.M_MTQ_MAX, color="k", ls=":"); ax[2].axhline(-cfg.M_MTQ_MAX, color="k", ls=":")
    ax[2].set_xlabel("time [min]")
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle(f"M2: B-dot detumbling (k = {cfg.K_BDOT:.0e})")
    fig.tight_layout(); fig.savefig(f"{OUT}/m2_detumble.png", dpi=150); plt.close(fig)
    if t_hit is None:
        print("M2: |w| did NOT stay below 0.5 deg/s")
    else:
        print(f"M2: |w| stays below 0.5 deg/s from t = {t_hit/60:.1f} min "
              f"({t_hit/cfg.T_ORBIT:.2f} orbits), final |w| = {w_norm[-1]:.2f} deg/s")
    return {"t_below_0p5_orbits": None if t_hit is None else float(t_hit / cfg.T_ORBIT),
            "final_rate_deg_s": float(w_norm[-1]), "k_bdot": cfg.K_BDOT}


def pointing_error_deg(q, r, v):
    """TRUE pointing error w.r.t. nadir. Analysis only: the FSW never sees this."""
    q_ref, _ = nadir_reference(r, v)
    q_e = quat_mult(q, quat_inv(q_ref))
    return np.rad2deg(2 * np.arccos(min(1.0, abs(q_e[3]))))


def sil_loop(sat, fsw, T, dt, log_every=100, ideal=True):
    """Closed loop: truth plant every `dt`, flight software every DT_FSW.
    ideal=True: the FSW gets the exact attitude (M3). ideal=False: it only gets gyro,
    magnetometer and Sun sensor and has to estimate the attitude (M4).
    Returns a dictionary of telemetry (truth values are logged only for the plots)."""
    r, v = circular_orbit_initial_state()
    n_fsw = max(1, round(cfg.DT_FSW / dt))
    suite = SensorSuite(ideal_attitude=ideal, dt=n_fsw * dt)
    u = np.zeros(3); m = np.zeros(3); t = 0.0
    log = {k: [] for k in ("t", "w", "err", "est_err", "bias_err", "ecl", "hw", "u", "m", "mode")}
    for k in range(int(T / dt)):
        if k % n_fsw == 0:                                       # ---- FSW tick ----
            cmd = fsw.step(suite.measure(sat, r, v, t))          # noisy/limited inputs only
            u = limit_wheels(cmd["u_w"], sat.hw)                 # hardware limits
            m = limit_magnetorquers(cmd["m_mtq"])
        sat.step(dt, r, t, u_w=u, m_mtq=m)                       # ---- truth plant ----
        r, v = propagate_two_body(r, v, dt)
        t += dt
        if k % log_every == 0:
            log["t"].append(t); log["w"].append(np.rad2deg(np.linalg.norm(sat.w)))
            log["err"].append(pointing_error_deg(sat.q, r, v)); log["hw"].append(sat.hw.copy())
            log["u"].append(u.copy()); log["m"].append(m.copy()); log["mode"].append(fsw.mode)
            log["ecl"].append(models.in_eclipse(r))
            if fsw.q_hat is None:
                log["est_err"].append(np.nan)
            else:
                q_e = quat_mult(fsw.q_hat, quat_inv(sat.q))
                log["est_err"].append(np.rad2deg(2 * np.arccos(min(1.0, abs(q_e[3])))))
            log["bias_err"].append(np.rad2deg(np.linalg.norm(fsw.est.bias - suite.gyro.bias)))
    return {k: (np.array(x) if k != "mode" else x) for k, x in log.items()}


def stage_m3_acquisition(T=1500.0, dt=cfg.DT_SIM):
    """Pointing acquisition at the worst case (about 180 deg of initial error).
    Plant at 100 Hz, FSW at 10 Hz, starting directly in POINTING mode."""
    q0 = quat_from_axis_angle([1, 1, 1], np.deg2rad(120))
    sat = SatelliteAttitude(q0, np.deg2rad([0.3, -0.2, 0.25]))
    fsw = FlightSoftware(start_mode="POINTING")
    L = sil_loop(sat, fsw, T, dt, log_every=max(1, round(1.0 / dt)))
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].semilogy(L["t"], L["err"]); ax[0].set_ylabel("pointing error [deg]")
    ax[0].axhline(2.0, color="r", ls="--", label="2 deg requirement"); ax[0].legend()
    ax[1].plot(L["t"], L["u"] * 1e3); ax[1].set_ylabel("wheel torque [mN m]")
    ax[1].axhline(cfg.U_W_MAX * 1e3, color="k", ls=":"); ax[1].axhline(-cfg.U_W_MAX * 1e3, color="k", ls=":")
    ax[1].legend(["x", "y", "z"])
    ax[2].plot(L["t"], L["hw"] * 1e3); ax[2].set_ylabel("wheel momentum [mN m s]")
    ax[2].set_xlabel("time [s]")
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle("M3: nadir pointing acquisition (ideal attitude sensors)")
    fig.tight_layout(); fig.savefig(f"{OUT}/m3_acquisition.png", dpi=150); plt.close(fig)
    i2 = np.argmax(L["err"] < 2.0)
    print(f"M3 acquisition: error < 2 deg after {L['t'][i2]:.0f} s, "
          f"final error {L['err'][-1]:.3f} deg, max wheel torque {np.abs(L['u']).max()*1e3:.2f} mN m")
    return {"time_to_2deg_s": float(L["t"][i2]), "final_error_deg": float(L["err"][-1]),
            "max_wheel_torque_mNm": float(np.abs(L["u"]).max() * 1e3)}


def stage_m3_long(n_orbits=10, dt=0.1):
    """Full sequence: tumble -> B-dot -> pointing, for many orbits.
    Uses dt = 0.1 s for the plant (the dynamics are slow), so that 10 orbits run in
    a reasonable time; the FSW is called at every step, which is its 10 Hz rate."""
    sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([10, 10, 10]))
    fsw = FlightSoftware(start_mode="DETUMBLE", dt=dt)
    L = sil_loop(sat, fsw, n_orbits * cfg.T_ORBIT, dt, log_every=100)
    t_orb = L["t"] / cfg.T_ORBIT
    i_sw = L["mode"].index("POINTING")
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    ax[0].semilogy(t_orb, L["w"]); ax[0].set_ylabel("|w| [deg/s]")
    ax[1].semilogy(t_orb, L["err"]); ax[1].set_ylabel("pointing error [deg]")
    ax[1].axhline(2.0, color="r", ls="--")
    ax[2].plot(t_orb, L["hw"] * 1e3); ax[2].set_ylabel("wheel momentum [mN m s]")
    ax[2].axhline(0.8 * cfg.H_W_MAX * 1e3, color="r", ls="--", label="80% of limit"); ax[2].legend()
    ax[3].plot(t_orb, L["m"]); ax[3].set_ylabel("magnetorquer [A m^2]"); ax[3].set_xlabel("orbits")
    for a in ax:
        a.grid(alpha=0.3); a.axvline(t_orb[i_sw], color="g", ls=":")
    fig.suptitle(f"M3: detumble -> nadir pointing, {n_orbits} orbits (green: mode switch)")
    fig.tight_layout(); fig.savefig(f"{OUT}/m3_long_run.png", dpi=150); plt.close(fig)
    settled = L["t"] > L["t"][i_sw] + 1500
    print(f"M3 long run: switch to POINTING at {t_orb[i_sw]:.2f} orbits; "
          f"after settling, error 95% = {np.percentile(L['err'][settled], 95):.3f} deg, "
          f"max |h_w| = {np.abs(L['hw']).max()*1e3:.2f} mN m s (limit {cfg.H_W_MAX*1e3:.0f})")
    return {"switch_orbits": float(t_orb[i_sw]), "error_95_deg": float(np.percentile(L["err"][settled], 95)),
            "max_wheel_momentum_mNms": float(np.abs(L["hw"]).max() * 1e3), "n_orbits": n_orbits}


def stage_m4_estimation(n_orbits=4, dt=0.1, settle_orbits=2):
    """Full sequence (tumble -> B-dot -> pointing) with REAL sensors: gyro with bias drift,
    noisy magnetometer and Sun sensor (none in eclipse), TRIAD + gyro filter in the FSW.
    Two cases: (A) the onboard magnetic model has a 1 deg dipole-tilt error (default),
    (B) the onboard model is perfect. This shows what limits the accuracy."""
    results = {}
    for name, perfect in (("A: 1 deg model error", False), ("B: perfect model", True)):
        saved = (cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL)
        if perfect:
            cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL = cfg.DIPOLE_TILT, cfg.B0
        sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([10, 10, 10]))
        fsw = FlightSoftware(start_mode="DETUMBLE", dt=dt)
        results[name] = sil_loop(sat, fsw, n_orbits * cfg.T_ORBIT, dt, log_every=100, ideal=False)
        cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL = saved
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for name, L in results.items():
        t_orb = L["t"] / cfg.T_ORBIT
        ax[0].semilogy(t_orb, L["err"], label=name)
        ax[1].plot(t_orb, L["est_err"], label=name)
    L = results["A: 1 deg model error"]; t_orb = L["t"] / cfg.T_ORBIT
    ax[2].plot(t_orb, L["bias_err"]); ax[2].set_ylabel("gyro bias error [deg/s]")
    ax[0].axhline(2.0, color="r", ls="--"); ax[0].set_ylabel("true pointing error [deg]"); ax[0].legend()
    ax[1].set_ylabel("attitude estimation error [deg]"); ax[1].set_ylim(0, 8); ax[1].legend()
    ax[2].set_xlabel("orbits")
    for a in ax:
        a.grid(alpha=0.3)
        ecl = L["ecl"]                               # shade the eclipse
        a.fill_between(t_orb, 0, 1, where=ecl, transform=a.get_xaxis_transform(), color="k", alpha=0.08)
    fig.suptitle("M4: estimation with real sensors (grey = eclipse)")
    fig.tight_layout(); fig.savefig(f"{OUT}/m4_estimation.png", dpi=150); plt.close(fig)
    metrics = {}
    for name, L in results.items():
        i_sw = L["mode"].index("POINTING")
        steady = L["t"] > settle_orbits * cfg.T_ORBIT
        sun = steady & ~L["ecl"]; ecl = steady & L["ecl"]
        print(f"M4 [{name}]: switch at {L['t'][i_sw]/cfg.T_ORBIT:.2f} orbits | after {settle_orbits} orbits: "
              f"pointing error 95% = {np.percentile(L['err'][steady], 95):.2f} deg "
              f"(sun {np.percentile(L['err'][sun], 95):.2f}, eclipse max {L['err'][ecl].max():.2f}) | "
              f"estimation error 95% = {np.nanpercentile(L['est_err'][steady], 95):.2f} deg")
        metrics[name[0]] = {"case": name, "switch_orbits": float(L["t"][i_sw] / cfg.T_ORBIT),
                            "pointing_error_95_deg": float(np.percentile(L["err"][steady], 95)),
                            "sun_error_95_deg": float(np.percentile(L["err"][sun], 95)),
                            "eclipse_error_max_deg": float(L["err"][ecl].max()),
                            "estimation_error_95_deg": float(np.nanpercentile(L["est_err"][steady], 95)),
                            "max_wheel_momentum_mNms": float(np.abs(L["hw"]).max() * 1e3)}
    return metrics


def stage_m5_formation(n_orbits=4, dt=0.1, settle_orbits=2):
    """Two satellites in closed loop. Both start tumbling and use B-dot, then:
    - chief: points +z at nadir
    - deputy: flies the 250 m safety ellipse (Clohessy-Wiltshire) and points +z at the chief.
    Each satellite has its own flight software and its own (independent) sensors.
    The deputy also gets a noisy relative position measurement (1 m)."""
    plant = TruthPlant([0, 0, 0, 1], np.deg2rad([10, 10, 10]),
                       [0, 0, 0, 1], np.deg2rad([-8, 6, 9]))
    fsw_c = FlightSoftware(start_mode="DETUMBLE", dt=dt, reference="nadir")
    fsw_d = FlightSoftware(start_mode="DETUMBLE", dt=dt, reference="chief")
    suite_c, suite_d = SensorSuite(ideal_attitude=False, dt=dt, seed=0), SensorSuite(ideal_attitude=False, dt=dt, seed=1)
    cmd_c = (np.zeros(3), np.zeros(3)); cmd_d = (np.zeros(3), np.zeros(3))
    log = {k: [] for k in ("t", "err_c", "err_d", "sep", "hw_c", "hw_d", "ecl", "rel_err")}
    for k in range(int(n_orbits * cfg.T_ORBIT / dt)):
        r_d, v_d = plant.deputy_eci()
        out_c = fsw_c.step(suite_c.measure(plant.chief, plant.r_c, plant.v_c, plant.t))
        out_d = fsw_d.step(suite_d.measure(plant.deputy, r_d, v_d, plant.t, rho_true=plant.rel[:3]))
        cmd_c = (limit_wheels(out_c["u_w"], plant.chief.hw), limit_magnetorquers(out_c["m_mtq"]))
        cmd_d = (limit_wheels(out_d["u_w"], plant.deputy.hw), limit_magnetorquers(out_d["m_mtq"]))
        plant.step(dt, cmd_c, cmd_d)
        if k % 10 == 0:                              # log at 1 Hz (truth only for the plots)
            r_d, v_d = plant.deputy_eci()
            los = (plant.r_c - r_d) / np.linalg.norm(plant.r_c - r_d)
            z_b = quat_to_dcm(plant.deputy.q).T @ np.array([0.0, 0.0, 1.0])
            log["t"].append(plant.t)
            log["err_c"].append(pointing_error_deg(plant.chief.q, plant.r_c, plant.v_c))
            log["err_d"].append(np.rad2deg(np.arccos(np.clip(z_b @ los, -1, 1))))   # boresight error
            log["sep"].append(np.linalg.norm(plant.rel[:3]))
            log["hw_c"].append(np.abs(plant.chief.hw).max() * 1e3); log["hw_d"].append(np.abs(plant.deputy.hw).max() * 1e3)
            log["ecl"].append(models.in_eclipse(plant.r_c))
            log["rel_err"].append(np.linalg.norm(fsw_d.relnav.x[:3] - plant.rel[:3]))
    L = {k: np.array(v) for k, v in log.items()}
    t_orb = L["t"] / cfg.T_ORBIT
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    ax[0].semilogy(t_orb, L["err_c"], label="chief: nadir pointing error")
    ax[0].semilogy(t_orb, L["err_d"], label="deputy: boresight error to the chief")
    ax[0].axhline(3.0, color="r", ls="--", label="3 deg requirement"); ax[0].set_ylabel("pointing error [deg]"); ax[0].legend()
    ax[1].plot(t_orb, L["sep"]); ax[1].axhline(250, color="r", ls="--", label="250 m requirement")
    ax[1].set_ylabel("separation [m]"); ax[1].set_ylim(0, 600); ax[1].legend()
    ax[2].plot(t_orb, L["hw_c"], label="chief"); ax[2].plot(t_orb, L["hw_d"], label="deputy")
    ax[2].axhline(0.8 * cfg.H_W_MAX * 1e3, color="r", ls="--"); ax[2].set_ylabel("max wheel momentum [mN m s]")
    ax[2].set_xlabel("orbits"); ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
        a.fill_between(t_orb, 0, 1, where=L["ecl"], transform=a.get_xaxis_transform(), color="k", alpha=0.08)
    fig.suptitle("M5: formation flying, chief at nadir and deputy pointing at the chief (grey = eclipse)")
    fig.tight_layout(); fig.savefig(f"{OUT}/m5_formation.png", dpi=150); plt.close(fig)
    steady = L["t"] > settle_orbits * cfg.T_ORBIT
    print(f"M5: min separation {L['sep'].min():.0f} m | after {settle_orbits} orbits: chief error 95% = "
          f"{np.percentile(L['err_c'][steady], 95):.2f} deg, deputy boresight error 95% = "
          f"{np.percentile(L['err_d'][steady], 95):.2f} deg (max {L['err_d'][steady].max():.2f}) | "
          f"relative position filter error {L['rel_err'][steady].mean():.2f} m | "
          f"max wheel momentum {max(L['hw_c'].max(), L['hw_d'].max()):.1f} mN m s")
    return {"min_separation_m": float(L["sep"].min()),
            "chief_error_95_deg": float(np.percentile(L["err_c"][steady], 95)),
            "deputy_boresight_error_95_deg": float(np.percentile(L["err_d"][steady], 95)),
            "deputy_boresight_error_max_deg": float(L["err_d"][steady].max()),
            "relative_position_error_m": float(L["rel_err"][steady].mean()),
            "max_wheel_momentum_mNms": float(max(L["hw_c"].max(), L["hw_d"].max()))}
