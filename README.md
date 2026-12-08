# ADCS SIL: Attitude Control and Coordinated Pointing of Two 3U CubeSats

Final project, Attitude Determination and Control Systems (2026-2), Universidad de Antioquia.
Hybrid **Track 1** (non-linear attitude control) + **Track 4** (formation flying).
Author: Maria Alejandra Castillo Pereira.

## 1. Mission overview

Two identical 3U CubeSats (a *chief* and a *deputy*) fly in a 500 km circular sun-synchronous
orbit. Right after release both satellites tumble (10 deg/s per axis). The ADCS has to:

1. **Detumble** them with magnetorquers (B-dot law).
2. Point the **chief** at nadir with reaction wheels, using only noisy sensors.
3. Keep the **deputy** on a 250 m safety ellipse (Clohessy-Wiltshire) while it points its
   +z axis at the chief.

Each satellite is a 4 kg box (0.1 x 0.1 x 0.3 m) with three reaction wheels, three magnetorquers,
a gyroscope, a magnetometer and Sun sensors. Disturbances: gravity gradient and a residual
magnetic dipole. Eclipses (worst case, beta = 0, 37.8% of the orbit) are included.

## 2. SIL architecture (truth vs. flight software)

The simulated physical world and the onboard computer are in separate modules. The flight
software (FSW) **never reads a true state**: it only receives corrupted sensor packets and
returns commands, which are limited by the actuator models before reaching the plant.

```mermaid
flowchart LR
    subgraph TRUTH["Truth plant - environment_plant.py (100 Hz)"]
        ORB["Orbit: chief two-body, deputy CW"]
        DYN["Rigid body + reaction wheels"]
        DIS["Gravity gradient, residual dipole"]
    end
    SENS["Sensors - sensors.py<br/>gyro (bias drift), magnetometer,<br/>Sun sensor (none in eclipse),<br/>relative position"]
    subgraph FSW["Flight software - flight_software.py (10 Hz), blind to the truth"]
        EST["TRIAD + gyro filter"]
        REL["Relative navigation (deputy)"]
        MODE["Mode manager"]
        CTRL["B-dot / quaternion PID /<br/>momentum dumping"]
    end
    ACT["Actuators - actuators.py<br/>torque and dipole limits,<br/>zero-order hold"]
    TRUTH -- "true state" --> SENS
    SENS -- "noisy packets" --> FSW
    FSW -- "commands" --> ACT
    ACT -- "torques" --> TRUTH
```

The separation is checked automatically by `tests/test_decoupling.py` (the FSW module may not
import the plant or the sensor models). `src/models.py` holds pure functions (magnetic field,
eclipse, Clohessy-Wiltshire) that both sides can use; the FSW calls the magnetic field model
with its own, slightly wrong parameters (1 deg dipole tilt error).

| Part | Rate | Notes |
|---|---|---|
| Truth plant | 100 Hz (RK4) | a 0.1 s step is used in the long runs, see section 5 |
| Flight software | 10 Hz | commands are held between calls |

## 3. Repository layout

```
main.py                  single entry point (see section 4)
src/
  config.py              all parameters (orbit, satellite, actuators, sensors, gains)
  utils.py               quaternions (scalar last), RK4, LVLH frame
  models.py              magnetic field, eclipse, Clohessy-Wiltshire (shared pure functions)
  environment_plant.py   TRUTH: orbit, attitude dynamics with wheels, disturbances, deputy
  sensors.py             sensor models (noise, bias, eclipse)
  flight_software.py     FSW: B-dot, TRIAD + gyro filter, pointing control, dumping, relative nav
  actuators.py           actuator limits
  scenarios.py           the simulation stages (builds the loop, saves figures and metrics)
  formation_utils.py     CW vs. nonlinear comparison
tests/                   unit tests (run them with python -m tests.run_all)
scripts/tune_bdot.py     B-dot gain sweep
docs/figures/            reference figures used in this README
results/                 created by main.py (figures, metrics.json, summary.md)
```

## 4. Requirements and how to run

Python 3.9 or newer, and the two packages in `requirements.txt` (`numpy`, `matplotlib`).

```bash
git clone <https://github.com/MaleCP/adcs-sil.git>
cd adcs-sil
pip install -r requirements.txt

python main.py --fast        # quick check, about 5 minutes
python main.py               # full run used in the report, about 12-15 minutes
python main.py m2 m5         # only some stages (m1 to m5)
python -m tests.run_all      # unit tests, about 1 minute
```

The script prints the metrics as it goes and does not need any manual edit. It writes in `results/`:
one figure per stage, `metrics.json` with every number, and `summary.md` with the requirements
compared to the results. The times above are approximate and depend on the computer.

## 5. Stages and figures

| Stage | What it simulates | Figure |
|---|---|---|
| m1 | Truth plant checks: free tumble with disturbances, CW model vs. nonlinear orbit | `m1_free_tumble.png`, `m1_cw_vs_nonlinear.png` |
| m2 | B-dot detumbling, noisy magnetometer, 100 Hz plant / 10 Hz FSW | `m2_detumble.png` |
| m3 | Nadir pointing with wheels and **ideal** attitude sensors (control only), then tumble -> B-dot -> pointing for 10 orbits | `m3_acquisition.png`, `m3_long_run.png` |
| m4 | Same sequence with **real** sensors: gyro, magnetometer, Sun sensor, TRIAD + gyro filter, eclipses. Two cases: 1 deg onboard magnetic model error, and a perfect model | `m4_estimation.png` |
| m5 | Chief and deputy together: safety ellipse, deputy line-of-sight pointing | `m5_formation.png` |

The long runs (m3 long run, m4, m5) use a 0.1 s plant step, because the dynamics are slow and
a 100 Hz plant would take much longer. The flight software is called at every step, which is its
10 Hz rate. The m2 stage and the m3 acquisition use the 100 Hz plant in full mode; in `--fast`
mode they use 0.1 s and give practically the same numbers.

## 6. Results (full run)

| Requirement | Result | Target | Status |
|---|---|---|---|
| R1 detumble: body rate below 0.5 deg/s | 0.84 orbits | within 4 orbits | PASS |
| R2 chief nadir pointing, 95% (ideal sensors) | 0.034 deg | <= 2 deg | PASS |
| R2 chief nadir pointing, 95% (real sensors, perfect magnetic model) | 1.72 deg | <= 2 deg | PASS |
| R2 chief nadir pointing, 95% (real sensors, 1 deg model error) | 2.64 deg | <= 2 deg | **FAIL** |
| R3 minimum separation | 354 m | >= 250 m | PASS |
| R3 deputy line-of-sight pointing, 95% | 2.39 deg | <= 3 deg | PASS |
| R4 wheel momentum (maximum) | 2.9 mN m s | <= 12 mN m s | PASS |

The R2 failure with real sensors is a result, not a bug: with a magnetometer and a Sun sensor,
the accuracy is limited by the error of the onboard magnetic field model, not by sensor noise.
Reaching 2 deg with an imperfect model would need a better field model (IGRF) or a star tracker.

![Detumbling](docs/figures/m2_detumble.png)
![Estimation](docs/figures/m4_estimation.png)
![Formation](docs/figures/m5_formation.png)

## 7. Assumptions and limitations

- Two-body orbit for the chief, linear Clohessy-Wiltshire for the deputy. No J2 and no drag.
- Sun direction is constant over the run and lies in the orbit plane (worst-case eclipse).
- Wheel speeds (tachometers) and the orbit solution (GPS) are exact. Only attitude sensing,
  the magnetometer, and the relative position have noise.
- The effect of the magnetorquers on the magnetometer is not modeled.
- The deputy builds its LVLH frame from its own orbit (a difference of about 0.002 deg).
- The residual dipole, gyro noise and other values in `src/config.py` are typical CubeSat values
  chosen by the author, not data from a real satellite.

## 8. Notes

Generative AI assistance is documented in the AI Transparency Appendix of the final report.
