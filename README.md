# ADCS SIL: attitude control and coordinated pointing of two 3U CubeSats

Final project, ADCS 2026-2, Universidad de Antioquia. Hybrid Track 1 + Track 4.

Status: M1 (truth plant) done. Next: B-dot detumbling.

## Layout
- `main.py`: runs the whole simulation and saves figures in `results/`
- `src/environment_plant.py`: truth plant (orbit, attitude dynamics, disturbances, CW deputy), 100 Hz
- `src/actuators.py`: wheel and magnetorquer limits
- `src/flight_software.py`: (coming) onboard algorithms, 10 Hz, never sees the true state
- `tests/`: validation of the plant

## Run
```
pip install -r requirements.txt
python main.py
python -m tests.test_plant
```
