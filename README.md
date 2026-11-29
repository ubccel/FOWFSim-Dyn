# FOWFSim-Dyn
A Python version of FOWFSim-Dyn

The original paper can be found in https://doi.org/10.1016/j.oceaneng.2021.109313
The downloaded version of this code can be found in FOWFSim-Dyn.pdf

The original MATLAB source code can be founded in "D:\2_PhD_UBC\Code\FOWFSimDyn1" or https://github.com/ubccel/FOWFSimDyn1

The goal of this repository is to recreate the Python version of FOWFSim-Dyn while making it easy to run and integrate wind farm control for floating offshore wind farm control research.

---

## Install

```powershell
conda activate ffconnect
pip install -e .[openfast]
```

Dependencies: numpy, scipy, pyyaml, matplotlib (`openfast_toolbox` to read FAST.Farm files).

## Quick start

**One-line run.** Predefine everything in a YAML file (see `configs/1x3.yaml`), then run:

```python
from fowfsim_dyn import FOWFSimDyn

sim = FOWFSimDyn.from_yaml("configs/1x3.yaml")
log = sim.run(t_end=2000, wind=("IW.dat" or (9.0, 270.0)))
sim.get_measure("power")            # (N,) W, current values
sim.log_array("platform_tdx")       # (steps, N) history
```

**Step by step, like ffconnect.**

```python
sim = FOWFSimDyn.from_fstf("DOFO-FOWF/dynamic_CaseCtrl/1x3.fstf")   # layout, DT_Low, TMax, IW.dat
sim.init()
for k in range(sim.max_iter):
    sim.set_wind(speed, direction)             # optional; otherwise the IW.dat wind is used
    sim.set_command(yaw=deg, turb_idx=i)       # pitch=deg, torque=N m (HSS) optional
    done = sim.step()                          # advances one control interval (dt = DT_Low)
    p = sim.get_measure("power")
sim.save_log("out.pkl")
```

**Digital twin next to FAST.Farm** (`digital_twin_loop.py`):

```python
twin.step()                                  # advance with the same commands as FAST.Farm
twin.sync_from_ffconnect(interface)          # platform position/velocity, yaw, rotor speed, pitch, torque
res = twin.rollout(yaw_schedule)             # what-if on a copy; the twin is not changed
snap = twin.get_state(); twin.set_state(snap); other = twin.copy()
```

`sync` only overwrites the turbine states. The wakes are not measured, so they keep propagating inside the twin.

## Conventions and units

| Quantity | Convention |
|---|---|
| Wind direction | FLORIS convention, deg (270 = flow towards +x). InflowWind direction `d` maps to `270 + d`. |
| Yaw | Deg in commands and logs, rad in `get_measure("yaw")` (as ffconnect). Positive counter-clockwise from +x, the same as OpenFAST `NacYaw`. |
| Torque | Generator (HSS) side, N m, as in ffconnect. The model multiplies it by the gearbox ratio (97). |
| Platform displacement | `platform_tdx/tdy` are relative to each turbine's neutral position (the `.fstf` `WT_X`, `WT_Y`), as in FAST.Farm. |
| Turbine index | `T0, T1, ...` follow your YAML / `.fstf` order. Internally turbines are sorted upstream to downstream. |

**Measures** (`get_measure`) use ffconnect names where they overlap:
- `power`, `yaw`, `pitch`, `torque`, `rotor_speed`, `generator_speed`;
- `platform_tdx/tdy/tvx/tvy`;
- `wind_speed`, `wind_direction`;
- twin-only extras: `thrust`, `ct`, `cp`, `tsr`, `incident_wind_x/y`, `shutdown`, `abs_position_x/y`, `mooring_force_x/y`.

## Model

FOWFSim-Dyn started as a faithful port of the MATLAB/Simulink code:
- `MainScript.m`: the mooring lookup table and the wake mesh;
- the `StateDerivVec` MATLAB Function block: the state derivatives.

It was then extended and tuned to match FAST.Farm. It runs in the 3-input mode: yaw + pitch + generator torque, with Cp/Ct from the NREL 5MW λ–β tables and rotor-speed dynamics. Pitch and torque that you don't command come from a built-in NREL 5MW baseline controller (OC3-Hywind variant), like DISCON in FAST.Farm. The paper's axial-induction mode is available with `solver.model: axial_induction`.

### Profiles

| Profile | What it is |
|---|---|
| `fastfarm` (**default**) | Tuned to 12 FAST.Farm runs and validated on 20 held-out runs. Values are in `fowfsim_dyn/data/profiles/fastfarm.yaml`, including provenance. |
| `matlab` | Faithful MATLAB port: every quirk on and all extensions neutral. Rotor diameter 125.88 m, line length 970 m. |

```python
FOWFSimDyn()                     # fastfarm
FOWFSimDyn(profile="matlab")     # faithful port
```

In YAML, write `profile: matlab`. Any entry can still be overridden on top of a profile.

### Extensions used by the `fastfarm` profile

All of them are neutral in the `matlab` profile.

| Option | Physics |
|---|---|
| `turbine.generator_efficiency` | 0.944, as in the ServoDyn files of the FAST.Farm cases |
| `turbine.shaft_tilt_deg`, `pitch_stiffness`, `hub_height` | 5° shaft tilt plus quasi-static platform pitch = thrust · hub height / K. Together they reduce the rotor-normal wind. |
| `turbine.cp_scale`, `ct_scale` | Scale the λ–β tables |
| `turbine.yaw_power_exp`, `yaw_thrust_exp` | Yaw losses: power ∝ cos^p(γ), thrust ∝ cos^q(γ) |
| `turbine.lin_damping_x/y`, `drag_scale`, `added_mass_scale` | Platform hydrodynamics. These replace MATLAB's −1e6·v damping. |
| `turbine.thrust_direction_factor` | The net rotor force points between the rotor axis (1) and the relative wind (0). Fitted at 0.92: FAST.Farm's sideways force under yaw is a few % smaller than thrust·sin(yaw). |
| `turbine.side_force_coeff`, `side_force_wake_coeff` | One-sided in-plane rotor force to the left of the rotor axis (+y for wind along +x), as a fraction of thrust that grows with the wake deficit at the rotor. FAST.Farm pushes every rotor, waked ones most, towards +y, the side set by the rotor's rotation sense. |
| `environment.lateral_advection` | Share of the free-stream crosswind that moves the wake centreline, so wakes follow wind-direction changes |
| `environment.init_wake_factor` | Scales the deficit right behind the rotor |
| `environment.wake_superposition: local` | Each wake's deficit is taken relative to its own turbine's inflow, so upstream deficits are not double-counted |
| `environment.wake_exp_const`, `gauss_std_slope`, `gauss_std_inter` | Wake expansion and Gaussian width (refitted) |
| `quirks.*` | The MATLAB bugs (quirks 1–6) are switched off |

There is also a new measure, `hub_wind_speed`: the Gaussian wake profile evaluated at the hub point.

`sim.set_platform_yaw(rad)` (or `sync` with `platform_yaw` in `fields` and a `platform_rdz` measurement) rotates the fairleads in the mooring model. It is off by default. Feeding FAST.Farm's measured platform yaw this way did not change the sway match.

### MATLAB quirks

Each quirk is tagged `MATLAB-QUIRK` in `fowfsim_dyn/model.py` and switched under `quirks:` in the config. All are on in the `matlab` profile; in `fastfarm` only `nan_to_zero` is on.

| Flag | MATLAB behaviour |
|---|---|
| `wake_slice_downstream_count` | upstream wake data sliced with the downstream turbine's point count |
| `preshut_index_shift` | upstream index shifted when the turbine in front is shut down |
| `clip_incident_wind` | downstream incident wind components clipped to >= 0 |
| `zero_wind_accel` | free-stream acceleration term set to 0 |
| `linear_damping` | extra −1e6·v platform damping (not in the paper) |
| `overlap_upstream_radius` | overlap-integral lower bound uses the upstream rotor radius |
| `nan_to_zero` | NaN/Inf replaced by 0 |

## Validation against FAST.Farm

### Data

There are 32 FAST.Farm (ffconnect) runs, listed in `configs/fastfarm_dataset.yaml`:
- `DOFO-FOWF/dynamic_Data`: 23 runs of 1x2, 1x3 and 1x3-na layouts with 5 s steps, steady or time-varying wind, and no-control or yaw-controlled operation (up to ±27°).
- `ETC-FOWF/Data`: 9 runs of 1x2 with 10 s steps, including ramp wind-direction changes of ±10° and runs up to 9000 s.

12 runs are used for tuning and the other 20 are held out.

### Comparing with a FAST.Farm run

```powershell
python compare_fastfarm.py <run name>    # replay one logged FAST.Farm run, overlay plot of both profiles
```

The batch validation and tuning scripts used to produce the results below are kept outside this repository. They are built on `fowfsim_dyn.validation` (dataset discovery, replay, metrics, parallel runner).

Replay modes (`fowfsim_dyn.validation.replay`):

| Mode | What it does |
|---|---|
| `free` | Same wind and yaw as FAST.Farm; the twin's platforms move freely |
| `synced` | Digital-twin mode: synced to the measured platform position/velocity and yaw after each step |
| `rollout` | Every 12 steps, the synced twin predicts 24 steps ahead with the logged yaw |

### Results

Averages over runs, statistics after the first 200 s:

| Held-out runs (20) | `matlab` | `fastfarm` |
|---|---|---|
| Farm power, mean abs bias (free) | 9.5 % | **1.2 %** |
| Farm power NRMSE (free) | 12.6 % | **2.7 %** |
| Surge, mean abs bias (free) | 4.0 m | **0.6 m** |
| Sway RMSE (free) | 32.4 m | **4.9 m** |
| Platform pitch, mean abs bias | 2.25° (not modelled) | **0.06°** |
| Farm-power RMSE of 120 s rollouts | 1.13 MW | **0.14 MW** |

The training runs give similar numbers (3.3 % farm-power NRMSE, 4.4 m sway RMSE, 0.14 MW rollout error), so the fit generalises.

Upstream-turbine power bias is 1–3 %. The largest remaining errors are still at the third in-line turbine of the 1x3 layout:
- its power is off by −10 % to +18 % depending on the run (was −16 % to +23 %);
- its sway RMSE is 3–18 m (was 5–25 m).

With platforms synced to FAST.Farm its power error halves, so the remaining part comes mostly from where it sits relative to two overlapping wakes. A 5000 s 1x3 run takes about 8–10 s.

## Live test: FAST.Farm + twin in the loop

`fowfsim_dyn.live.run_live` runs FAST.Farm through ffconnect (under `mpiexec`) with two twins in the loop:
- a **free** twin, which is never corrected;
- a **synced** twin, which is synced to the FAST.Farm measurements every step and makes 120 s rollout predictions.

Each run uses a private copy of the DOFO case in `outputs/live/cases/`; the DOFO folder is never edited. Two modes are available:
- *shadow*: a prescribed yaw schedule;
- *twinctrl*: twin rollouts choose the yaw.

```powershell
conda activate ffconnect
mpiexec -n 1 python digital_twin_loop.py --mode twinctrl --layout 1x3 --wind timeVaryingWind --tmax 5000
python digital_twin_loop.py --fake        # same loop with FOWFSim-Dyn standing in for FAST.Farm
```

FAST.Farm needs the env's `Library\bin` on `PATH` (activate the env). Without it, FAST.Farm exits at once and ffconnect waits forever. The batch scripts used for the 12 live runs below are kept outside this repository.

### Results

8 runs: 1x2 and 1x3, steady 10 m/s for 1500 s and time-varying wind for 5000 s, shadow and twinctrl. Judged against the agreed bar: does the twin *roughly approximate* FAST.Farm?

- **Coupling:** all 8 runs finished with no hang or NaN. The twin takes 0.03–0.06 s per 5 s step against FAST.Farm's 1.6–2.9 s; the twin controller adds 0.1–0.4 s per step.
- **Trends:** for each yaw step in the shadow runs, the twin gets the **sign of the per-turbine power change right 95 %** of the time (86 changes > 50 kW). The correlation is **0.90** and the median magnitude ratio 0.87. The sign of the sway change is right **94 %** of the time.
- **Level:**
  - free-twin farm power is within ±6 % of FAST.Farm (NRMSE 2.6–7.8 %);
  - upstream turbines are within 1 %;
  - waked turbines are 9–15 % low in the shadow runs;
  - surge bias is under 2.5 m.
  - 120 s rollout farm-power RMSE is 0.05–0.16 MW under twin control, and 0.28–0.50 MW under the shadow schedule, where 15–30° yaw steps fall inside the horizon.
- **Turbine controller** (first check against DISCON; there is no pitch activity at 9–10 m/s): rotor speed within 0.2–4.5 %, generator torque within 1–14 %. FAST.Farm power = 0.944 × torque × generator speed, which confirms the generator efficiency.
- **Closed loop, first controller** (`optimise: upstream`, last turbine held at 0°, 300 s look-ahead):
  - +16–31 % farm power over the no-control runs;
  - 1–11 % below the DOFO controllers (cde/tpbe/opbe).
- **Closed loop, extended controller** (the default: all turbines, 600 s look-ahead, two coordinate-descent passes, rollouts with one 5 s step per control step):
  - +29–37 % over no-control, on par with the DOFO controllers;
  - it finds the same opposite-sign yaw pattern;
  - the twin tracks FAST.Farm closely under it: free-twin farm-power NRMSE 1.3–4.4 %, 120 s rollout RMSE 0.06–0.26 MW.

  Farm power in MW, mean over the window:

  | Case (window) | No control | First twin controller | Extended twin controller | Best DOFO controller |
  |---|---|---|---|---|
  | 1x2 steady (200–1000 s) | 4.39 | 5.10 | **5.68** | 5.76 (tpbe) |
  | 1x3 steady (200–1000 s) | 5.67 | 7.26 | **7.33** | 7.61 (cde) |
  | 1x2 time-varying (200–5000 s) | 3.76 | 4.75 | **5.15** | 5.13 (tpbe) |
  | 1x3 time-varying (200–5000 s) | 4.93 | 6.41 | **6.77** | 6.87 (cde) |
- **Weak spots:** the most downstream turbine's sway (RMSE up to 22 m), and under-predicted power gains for some large wake-steering steps.

## Layout

```
fowfsim_dyn/        config, mooring, mesh, model, spline, integrator, controller, simulator, io_openfast, flowfield
fowfsim_dyn/data/   NREL 5MW Cp/Ct tables, parameter profiles (matlab, fastfarm)
fowfsim_dyn/validation/  FAST.Farm dataset, replay modes, metrics, parallel runner
fowfsim_dyn/live/   live FAST.Farm + twin loop: case copies, yaw schedule, twin controller, stand-in plant
configs/            example YAML (matches DOFO 1x3.fstf), FAST.Farm dataset list
run_standalone.py   example: one-line run, plots and flow snapshot
digital_twin_loop.py  example: FAST.Farm (ffconnect) + twin loop (--fake to try without FAST.Farm)
compare_fastfarm.py example: replay one FAST.Farm run in both profiles
```
