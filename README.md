# FOWFSim-Dyn
A Python version of FOWFSim-Dyn, a low-order dynamic floating offshore wind farm model (MATLAB source code: https://github.com/ubccel/FOWFSimDyn1, and published journal paper: https://doi.org/10.1016/j.oceaneng.2021.109313). 

Floating offshore wind farm models span a range of fidelity. At one end are steady-state engineering models such as FOWFSim, which compute the equilibrium platform positions and steady wakes for a given wind condition: fast and well suited to optimisation, but unable to represent transients. At the other end are mid-fidelity tools such as FAST.Farm, which couple a full aero-hydro-servo-elastic OpenFAST model of each turbine with a dynamic wake model based on the thin-shear-layer approximation of the Navier–Stokes equations, and high-fidelity large-eddy simulations. These resolve the dynamics in detail, but they are expensive to run and not in a form that a controller can use directly.

FOWFSim-Dyn sits between the two. It is a low-order dynamic model in which platform surge and sway, rotor speed and the wakes evolve in time, so it captures time-varying wind, platform motion and wake transport delays, which FOWFSim cannot. Unlike FAST.Farm, it is a compact explicit state-space model, $\dot x = f(x, u, d)$, that runs roughly 30–100× faster in our tests, which makes it suitable for model-based control, state estimation and real-time digital twins. The price is lower fidelity: no turbulence or wake meandering, platform motion in surge and sway only, and no structural dynamics.

The integration with FAST.Farm in this repository is done by using a self-developed interface ffconnect (source code: https://github.com/ubccel/PyConnectFastFarm, and technical report: https://arxiv.org/pdf/2607.16386).

The goal of this repository is to recreate the Python version of FOWFSim-Dyn while making it easy to run and integrate wind farm control for floating offshore wind farm control research.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Model](#model)
  - [Profiles](#profiles)
- [Validation against FAST.Farm](#validation-against-fastfarm)
  - [Results](#results)
- [Live test: FAST.Farm + twin in the loop](#live-test-fastfarm--twin-in-the-loop)
- [Layout](#layout)
- [Appendix](#appendix)
  - [A. Conventions and units](#a-conventions-and-units)
  - [B. Workflow](#b-workflow)
  - [C. Extensions used by the tuned profiles](#c-extensions-used-by-the-tuned-profiles)
  - [D. Model equations](#d-model-equations)
    - [D.1 Setting and notation](#d1-setting-and-notation)
    - [D.2 States, inputs, disturbances, outputs](#d2-states-inputs-disturbances-outputs)
    - [D.3 State equation f](#d3-state-equation-f)
    - [D.4 Algebraic maps inside f](#d4-algebraic-maps-inside-f)
    - [D.5 Output map g](#d5-output-map-g)
    - [D.6 Axial-induction mode](#d6-axial-induction-mode)
    - [D.7 Baseline controller (closed loop)](#d7-baseline-controller-closed-loop)
    - [D.8 Parameters and quirks](#d8-parameters-and-quirks)
    - [D.9 Remarks for control and optimisation](#d9-remarks-for-control-and-optimisation)
  - [E. Comparison with FAST.Farm and FOWFSim](#e-comparison-with-fastfarm-and-fowfsim)
    - [E.1 Simulation approach and wake dynamics](#e1-simulation-approach-and-wake-dynamics)
    - [E.2 Wake phenomena](#e2-wake-phenomena)
    - [E.3 Turbine system model and DOFs](#e3-turbine-system-model-and-dofs)
    - [E.4 Mooring](#e4-mooring)
    - [E.5 Hydrodynamics](#e5-hydrodynamics)
    - [E.6 Other differences](#e6-other-differences)
    - [E.7 FAST.Farm settings in the validation cases](#e7-fastfarm-settings-in-the-validation-cases)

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

**Step by step, like FAST.Farm + ffconnect.**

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

**Digital twin next to FAST.Farm** (`option2_as_digital_twin.py`):

```python
twin.step()                                  # advance with the same commands as FAST.Farm
twin.sync_from_ffconnect(interface)          # platform position/velocity, yaw, rotor speed, pitch, torque
res = twin.rollout(yaw_schedule)             # what-if on a copy; the twin is not changed
snap = twin.get_state(); twin.set_state(snap); other = twin.copy()
```

`sync` only overwrites the turbine states. The wakes are not measured, so they keep propagating inside the twin.

## Model

FOWFSim-Dyn started as a faithful port of the original MATLAB/Simulink code. It was then extended and tuned to match FAST.Farm. It runs in the 3-input mode: yaw + pitch + generator torque, with Cp/Ct from the NREL 5MW λ–β tables and rotor-speed dynamics. Pitch and torque fine-tuning using a built-in NREL 5MW baseline controller (OC3-Hywind variant), like DISCON in FAST.Farm. The paper's axial-induction mode (yaw + axial induction factor, actuator-disc Cp/Ct, no rotor dynamics) is available with `solver.model: axial_induction` and has its own fitted profile, `tuned_ai`.

### Profiles

Both profiles run the same model and physics; only the parameter values differ.

| Profile | What it is |
|---|---|
| `tuned_ti` (**default**) | Three-input model (`three_input`) tuned to 12 FAST.Farm runs and validated on 20 held-out runs. Values are in `fowfsim_dyn/data/profiles/tuned_ti.yaml`, including provenance. The old name `tuned` still works (deprecated alias). |
| `tuned_ai` | Axial-induction model (`axial_induction`) tuned to the same 12 runs and validated on the same 20. It also sets `solver.model` and the fitted induction factor `initial.axial_induction`. Values are in `fowfsim_dyn/data/profiles/tuned_ai.yaml`. |
| `original` | Paper / MATLAB values (faithful port): every quirk on and all extensions neutral. Rotor diameter 125.88 m, line length 970 m. |

```python
FOWFSimDyn()                     # tuned_ti (three-input)
FOWFSimDyn(profile="tuned_ai")   # axial induction: sim.set_command(axial_induction=0.2, turb_idx=0)
FOWFSimDyn(profile="original")   # faithful port
```

In YAML, write `profile: original`. Any entry can still be overridden on top of a profile.

A tuned profile is only valid for the model it was fitted for: `tuned_ti` with `axial_induction` (or `tuned_ai` with `three_input`) gives a warning.

The options the tuned profiles change are described in [Appendix C](#c-extensions-used-by-the-tuned-profiles), and the model equations in state-space form are in [Appendix D](#d-model-equations).

## Validation against FAST.Farm

Experiments were conducted to compare FOWFSim-Dyn with FAST.Farm in various wind conditions and wind farm configurations.

### Results

Averages over runs, statistics after the first 200 s:

| Held-out runs (20) | `original` (three-input) | `tuned_ti` (three-input) | `original` (axial induction) | `tuned_ai` (axial induction) |
|---|---|---|---|---|
| Farm power, mean abs bias (free) | 9.5 % | **1.2 %** | 25.9 % | **0.8 %** |
| Farm power NRMSE (free) | 12.6 % | **2.7 %** | 28.1 % | **2.6 %** |
| Surge, mean abs bias (free) | 4.0 m | **0.6 m** | 5.0 m | **0.5 m** |
| Sway RMSE (free) | 32.4 m | **4.9 m** | 31.3 m | **4.9 m** |
| Platform pitch, mean abs bias | 2.25° (not modelled) | **0.06°** | 2.25° (not modelled) | **0.05°** |
| Farm-power RMSE of 120 s rollouts | 1.13 MW | **0.14 MW** | 2.68 MW | **0.13 MW** |

The training runs give similar numbers (`tuned_ti`: 3.3 % farm-power NRMSE, 4.4 m sway RMSE, 0.14 MW rollout error; `tuned_ai`: 3.2 %, 4.5 m, 0.13 MW), so the fits generalise. The two tuned profiles are not interchangeable: `tuned_ti` values run in the axial-induction model give 21.0 % farm-power NRMSE (held out). All runs are at 9–10 m/s (below rated), so the `tuned_ai` rated-power cap (D.6) is never active in them. Above rated, its steady power and thrust curves follow `tuned_ti` (5.0 MW; region-3 thrust within about 6–12 %, see D.6).

## Live test: FAST.Farm + twin in the loop

`fowfsim_dyn.live.run_live` runs FAST.Farm through ffconnect with two twins in the loop: a **free** twin that is never corrected, and a **synced** twin that is synced to the FAST.Farm measurements every step and makes 120 s rollout predictions.

In 8 live runs (1x2 and 1x3, steady and time-varying wind), the twin got the sign of the per-turbine power change after a yaw step right 95 % of the time while running roughly 30–100× faster than FAST.Farm. A yaw controller built on twin rollouts gained 29–37 % farm power over no control, on par with the DOFO controllers.

## Layout

```
fowfsim_dyn/                config, mooring, mesh, model, spline, integrator, controller, simulator, io_openfast, flowfield
fowfsim_dyn/data/           NREL 5MW Cp/Ct tables, parameter profiles (original, tuned_ti, tuned_ai)
fowfsim_dyn/validation/     FAST.Farm dataset, replay modes, metrics, parallel runner
fowfsim_dyn/live/           live FAST.Farm + twin loop: case copies, yaw schedule, twin controller, stand-in plant
configs/                    example YAML (matches DOFO 1x3.fstf), FAST.Farm dataset list
option1_standalone.py       example: one-line run, plots and flow snapshot
option2_as_digital_twin.py  example: FAST.Farm (ffconnect) + twin loop (--fake to try without FAST.Farm)
compare_fastfarm.py         example: replay one FAST.Farm run in both profiles
```

## Appendix

Technical details: conventions, the internal workflow, the FAST.Farm extensions, the model equations, and a comparison with FAST.Farm and FOWFSim.

### A. Conventions and units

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
- twin-only extras: `thrust`, `ct`, `cp`, `tsr`, `incident_wind_x/y`, `shutdown`, `abs_position_x/y`, `mooring_force_x/y`, `axial_induction` (effective $a$ after the `max_axial_induction` clip and the rated-power cap; axial-induction model only).

### B. Workflow

How a run flows from input to output. The loop has the same shape as
`ffconnect.FastFarmInterface`, and internally the model runs in upstream-first
turbine order while every user-facing array is in the YAML / `.fstf` order.

```mermaid
flowchart TD
    A["Input: configs/1x3.yaml / .fstf / dict"] --> B["load_config<br/>profile &lt; source &lt; overrides<br/>(config.py)"]
    B --> C["FOWFSimDyn / from_yaml / from_fstf<br/>(simulator.py)"]
    C --> D["init()<br/>build_params + initial_state<br/>(model.py, mesh.py, mooring.py)"]
    D --> E{"time loop: run() / step()"}
    E --> F["set_wind / set_command<br/>+ WindProfile (io_openfast.py)"]
    F --> G["_resolve_inputs<br/>commands + baseline controller (controller.py)"]
    G --> H["evaluate()<br/>StateDerivVec port: wakes, aero, platform, rotor (model.py)"]
    H --> I["integrator rk4 / ode3 / euler (integrator.py)"]
    I --> J["Outputs + log (one dict per control step)"]
    J --> E
    J --> K["get_measure / save_log / log_array"]
```

1. **Configuration.** `FOWFSimDyn(config, profile=..., **overrides)` goes through
   `load_config`, which layers `profile < source < overrides` (`config.py:277`).
   `from_fstf` additionally reads the layout, `DT_Low`, `TMax`, the InflowWind
   file and each turbine's initial conditions (`simulator.py:73`).
2. **Initialisation.** `init()` (`simulator.py:142`) picks the starting wind
   (InflowWind profile at t = 0, otherwise `initial`), calls `build_params`
   (turbine order, wake mesh, mooring table, NREL 5MW Cp/Ct table, wake-expansion
   rate) (`model.py:156`), and sets the initial rotor speed: `initial.rotor_speed`
   if given (e.g. from the `.fstf` ElastoDyn files), otherwise optimal TSR capped
   at rated. It then calls `initial_state` (platforms at neutral position +
   `initial_offsets` with zero velocity, wake seeded along the wind)
   (`model.py:233`), resets the baseline controller and clears the log.
3. **Stepping.** Each control interval `dt_ctrl` is split into `dt` substeps. Per
   substep, `_resolve_inputs` merges the yaw / pitch / torque commands with the
   baseline controller (`simulator.py:303`), `evaluate()` computes `(xdot, outputs)`
   as a port of the MATLAB `StateDerivVec` (`model.py:293`), and the integrator
   advances the state.
4. **Outputs.** After the substeps, `step()` calls `_update_outputs()`
   (`simulator.py:346`), which runs `evaluate` once more at the new state and
   stores its `Outputs` (power, Cp/Ct, TSR, thrust, mooring force, incident / hub
   wind, platform pitch, shutdown). `get_measure` (`simulator.py:360`) returns
   ffconnect names and units in user turbine order, built from three sources:
   `Outputs` (e.g. `power` × generator efficiency, `wind_speed`, `thrust`), the
   state vector (`platform_tdx/tdy/tvx/tvy`, `rotor_speed`), and the held / applied
   inputs (`yaw` command, applied `pitch` and `torque`). Each `step()` appends one
   dict to `log`; `save_log` pickles it and `log_array` stacks one quantity.

### C. Extensions used by the tuned profiles

All of them are neutral in the `original` profile. Their fitted values are listed in [D.8](#d8-parameters-and-quirks).

| Option | Physics |
|---|---|
| `turbine.generator_efficiency` | 0.944, as in the ServoDyn files of the FAST.Farm cases |
| `turbine.shaft_tilt_deg`, `pitch_stiffness`, `hub_height` | 5° shaft tilt plus quasi-static platform pitch = thrust · hub height / K. Together they reduce the rotor-normal wind. |
| `turbine.cp_scale`, `ct_scale` | Scale the λ–β tables |
| `turbine.yaw_power_exp`, `yaw_thrust_exp` | Yaw losses: power ∝ cos^p(γ), thrust ∝ cos^q(γ) |
| `turbine.lin_damping_x/y`, `drag_scale`, `added_mass_scale` | Platform hydrodynamics. These replace MATLAB's −1e6·v damping. |
| `turbine.thrust_direction_factor` | The net rotor force points between the rotor axis (1) and the relative wind (0). Fitted at 0.92: FAST.Farm's sideways force under yaw is a few % smaller than thrust·sin(yaw). |
| `turbine.rated_power` | Axial-induction model only: region-3 cap. Above rated, $a$ is lowered until the power equals rated, so thrust and wake drop too (D.6). The three-input model gets region 3 from the baseline controller. |
| `turbine.side_force_coeff`, `side_force_wake_coeff` | One-sided in-plane rotor force to the left of the rotor axis (+y for wind along +x), as a fraction of thrust that grows with the wake deficit at the rotor. FAST.Farm pushes every rotor, waked ones most, towards +y, the side set by the rotor's rotation sense. |
| `environment.lateral_advection` | Share of the free-stream crosswind that moves the wake centreline, so wakes follow wind-direction changes |
| `environment.init_wake_factor` | Scales the deficit right behind the rotor |
| `environment.wake_superposition: local` | Each wake's deficit is taken relative to its own turbine's inflow, so upstream deficits are not double-counted |
| `environment.wake_exp_const`, `gauss_std_slope`, `gauss_std_inter` | Wake expansion and Gaussian width (refitted) |
| `quirks.*` | The MATLAB bugs (quirks 1–6) are switched off |

There is also a new measure, `hub_wind_speed`: the Gaussian wake profile evaluated at the hub point.

`sim.set_platform_yaw(rad)` (or `sync` with `platform_yaw` in `fields` and a `platform_rdz` measurement) rotates the fairleads in the mooring model. It is off by default. Feeding FAST.Farm's measured platform yaw this way did not change the sway match.

### D. Model equations

This section writes FOWFSim-Dyn as a nonlinear state-space model

```math
\dot x = f(x, u, d), \qquad y = g(x, u, d),
```

with state $x$, control input $u$, wind disturbance $d$ and measurements $y$. Everything below is implemented in `_evaluate` in `fowfsim_dyn/model.py`; the code references are given per block.

The equations are the general model: every FAST.Farm-tuning term appears as a parameter (symbols in D.8). With the `original` profile values they reduce to the paper / MATLAB model. The MATLAB quirks are written **off** (the `tuned_ti` / `tuned_ai` setting); D.8 says what each one changes. The main mode is `three_input`; `axial_induction` is in D.6.

#### D.1 Setting and notation

- Horizontal plane only: each platform moves in surge and sway ($x$, $y$). Heave, roll, yaw and pitch are not states; platform pitch enters only quasi-statically (D.4).
- $N$ turbines, indexed **upstream-first** ($i = 1$ most upstream, sorted by neutral $x$ position; `mesh.upstream_order`). The user-facing API reorders everything back to the YAML / `.fstf` order.
- Free stream $V_\infty = U\,n_\infty$, $n_\infty = [\cos\theta_\infty,\ \sin\theta_\infty]^\top$, with $\theta_\infty = 270^\circ - \text{dir}_\text{FLORIS}$.
- Rotor diameter $D_r$, radius $R = D_r/2$, area $A = \pi D_r^2/4$, rotor-side inertia $J$, gearbox ratio $G$, air density $\rho$.
- $e(\alpha) = [\cos\alpha,\ \sin\alpha]^\top$ and $e^\perp(\alpha) = [-\sin\alpha,\ \cos\alpha]^\top$.

#### D.2 States, inputs, disturbances, outputs

**State.** For each turbine $i$:

| Symbol | Size | Meaning |
|---|---|---|
| $r_i$ | 2 | platform position, global frame, m |
| $\dot r_i$ | 2 | platform velocity, m/s |
| $\hat y_{ij}$ | 1 per wake point | lateral offset of the wake centreline from $r_{i,y}$, m |
| $\hat V_{ij}$ | 2 per wake point | wake velocity relative to platform $i$, m/s |
| $D_{ij}$ | 1 per wake point | wake diameter, m |
| $\omega_i$ | 1 | rotor speed (low-speed shaft), rad/s |

Wake point $j = 1,\dots,P_i$ sits at a fixed downstream distance $\hat x_{ij}$ behind the **current** position of platform $i$, so the wake mesh moves with the platform. The mesh (`mesh.wake_point_positions`) covers $2(x_{\max}-x_{\min}) + 7D_r - (x_i - x_1)$ with elements of about $1D_r$, followed by 4 elements that halve in length.

```math
x = \big(r_1..r_N,\ \dot r_1..\dot r_N,\ \{\hat y_{ij}, \hat V_{ij}, D_{ij}\}_{i,j},\ \omega_1..\omega_N\big) \in \mathbb{R}^{n_x},\qquad n_x = 5N + 4P,\quad P = \textstyle\sum_i P_i .
```

For `configs/1x3.yaml`: $P_i = (32, 27, 22)$, $P = 81$, $n_x = 339$.

**Input.** For each turbine $i$:

| Symbol | Meaning | API |
|---|---|---|
| $\psi_i$ | nacelle yaw, rad, counter-clockwise from $+x$ | `set_command(yaw=deg)` |
| $\beta_i$ | collective blade pitch, deg | `set_command(pitch=deg)`, else baseline controller |
| $T_{g,i}$ | generator torque, high-speed shaft, N m | `set_command(torque=)`, else baseline controller |
| $\psi_{p,i}$ | platform yaw, rad (optional, default 0) | `set_platform_yaw` |

```math
u = \big(\psi_1..\psi_N,\ \beta_1..\beta_N,\ T_{g,1}..T_{g,N},\ \psi_{p,1}..\psi_{p,N}\big) \in \mathbb{R}^{n_u},\qquad n_u = 4N .
```

$\psi_{p,i}$ is optional and 0 by default; without it, $n_u = 3N$.

$u$ is held constant (zero-order hold) over each integration substep $\Delta$ (`solver.dt`, adjusted so that a whole number of substeps fits in `dt_ctrl`).

**Disturbance.** $d = (V_\infty, \dot V_\infty)$: the free-stream wind vector from `set_wind` or the InflowWind profile, and its rate of change (finite difference over the substep).

**Output.** The ffconnect measures, listed in D.5.

#### D.3 State equation f

**Platform translation** (`model.py:478-492`), for each $i$:

```math
\frac{d}{dt} r_i = \dot r_i, \qquad
M\,\ddot r_i = \mu \left( F^{T}_i + F^{S}_i + F^{M}_i + F^{D}_i + F^{L}_i \right),
```

with $M = m + s_a m_a$ (structural plus added mass) and $\mu \in \{0, 1\}$ (`solver.turb_motion`; 0 locks the platforms). The forces are thrust, rotor side force, mooring, quadratic drag and linear damping (D.4).

**Rotor speed** (`model.py:400-423`):

```math
J\,\dot\omega_i = \frac{\tfrac12 \rho A\, V_{n,i}^3\, C_{P,i}}{\omega_i} - G\,T_{g,i} .
```

The first term is the aerodynamic torque; $V_{n,i}$ and $C_{P,i}$ are given in D.4.

**Wake** (`model.py:521-557`). Each wake is a 1-D advection PDE in the downstream coordinate $\hat x$:

```math
\begin{aligned}
\partial_t \hat y &= V_\text{lat} - U_{p,i}\,\partial_{\hat x} \hat y, \\
\partial_t \hat V &= \dot V_\infty - \ddot r_i - U_{p,i}\,\partial_{\hat x} \hat V + \frac{2 k_t}{D}\big(V_\infty - \dot r_i - \hat V\big), \\
\partial_t D &= k_t - U_{p,i}\,\partial_{\hat x} D,
\end{aligned}
```

with

```math
U_{p,i} = V_{\infty,x} - \dot r_{i,x}, \qquad
V_\text{lat} = (1 - a_\ell)\,\hat V_y + a_\ell\,(V_{\infty,y} - \dot r_{i,y}), \qquad
k_t = k_x\,U_\text{ref}.
```

- $U_{p,i}$ is the advection speed relative to the moving platform.
- The recovery term $\frac{2k_t}{D}(\cdot)$ relaxes the wake towards the free stream.
- $k_t$ is the diameter growth rate. $U_\text{ref}$ is `environment.ref_wind_speed`, or the wind speed at `init()` when that is unset.

The boundary condition at the rotor ($\hat x = 0$) is $(\hat y, \hat V, D) = (0,\ V_{0,i},\ D_r)$, where $V_{0,i}$ is the initial wake velocity (D.4). The equations are discretised by the method of lines on the mesh $\hat x_{i1} < \dots < \hat x_{iP_i}$, with $\hat x_{i0} = 0$ taking the boundary values:

```math
\partial_{\hat x} q \big|_j \approx \frac{q_{j+c} - q_{j-1}}{\hat x_{j+c} - \hat x_{j-1}}, \quad j < P_i, \qquad
\partial_{\hat x} q \big|_{P_i} \approx \frac{q_{P_i} - q_{P_i-1}}{\hat x_{P_i} - \hat x_{P_i-1}},
```

where $c = 1$ gives central differences and $c = 0$ gives upwind differences (`solver.central_diff`). The $\ddot r_i$ in the wake equation is the platform acceleration from the first block, so the state equation is explicit.

#### D.4 Algebraic maps inside f

These are evaluated turbine by turbine, upstream first. Turbine $k$ only uses quantities of turbines $i < k$, so the coupling is lower-triangular and there is no algebraic loop.

**Incident wind** (`model.py:329-388`). Turbine 1 sees $V_{\text{inc},1} = V_\infty$. For $k > 1$, each upstream turbine $i < k$ with $\Delta x_{ki} = r_{k,x} - r_{i,x} \ge 0$ contributes as follows.

1. Sample wake $i$ at $\Delta x_{ki}$ with a not-a-knot cubic spline through the boundary point and the wake points. This gives the absolute centreline position, velocity and diameter:

```math
y_w = r_{i,y} + \hat y(\Delta x_{ki}), \qquad V_w = \dot r_i + \hat V(\Delta x_{ki}), \qquad D_w = D(\Delta x_{ki}).
```

2. Compute the lateral offset $\delta_{ki} = |y_w - r_{k,y}|$, the Gaussian width $b_{ki} = k_s\,\Delta x_{ki} + \varepsilon\,D_r$, and the deficit amplitude

```math
a_{ki} = \tfrac12 \Big(\frac{D_w}{2 b_{ki}}\Big)^2 \big(V_\text{ref} - V_w\big),\qquad
V_\text{ref} = \begin{cases} V_\infty & \text{freestream superposition} \\ \lVert V_{\text{inc},i} \rVert\, n_\infty & \text{local superposition } (a_{ki} := 0 \text{ if } a_{ki}\cdot n_\infty < 0) \end{cases}
```

3. Average over the rotor disc. If $\delta_{ki} \ge R + D_w/2$, the wake misses the rotor and $\bar V_{ki} = V_\infty$. Otherwise

```math
\bar V_{ki} = \frac{1}{A} \int_{\max(\delta_{ki} - R,\,0)}^{\delta_{ki} + R} r\,\Theta(r;\delta_{ki}, R)\,\Big(V_\infty - a_{ki}\, e^{-r^2/(2 b_{ki}^2)}\Big)\,dr ,
```

where $\Theta$ is the arc angle of the circle of radius $r$ around the wake centre that lies inside the rotor (`angle_overlap`). The integral uses a 10-point trapezoid rule.

4. Combine the deficits by root sum of squares along the wind:

```math
V_{\text{inc},k} = \Big(U - \sqrt{\textstyle\sum_{i<k} \big(U - \bar V_{ki}\cdot n_\infty\big)^2}\Big)\, n_\infty .
```

**Rotor aerodynamics** (`model.py:390-456`). The relative wind, its angle and the relative yaw are

```math
V_{\text{rel},i} = V_{\text{inc},i} - \dot r_i, \qquad
\phi_i = \arctan\frac{V_{\text{rel},i,y}}{V_{\text{rel},i,x}}, \qquad
\gamma_i = \psi_i - \phi_i .
```

The rotor-normal wind combines a yaw loss with exponent $p_P$ and a tilt loss with $\tau_i = \tau_0 + \vartheta_i$:

```math
V_{n,i} = \lVert V_{\text{rel},i} \rVert\ \text{sgn}(\cos\gamma_i)\,|\cos\gamma_i|^{p_P/3}\,\cos\tau_i ,
\qquad
\lambda_i = \frac{\omega_i R}{V_{n,i}},
\qquad
C_{P,i} = s_P\,\text{Cp}(\lambda_i, \beta_i), \quad C_{T,i} = s_T\,\text{Ct}(\lambda_i, \beta_i).
```

Here Cp and Ct are the NREL 5MW $\lambda$–$\beta$ tables, interpolated bilinearly. The quasi-static platform pitch is

```math
\vartheta_i = \frac{h\,T_{0,i}}{K_\vartheta}, \qquad T_{0,i} = \tfrac12 \rho A\, s_T\,\text{Ct}(\lambda_{0,i}, \beta_i)\,\lVert V_{\text{rel},i}\rVert^2 |\cos\gamma_i|^{p_T},
```

where $\lambda_{0,i}$ is the tip-speed ratio computed with $\tau = \tau_0$. With no $K_\vartheta$ set, $\vartheta_i = 0$.

**Forces on the platform** (`model.py:457-492`). Thrust:

```math
F^{T}_i = T_i\ e\big(\phi_i + f_d(\psi_i - \phi_i)\big), \qquad
T_i = \tfrac12 \rho A\, C_{T,i}\,\lVert V_{\text{rel},i}\rVert^2\,|\cos\gamma_i|^{p_T} \cos^2\tau_i .
```

$f_d = 1$ puts the force on the rotor axis; $f_d < 1$ turns it towards the relative wind. The side force, the mooring force and the hydrodynamic forces are

```math
\begin{aligned}
F^{S}_i &= \big(c_0 + c_1 \max(0,\ 1 - \lVert V_{\text{inc},i}\rVert / U)\big)\, T_i\ e^\perp(\psi_i), \\
F^{M}_i &= -\sum_{l=1}^{3} H\big(\lVert d_{il}\rVert\big)\,\frac{d_{il}}{\lVert d_{il}\rVert},
\qquad d_{il} = r_i + \mathcal R(\psi_{p,i})\, f_l - a_{il}, \\
F^{D}_i &= -s_d\,c_d\,\lVert \dot r_i\rVert\,\dot r_i ,
\qquad c_d = \tfrac12 \rho_w \textstyle\sum_\text{cyl} C_d\,D_\text{cyl}\,L_\text{cyl}, \\
F^{L}_i &= -\text{diag}(b_x, b_y)\,\dot r_i .
\end{aligned}
```

In the mooring force:
- $f_l = R_f\,e(\alpha_l)$ are the fairleads relative to the centre of gravity, at $\alpha_l = 60^\circ, 180^\circ, 300^\circ$;
- $a_{il} = r_{0,i} + R_a\,e(\alpha_l)$ are the anchors around the neutral position $r_{0,i}$;
- $\mathcal R$ is a rotation matrix;
- $H(\cdot)$ is the horizontal fairlead tension of a quasi-static elastic catenary with seabed friction. It is solved once in `mooring.py`, tabulated against the fairlead–anchor distance and interpolated with a cubic spline.

In the drag term, $c_d$ sums the 1 middle and 3+3 top/bottom cylinders of the OC4 semi-submersible. The added mass is $m_a = \frac{\pi}{4} C_a \rho_w \sum L_\text{cyl} D_\text{cyl}^2$.

**Initial wake velocity** (`model.py:506-519`, Jiménez model). With the wake-strength factor $f_w$:

```math
V_{0,i} = \lVert V_{\text{rel},i}\rVert \Big(1 - f_w\big(1 - \sqrt{|1 - C_{T,i}|}\big)\Big)\ e(\phi_i + \xi_i),
\qquad \xi_i = -\tfrac12\,C_{T,i}\,\cos^2\gamma_i\,\sin\gamma_i .
```

With `rotor_mom_model: Bastankhah`, the magnitude uses $\sqrt{1 - C_T}$ and the deflection is $\xi = -0.3\,\frac{\gamma}{\cos\gamma}\big(1 - \sqrt{1 - C_T\cos\gamma}\big)$.

#### D.5 Output map g

`get_measure` (`simulator.py:372`) evaluates $g$ at the current state, after the substeps of a step. For turbine $i$:

| Measure | $g$ |
|---|---|
| `power` | $P_i = \eta\,\omega_i\,G\,T_{g,i}\,(1 - s_i)(1 - s_i^-)$ |
| `platform_tdx`, `platform_tdy` | $r_i - r_{0,i}$ |
| `platform_tvx`, `platform_tvy` | $\dot r_i$ |
| `rotor_speed`, `generator_speed` | $\omega_i$, $G\omega_i$ |
| `wind_speed`, `wind_direction` | $\lVert V_{\text{inc},i}\rVert$, $270^\circ + \text{atan2}(V_{\text{inc},i,y}, V_{\text{inc},i,x})$ |
| `hub_wind_speed` | $U - \sqrt{\sum_{k<i} \big(a_{ik}\cdot n_\infty\, e^{-\delta_{ik}^2/(2 b_{ik}^2)}\big)^2}$ (Gaussian profile at the hub point) |
| `thrust`, `ct`, `cp`, `tsr` | $\lVert F^T_i\rVert$, $C_{T,i}$, $C_{P,i}$, $\lambda_i$ |
| `platform_rdy` | $\vartheta_i$ |
| `mooring_force_x/y` | $F^M_i$ |
| `yaw`, `pitch`, `torque` | the applied inputs $\psi_i$, $\beta_i$, $T_{g,i}$ (direct feedthrough) |

The power output uses two shutdown flags:
- $s_i = \mathbb 1[V_{\text{inc},i,x} < 3\ \text{m/s}]$ is the shutdown flag;
- $s_i^-$ is its value one substep earlier (the Simulink `Delay1`).

These flags are the only discrete memory outside $x$; they only switch the power output.

#### D.6 Axial-induction mode

With `solver.model: axial_induction` the input is $u_i = (\psi_i, a_i)$, where $a_i$ is the axial induction factor (`set_command(axial_induction=...)`, `rollout(axial_induction_schedule=...)`; $a_i := 0$ when $V_{\text{inc},i,x} \le 3$ m/s). The other differences from `three_input`:
- $\dot\omega_i = 0$: rotor speed is not a dynamic state (it stays at its initial value, `tsr` is 0, and the baseline controller has no effect on the plant).
- $C_P$ and $C_T$ come from a yawed actuator disc (`act_disc_model`, `model.py:581`), scaled by $s_P$ and $s_T$:

```math
C_{P,i} = s_P\,\hat C_P(a_i, \gamma_i), \qquad C_{T,i} = s_T\,\hat C_T(a_i, \gamma_i).
```

  For example, the Momentum model gives $\hat C_T = 4a(\cos\gamma - a)$ and $\hat C_P = 4a(\cos\gamma - a)^2$; Glauert and Vortex corrections are also available. The disc carries the yaw dependence, so $p_P$ and $p_T$ are **not** used. With Glauert, $\hat C_T$ grows with $|\gamma|$ at fixed $a$.
- Tilt and quasi-static platform pitch work as in D.4, with $T_{0,i} = \tfrac12 \rho A\, C_{T,i}\,\lVert V_{\text{rel},i}\rVert^2$:

```math
P_i = \tfrac12 \rho A\, C_{P,i}\,\lVert V_{\text{rel},i}\rVert^3 \cos^3\tau_i, \qquad
T_i = \tfrac12 \rho A\, C_{T,i}\,\lVert V_{\text{rel},i}\rVert^2 \cos^2\tau_i .
```

- The `power` measure is $\eta P_i$.
- **Induction-factor limit** (`turbine.max_axial_induction` $= a_{\max}$): commands are clipped to $[0, a_{\max}]$. `tuned_ai` sets $a_{\max}$ to its fitted greedy $a$ (0.246), so greedy is the maximum power and a larger command cannot give power the NREL 5MW does not have. Below $a_{\max}$ the power rises monotonically with $a$, so each turbine's power is controlled with `set_command(axial_induction=a, turb_idx=i)` and read back with `get_measure("power")`. With `null` (the `original` default) there is no clip.
- **Rated-power cap** (region 3, `turbine.rated_power` $= P_r$). With a fixed $a$, the actuator-disc power grows as $V^3$, so above rated the disc runs at a lower, effective induction factor ("pitch to feather"):

```math
a_{\text{eff},i} = \min\big(a_i,\ a_{r,i}\big), \qquad
\tfrac12 \rho A\, s_P\,\hat C_P(a_{r,i}, \gamma_i)\,\lVert V_{\text{rel},i}\rVert^3 \cos^3\tau_i = P_r ,
```

  where $a_{r,i}$ is the smallest root (`_rated_induction`: a grid search for the first crossing, then bisection). $C_P$, $C_T$, the thrust, the platform pitch (one fixed-point pass) and the initial wake velocity all use $a_{\text{eff}}$, and the power is clipped at $P_r$. `tuned_ai` uses $P_r = 5.297$ MW mechanical, i.e. 5.0 MW electrical, as the three-input model reaches in region 3 (`controller.vs_rt_pwr`). The `axial_induction` measure reports $a_{\text{eff}}$. With `rated_power: null` (the `original` default) there is no cap. Steady single-turbine curves at 4–24 m/s: power 5.00 MW above rated, and thrust within 6–12 % of `tuned_ti` (for example 503 vs 451 kN at 15 m/s, 372 vs 338 kN at 20 m/s). There is no cut-out wind speed in either model.

With the `original` profile ($s_P = s_T = 1$, $\tau = 0$) this is the paper / MATLAB model. The platform and wake equations are unchanged.

#### D.7 Baseline controller (closed loop)

When pitch or torque is not commanded, it comes from the NREL 5MW baseline controller with the OC3-Hywind modifications (`controller.py`). This is a discrete-time system at the substep $\Delta$, run before each substep with the current rotor speed. Its state per turbine is $x_c = (\tilde\omega_g, \beta, T_g, I)$: filtered generator speed, pitch, torque and pitch integrator.

```math
\begin{aligned}
\tilde\omega_g^+ &= (1-\alpha)\,G\omega + \alpha\,\tilde\omega_g, \qquad \alpha = e^{-\Delta\,\omega_c}, \\
T_g^+ &= T_g + \text{sat}_{\pm \dot T_{\max}\Delta}\big(T^\ast(\tilde\omega_g^+, \beta) - T_g\big), \\
e &= \tilde\omega_g^+ - \omega_\text{ref}, \qquad \kappa(\beta) = \frac{1}{1 + \beta/\beta_K}, \\
I^+ &= \text{clip}\Big(I + e\,\Delta,\ \tfrac{\beta_{\min}}{\kappa K_i},\ \tfrac{\beta_{\max}}{\kappa K_i}\Big), \\
\beta^+ &= \beta + \text{sat}_{\pm \dot\beta_{\max}\Delta}\Big(\text{clip}\big(\kappa\,(K_p e + K_i I^+),\ \beta_{\min}, \beta_{\max}\big) - \beta\Big).
\end{aligned}
```

$T^\ast$ is the variable-speed torque schedule:
- region 1: zero torque;
- region 1½: linear;
- region 2: $k\,\tilde\omega_g^2$;
- region 2½: linear;
- region 3: constant rated torque (OC3 variant), entered when $\tilde\omega_g \ge$ rated or $\beta \ge 1^\circ$.

The result is capped at the maximum torque. Here $\beta$ is the pitch actually applied, so a user pitch override is fed back to the controller.

The closed loop is a sampled-data system: the continuous plant $f$ is integrated over $\Delta$ with $u = (\psi, \beta^+, T_g^+)$ held, where any commanded channel replaces the controller's value. Yaw is always an external input.

#### D.8 Parameters and quirks

The FAST.Farm-tuning parameters and their values in the two profiles:

| Symbol | Config key | `original` | `tuned_ti` | `tuned_ai` |
|---|---|---|---|---|
| $s_P$, $s_T$ | `turbine.cp_scale`, `ct_scale` | 1, 1 | 0.907, 0.967 | 0.802, 1 |
| $p_P$ | `turbine.yaw_power_exp` | 3 | 2.38 | not used |
| $p_T$ | `turbine.yaw_thrust_exp` | 0 | 3.20 | not used |
| $\tau_0$ | `turbine.shaft_tilt_deg` | 0° | 5° | 5° |
| $K_\vartheta$, $h$ | `turbine.pitch_stiffness`, `hub_height` | none (no pitch), 90 m | 1.16e9 N m/rad, 90 m | 1.15e9 N m/rad, 90 m |
| $b_x$, $b_y$ | `turbine.lin_damping_x`, `lin_damping_y` | 0, 0 | 35.2, 1.55e4 N s/m | 0, 1.66e4 N s/m |
| $s_d$, $s_a$ | `turbine.drag_scale`, `added_mass_scale` | 1, 1 | 1.12, 1 | 1.10, 1 |
| $f_d$ | `turbine.thrust_direction_factor` | 1 | 0.918 | 0.914 |
| $c_0$, $c_1$ | `turbine.side_force_coeff`, `side_force_wake_coeff` | 0, 0 | 4.7e-4, 0.073 | 1.2e-4, 0.080 |
| $\eta$ | `turbine.generator_efficiency` | 1 | 0.944 | 0.944 |
| $P_r$ | `turbine.rated_power` (axial-induction model) | none (no cap) | – (baseline controller) | 5.297e6 W |
| $a_{\max}$ | `turbine.max_axial_induction` (axial-induction model; commands clipped to $[0, a_{\max}]$) | none (no clip) | – | 0.246 (= greedy $a$) |
| $a_\ell$ | `environment.lateral_advection` | 0 | 1.0 | 0.98 |
| $f_w$ | `environment.init_wake_factor` | 1 | 0.764 | 0.817 |
| $k_x$ | `environment.wake_exp_const` | 0.08 | 0.0134 | 0.0156 |
| $k_s$, $\varepsilon$ | `environment.gauss_std_slope`, `gauss_std_inter` | 0.0250, 0.396 | 0.0191, 0.251 | 0.0188, 0.284 |
| superposition | `environment.wake_superposition` | freestream | local | local |
| $a$ | `initial.axial_induction` (axial-induction model) | 1/3 | – | 0.246 |
| disc | `solver.act_disc_model` (axial-induction model) | Vortex | – | Momentum |

The MATLAB quirks (`quirks:`; all on in `original`, only `nan_to_zero` on in `tuned_ti` and `tuned_ai`) change the equations above as follows:
1. Upstream wake $i$ is sampled with $P_k$ points instead of $P_i$.
2. The upstream index shifts by one when the turbine in front shut down at the previous sample.
3. $V_{\text{inc},k}$ is clipped componentwise to $\ge 0$.
4. $\dot V_\infty := 0$ in the wake equation.
5. An extra damping $-c_\ell\,\dot r_i$ is added, with $c_\ell = 10^6$ N s/m.
6. The lower limit of the overlap integral uses the upstream radius.
7. NaN/Inf in wake samples, $\dot\omega$ and $\dot x$ are set to 0.

#### D.9 Remarks for control and optimisation

- **Size and structure.** $n_x = 5N + 4P$, and the wake dominates (339 states for 1x3). The wake of turbine $i$ depends only on turbine $i$ and on the free stream. Turbine $k$ depends on upstream wakes through $V_{\text{inc},k}$, so the Jacobian $\partial f/\partial x$ is block lower-triangular in the upstream order, plus the local platform–rotor–wake blocks.
- **Inputs.**
  - Yaw acts through $\gamma_i$ on $C_P$, $C_T$, the thrust direction and the wake deflection $\xi_i$.
  - Pitch and torque act through $\lambda_i$ and $\dot\omega_i$.
  - The wake reaches downstream turbines with an advection delay of about $\Delta x / U_p$.
- **Non-smooth elements.** These matter for gradient-based methods:
  - bilinear Cp/Ct tables;
  - $|\cdot|$, $\max$ and $\text{sgn}$ in the rotor and wake terms;
  - the wake-overlap switch $\delta \ge R + D_w/2$;
  - the shutdown flags;
  - the controller saturations and rate limits;
  - the rated-power cap $\min(a_i, a_{r,i})$ in the axial-induction model;
  - `nan_to_zero`.
- **Discretisation.** Inputs are held over each substep (ZOH) and the plant is integrated with RK4 (or `ode3` / Euler). One `step()` applies `dt_ctrl / dt` substeps.

### E. Comparison with FAST.Farm and FOWFSim

The three models side by side. Each column describes:
- **FAST.Farm**: what the tool can do (OpenFAST ≥ 3.5). The settings of the FAST.Farm cases used for validation (`DOFO-FOWF/dynamic_CaseCtrl`) are in [E.7](#e7-fastfarm-settings-in-the-validation-cases).
- **FOWFSim-Dyn**: this repository, `tuned_ti` profile unless noted.
- **FOWFSim**: the steady model in `DOFO-FOWF/static_simulation_interface.py`, i.e. FLORIS 4.6 (`gch_floating.yaml`) iterated with MoorPy 1.3. Where FLORIS or MoorPy offer more than this setup uses, the cell says so.

All three use the NREL 5MW turbine on the OC4-DeepCwind semi-submersible.

#### E.1 Simulation approach and wake dynamics

| Aspect | FAST.Farm | FOWFSim-Dyn | FOWFSim (FLORIS + MoorPy) |
|---|---|---|---|
| Type of model | Mid-fidelity, time domain. One full OpenFAST (aero-hydro-servo-elastic) instance per turbine, coupled to a farm-level wake and ambient-wind solver (AWAE). | Low-order, time domain. One explicit state-space model $\dot x = f(x,u,d)$ for the whole farm; the wakes are PDEs discretised by the method of lines. | Steady state. No time, inertia or damping: one equilibrium per wind condition. |
| Solution procedure | Farm step `DT_Low`; turbine inflow updated at `DT_High`; each OpenFAST instance sub-cycles at its own `DT` (about 0.01 s). Turbines run in parallel (OpenMP). | Fixed-step RK4 (or `ode3` / Euler), `dt` = 1 s, inside a control step `dt_ctrl` = `DT_Low`. Turbines handled upstream-first, so there is no algebraic loop. | Fixed-point loop: FLORIS → thrust → MoorPy equilibrium per turbine → new positions with 0.5 under-relaxation → FLORIS. Stops at 0.1 m position change or 20 iterations. |
| Wake representation | Wake planes released from each rotor every `DT_Low` and carried downstream as passive tracers. Each plane holds the deficit on a 2-D grid (radial for `Mod_Wake=1` polar; Cartesian for 2 curl / 3 Cartesian). | One 1-D wake per turbine on a mesh of wake points at fixed distances behind the **current** platform position. States per point: centreline lateral offset, 2-D wake velocity, wake diameter. | Analytic wake evaluated where needed. No wake state. |
| Wake transport delay | Yes. Planes move with the time- and space-filtered local wind (ambient + wake). | Yes. Advection at the free-stream speed relative to the platform, $U_p = V_{\infty,x} - \dot r_x$ (not the local wake speed). | No. A change upstream is felt everywhere downstream at once. |
| Ambient wind | 3-D and time varying: LES precursor (`Mod_AmbWind=1`) or InflowWind (uniform, TurbSim / Mann / Bladed turbulence boxes, shear, veer). Low- and high-resolution grids. | One spatially uniform 2-D vector $V_\infty(t)$ (speed and direction may change in time). No shear, veer or turbulence. InflowWind `WindType` 1 and 2 only. | Steady, uniform in the horizontal. Power-law shear (0.12), TI 6 %, no veer. FLORIS also supports heterogeneous inflow (unused). |
| Wake–rotor coupling | Wakes superposed onto the ambient field on the low/high-resolution grids; each turbine's AeroDyn sees the disturbed wind at blade nodes. | Rotor-disc average of each upstream Gaussian wake (overlap integral), combined over upstream turbines. | FLORIS sweep in upstream order on a 3×3 grid of rotor points; cubic-mean rotor-average velocity. |
| Wind-direction change | Wake planes follow the filtered wind; turbines may become waked or unwaked in any order. | Wake centrelines are moved by the crosswind (`lateral_advection`). Wake axis and upstream order stay tied to the global $x$ axis. | FLORIS rotates the frame for each direction; any direction works. |

#### E.2 Wake phenomena

| Phenomenon | FAST.Farm | FOWFSim-Dyn | FOWFSim (FLORIS + MoorPy) |
|---|---|---|---|
| Velocity deficit | Thin-shear-layer approximation of the RANS equations with an eddy-viscosity closure, solved on each plane (axisymmetric in polar mode). The initial deficit comes from AeroDyn's radial induction distribution. | Momentum-based centreline wake velocity that relaxes towards the free stream; Gaussian radial profile used for rotor overlap. Initial deficit from momentum theory (Jiménez or Bastankhah), scaled by `init_wake_factor`. | Gaussian deficit (Bastankhah & Porté-Agel) with near-wake length from $\alpha$, $\beta$ (`gauss` model). |
| Near wake | Near-wake correction (`C_NearWake`) for the pressure-driven expansion behind the rotor. | Not modelled explicitly; the fully expanded deficit is applied at the rotor and scaled by `init_wake_factor`. | Potential-core length from $\alpha$, $\beta$ and ambient TI. |
| Wake expansion | Result of the eddy viscosity: ambient-turbulence term (`k_vAmb`) plus shear-layer term (`k_vShr`). Depends on the local turbulence. | Linear diameter growth at a constant rate $k_t = k_x U_\text{ref}$, and Gaussian width $b = k_s\,\Delta x + \varepsilon D_r$. Independent of TI. | Linear Gaussian-width growth $k^\ast = k_a\,\text{TI} + k_b$, with the local (ambient + added) TI. |
| Wake recovery / mixing | Eddy-viscosity diffusion of the deficit. | Relaxation term $\tfrac{2k_t}{D}(V_\infty - \dot r - \hat V)$ in the wake equation. | Follows from the expansion law (momentum-conserving Gaussian). |
| Wake-added turbulence | Recent OpenFAST releases add small-scale turbulence to the wake (`Mod_WAT`). Turbulence in the ambient field drives the eddy viscosity. | No. | Crespo–Hernández added TI, which speeds up downstream wake expansion. |
| Yaw deflection | Polar: empirical horizontal offset correction (`C_HWkDfl_O/OY/x/xY`). Curl: counter-rotating vortex pair deforms and deflects the wake. | Initial skew angle of the wake velocity (Jiménez $\xi = -\tfrac12 C_T \cos^2\gamma \sin\gamma$ or Bastankhah), carried downstream by the lateral velocity state. | Gaussian deflection (Bastankhah & Porté-Agel) with GCH: secondary steering, yaw-added recovery and transverse velocities all on. |
| Curled wake / secondary steering | Yes with `Mod_Wake=2` (curl, optional swirl). | No. | Approximated by GCH (secondary steering on). |
| Deflection by platform motion | Planes are released at the instantaneous rotor position and orientation (all 6 platform DOFs, tower and blade motion). | The wake origin moves with the platform in surge and sway; the platform velocity enters the relative wind, $C_T$ and the wake velocity ($-\ddot r$ term). | Only through the steady offset positions. No motion. |
| Vertical effects (tilt, shear) | 3-D: shear, ground and tilted rotors are represented on the grid. | None: horizontal hub-height plane. Tilt (5° shaft + quasi-static platform pitch) only reduces rotor-normal wind and thrust. | 3-D velocity on the rotor grid with shear. Tilt from `floating_tilt_table` (a function of wind speed) corrects $C_T$/$C_P$; no vertical deflection with `gauss`. |
| Wake meandering | Yes. Plane centres move with the ambient wind, spatially filtered over the wake (`Mod_Meander`, `C_Meander`) and low-pass filtered in time (`f_c`). | No. | No (steady). |
| Superposition | Root sum of squares of the axial deficits of overlapping wakes. | Root sum of squares of rotor-averaged deficits; each deficit taken relative to its own turbine's inflow (`wake_superposition: local`; `original` uses free stream). | Sum of squares, free-stream (`sosfs`). |
| Partial waking | Resolved at blade nodes. | 10-point overlap integral of the Gaussian over the rotor disc. | 3×3 rotor grid points, cubic mean. |

#### E.3 Turbine system model and DOFs

| Aspect | FAST.Farm | FOWFSim-Dyn | FOWFSim (FLORIS + MoorPy) |
|---|---|---|---|
| Platform DOFs | 6 rigid-body DOFs: surge, sway, heave, roll, pitch, yaw. | Surge and sway (dynamic). Pitch quasi-static, $\vartheta = hT/K_\vartheta$. Platform yaw is an optional input that only rotates the fairleads. No heave or roll. | Static surge and sway offsets. MoorPy solves the 6-DOF body equilibrium, but only $x$, $y$ go back to FLORIS; pitch is discarded and heave/yaw are not used. |
| Structural flexibility | ElastoDyn: 2 fore-aft + 2 side-side tower modes, 2 flap + 1 edge mode per blade, drivetrain torsion (BeamDyn optional for blades). | Rigid. | Rigid. |
| Rotor speed / drivetrain | Generator DOF plus drivetrain torsion. | One rigid rotor-speed state, $J\dot\omega = Q_\text{aero} - G T_g$ (`three_input`). Frozen in `axial_induction`. | Not modelled; steady power curve. |
| Nacelle yaw | Yaw DOF with ServoDyn yaw actuator (spring-damper, rate). | Direct input, no actuator dynamics. | Static yaw angle. |
| Rotor aerodynamics | AeroDyn v15: BEM with tip/hub loss, skewed-wake correction, unsteady airfoil (Beddoes–Leishman); dynamic BEM and free-vortex wake (OLAF) optional; tower shadow and tower drag. | `three_input`: NREL 5MW $C_P(\lambda,\beta)$, $C_T(\lambda,\beta)$ tables with fitted yaw-loss exponents and tilt loss. `axial_induction`: yawed actuator disc $C_P(a,\gamma)$, $C_T(a,\gamma)$. | Power and $C_T$ tables against wind speed (`nrel_5MW_floating`); cosine-loss exponent 1.88 for yaw and tilt (`mixed` operation model). |
| Rotor loads on the platform | All 6 force and moment components from blades, tower and nacelle. | Horizontal thrust (direction between rotor axis and relative wind, `thrust_direction_factor`) plus an empirical side force. Pitch moment only via quasi-static $\vartheta$. | Horizontal thrust plus pitch moment $F_x \cdot 90$ m, applied to the MoorPy body. No roll moment or vertical force. |
| Control | ServoDyn with a Bladed-style DLL (e.g. DISCON, ROSCO) per turbine, plus an optional farm super controller. Yaw, pitch, torque. | Built-in NREL 5MW baseline controller (OC3-Hywind variant) for pitch and torque; yaw external. Inputs yaw / pitch / torque, or yaw / axial induction. | Yaw angle only. Power set points and derating exist in FLORIS but are not used. |

#### E.4 Mooring

| Aspect | FAST.Farm | FOWFSim-Dyn | FOWFSim (FLORIS + MoorPy) |
|---|---|---|---|
| Model | MoorDyn: dynamic lumped-mass lines with axial stiffness and damping, line inertia, added mass, drag and seabed contact. MAP++ (quasi-static) and FEAMooring (FE) as alternatives. | Quasi-static elastic catenary with seabed friction (own solver, `mooring.py`). Horizontal tension tabulated against fairlead–anchor distance and interpolated with a spline. Nonlinear, not linearised. | MoorPy quasi-static multi-segment catenary (20 segments per line), solved together with the body equilibrium. |
| Forces used | Full 3-D line tensions on the platform (forces and moments). | Horizontal force only; the vertical tension is not used. | 6-DOF line forces in the equilibrium; only the resulting surge/sway offset is used. |
| Lines | OC4 semi: 3 catenary chains. | 3 lines at 60°, 180°, 300°; fairleads rotate with platform yaw if set. | 3 chain lines (76.6 mm) at 60°, 180°, 300°, anchors fixed in the global frame. One body model reused for every turbine. |
| Line dynamics and drag | Yes (MoorDyn). | No. | No. |
| Shared moorings | Yes, farm-level MoorDyn (`Mod_SharedMooring`). | No. | No (MoorPy supports multi-body systems; unused). |

#### E.5 Hydrodynamics

| Aspect | FAST.Farm | FOWFSim-Dyn | FOWFSim (FLORIS + MoorPy) |
|---|---|---|---|
| Platform hydrodynamics | HydroDyn: linear potential flow from WAMIT (hydrostatics, infinite-frequency added mass, radiation memory by convolution or state space, wave excitation), plus Morison strip theory for viscous drag. | Constant added mass $m_a = \tfrac{\pi}{4} C_a \rho_w \sum L D^2$, quadratic drag from the OC4 cylinders, and fitted linear damping $b_x$, $b_y$. No radiation memory. | Hydrostatics only (MoorPy body: buoyancy at the metacentre, waterplane-area heave stiffness). No added mass or damping (not needed for a steady solve). |
| Hydrostatic restoring | 6-DOF hydrostatic stiffness. | None (no heave, roll or pitch states); a fitted lumped pitch stiffness $K_\vartheta$ for the quasi-static pitch. | Yes, in the MoorPy equilibrium. |
| Waves | Regular, JONSWAP / Pierson–Moskowitz, white noise, user-defined, external; wave stretching. Farm-consistent wave phases (`Mod_WaveField=2`). | None. | None. |
| Current | Sub-surface, near-surface and depth-independent profiles. | None (drag uses the absolute platform velocity). | None (MoorPy current not set). |
| Second-order wave loads | Mean drift, Newman slow drift, full difference- and sum-frequency QTFs. | None. | None. |

#### E.6 Other differences

| Aspect | FAST.Farm | FOWFSim-Dyn | FOWFSim (FLORIS + MoorPy) |
|---|---|---|---|
| Implementation | Fortran, compiled, OpenMP over turbines. | Python / NumPy. | Python on FLORIS and MoorPy. |
| Cost | Reference. | About 30–100× faster than FAST.Farm (live tests). | One fixed-point solve (up to about 20 FLORIS + MoorPy calls) per wind condition. |
| State size | Very large (structural DOFs, module states, wake planes on grids). | $n_x = 5N + 4P$ (339 for 1x3). | None. |
| Calibration | Physics-based, with default calibrated wake parameters. | Fitted to 12 FAST.Farm runs (`tuned_ti`, `tuned_ai`), validated on 20 held-out runs. | FLORIS GCH default parameters. |
| Typical use | Verification, loads, detailed farm studies. | Model-based control, state estimation, digital twin next to FAST.Farm. | Set-point optimisation; cost oracle in DOFO. |
| Main outputs | Loads and motions of every component, power, wake planes, disturbed wind field. | Power, platform position and velocity, rotor speed, thrust, $C_P$/$C_T$, mooring force, wake states. | Steady power, steady offsets, hub-height flow field. |

#### E.7 FAST.Farm settings in the validation cases

The FAST.Farm runs that FOWFSim-Dyn is tuned and validated against (`DOFO-FOWF/dynamic_CaseCtrl`, e.g. `1x3.fstf`) use only part of what FAST.Farm can do. In particular they have no ambient turbulence and still water, which is why a model without turbulence or waves can match them closely.

| Setting | Value |
|---|---|
| Wake model | `Mod_Wake=1` (polar), default calibration parameters, `f_c` = 0.17 Hz, 40 planes |
| Time steps | `DT_Low` = 5 s, `DT_High` = 0.5 s, OpenFAST `DT` = 0.0125 s |
| Ambient wind | `Mod_AmbWind=2`, one InflowWind, `WindType=2` (uniform, time-varying speed and direction, no turbulence) |
| Structure | ElastoDyn, all DOFs on (6 platform, tower, blades, drivetrain, generator, yaw) |
| Aerodynamics | AeroDyn v15, BEM with Pitt/Peters skew, Beddoes–Leishman unsteady airfoil, tower potential flow and drag |
| Control | ServoDyn pitch, torque and yaw from a Bladed-style DLL (`DISCON_OC3Hywind_...`), super controller on (`UseSC`) |
| Hydrodynamics | HydroDyn `PotMod=1` (WAMIT) with Morison members; 2nd-order QTFs enabled, but `WaveMod=0` (still water) and `CurrMod=0` (no current) |
| Mooring | MoorDyn, no shared mooring (`Mod_SharedMooring=0`) |
