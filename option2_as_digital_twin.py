"""FOWFSim-Dyn as a digital twin next to FAST.Farm (ffconnect).

Every control step FAST.Farm and two FOWFSim-Dyn twins advance with the same yaw:
  * ``twin_free`` runs open loop and is never corrected;
  * ``twin_sync`` makes a one-step-ahead prediction and is then synced to the
    FAST.Farm measurements; every ROLLOUT_EVERY steps it also predicts ROLLOUT_H
    steps ahead.
In ``twinctrl`` mode the synced twin's rollouts choose the yaw (TwinYawController);
in ``shadow`` mode the yaw follows a prescribed schedule.

This is the step-by-step version of ``fowfsim_dyn.live.run_live`` and writes the same
log files, so ``tools/analyze_live.py`` and ``fowfsim_dyn.validation`` can read them.

Run with FAST.Farm (spawned through MPI, activate the ffconnect env first so its
Library\\bin is on PATH):
    mpiexec -n 1 python option2_as_digital_twin.py --mode twinctrl
Run without FAST.Farm (FOWFSim-Dyn with the original profile plays the plant):
    python option2_as_digital_twin.py --fake
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fowfsim_dyn import FOWFSimDyn  # noqa: E402
from fowfsim_dyn.live import TwinYawController, prepare_case, shadow_schedule  # noqa: E402
from fowfsim_dyn.live.cases import LIVE_ROOT  # noqa: E402

# ================================= Configuration =================================
FF_EXE = r"D:\2_PhD_UBC\Code\FASTv355\FAST.Farm_x64_OMP_v355.exe"

FAKE    = False               # True -> FOWFSim-Dyn stands in for FAST.Farm (no MPI needed)
MODE    = "twinctrl"          # "shadow" (prescribed yaw) | "twinctrl" (twin-rollout yaw controller)
LAYOUT  = "1x3"               # DOFO case: <LAYOUT>.fstf in DOFO-FOWF/dynamic_CaseCtrl
WIND    = "timeVaryingWind"   # "steadyWind" | "timeVaryingWind"
TMAX    = 600.0               # simulated time [s] (written into the copied .fstf)
PROFILE = "tuned_ti"           # FOWFSim-Dyn parameter profile for the twins

ROLLOUT_EVERY = 12            # synced-twin rollout prediction every N control steps
ROLLOUT_H     = 24            # rollout horizon [control steps]
CONTROLLER_KW = {}            # TwinYawController overrides (every, horizon, bound, rate, ...)

SAVE_EVERY   = 50             # save the log and print a status line every N steps
SAVE_FIGURES = True
SHOW_FIGURES = False

# FAST.Farm measures that are logged (angles converted rad -> deg, blade pitches renamed)
FF_MEASURES = ("power", "yaw", "pitch", "pitch_blade2", "pitch_blade3", "torque", "rotor_speed",
               "generator_speed", "platform_tdx", "platform_tdy", "platform_tdz", "platform_rdx",
               "platform_rdy", "platform_rdz", "platform_tvx", "platform_tvy", "wind_speed",
               "wind_direction", "rotor_avg_wind_speed", "shaft_thrust")
ANGLES   = {"yaw", "pitch", "pitch_blade2", "pitch_blade3", "platform_rdx", "platform_rdy", "platform_rdz"}
LOG_NAME = {"pitch": "pitch_b1", "pitch_blade2": "pitch_b2", "pitch_blade3": "pitch_b3"}
# Twin predictions that are logged (pitch and platform_rdy in deg)
TWIN_SIGNALS = ("power", "platform_tdx", "platform_tdy", "rotor_speed", "torque", "pitch", "wind_speed",
                "hub_wind_speed", "platform_rdy")
# States of twin_sync that are overwritten with FAST.Farm measurements every step
SYNC_FIELDS = ("platform", "yaw", "rotor_speed", "pitch", "torque")

# --- Command-line overrides ---
ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true", default=FAKE, help="use FOWFSim-Dyn as a stand-in for FAST.Farm")
ap.add_argument("--mode", choices=["shadow", "twinctrl"], default=MODE)
ap.add_argument("--layout", default=LAYOUT)
ap.add_argument("--wind", choices=["steadyWind", "timeVaryingWind"], default=WIND)
ap.add_argument("--tmax", type=float, default=TMAX)
args = ap.parse_args()
FAKE, MODE, LAYOUT, WIND, TMAX = args.fake, args.mode, args.layout, args.wind, args.tmax

if not SHOW_FIGURES:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ================================= Output directory =================================
run_name = f"example-{MODE}-{LAYOUT}-{WIND}"
run_dir = LIVE_ROOT / "data" / run_name
run_dir.mkdir(parents=True, exist_ok=True)

# ================================= Case preparation =================================
# Private copy of the DOFO case (the source folder is never modified): TMax and the
# InflowWind settings are written into the copy, which both FAST.Farm and the twins read.
fstf = prepare_case(LAYOUT, WIND, TMAX, run_name)

# ================================= Initialize FAST.Farm =================================
if FAKE:
    from fowfsim_dyn.live.fake import FakeFastFarm
    interface = FakeFastFarm(fstf)
else:
    from ffconnect.interface import FastFarmInterface
    interface = FastFarmInterface.from_file(str(fstf), fast_farm_executable=FF_EXE,
                                            per_turbine_flags=True)   # dynamic FAST.Farm handle (MPI super-controller)

n_turbines = interface.num_turbines   # read from the .fstf
max_iter   = interface.max_iter       # TMax / DT_Low
dt         = interface.dt             # control interval = DT_Low [s]
print(f"[{run_name}] init FAST.Farm: {n_turbines} turbines, dt {dt} s, {max_iter} steps, mode {MODE}")
interface.init()
available = getattr(interface, "measure_map", None) or {}   # measures this interface provides

# ================================= Initialize FOWFSim-Dyn =================================
# Both twins are built from the same .fstf: layout, DT_Low, TMax, InflowWind file and the
# ElastoDyn initial conditions. Their control interval is set to FAST.Farm's dt.
twin_free = FOWFSimDyn.from_fstf(fstf, profile=PROFILE, logging=False)   # open loop, never corrected
twin_sync = FOWFSimDyn.from_fstf(fstf, profile=PROFILE, logging=False)   # synced to FAST.Farm every step
for twin in (twin_free, twin_sync):
    twin.cfg.solver.dt_ctrl = dt
    twin.init()

# Yaw controller (twinctrl only): every ctrl.every steps it searches the yaw targets that
# maximise the synced twin's predicted farm power; commands ramp to the target at a limited rate.
ctrl = TwinYawController(n_turbines, dt, **CONTROLLER_KW) if MODE == "twinctrl" else None

# --- Initial yaw command (consumed by the first step()) ---
t_ctrl = time.time()
yaw_cmd = shadow_schedule(n_turbines, 0.0) if MODE == "shadow" else ctrl.command(np.zeros(n_turbines))
ctrl_s = time.time() - t_ctrl
for i in range(n_turbines):
    interface.set_command(yaw=float(yaw_cmd[i]), turb_idx=i)


# ================================= Saving helper =================================
def save_results():
    with open(run_dir / f"{run_name}.pkl", "wb") as f:
        pickle.dump(results, f)
    with open(run_dir / f"{run_name}_rollouts.pkl", "wb") as f:
        pickle.dump({"rollouts": rollouts, "decisions": decisions, "dt": dt, "n": n_turbines,
                     "rollout_h": ROLLOUT_H, "mode": MODE}, f)


# ================================= Simulation loop =================================
results, rollouts, decisions = [], [], []
twin_ok = True          # a twin failure stops the twins, FAST.Farm keeps running
run_start = time.time()

for k in range(max_iter):
    t_now = (k + 1) * dt   # time at the end of this step

    # 1. Advance FAST.Farm one step with the buffered yaw_cmd
    t_ff = time.time()
    done = interface.step()
    ff_s = time.time() - t_ff

    # 2. Read the FAST.Farm measurements (all turbines)
    ff = {}
    for name in FF_MEASURES:
        if available and name not in available:
            continue
        try:
            ff[name] = np.asarray(interface.get_measure(name), float).reshape(-1)
        except Exception:
            continue

    # 3-5. FOWFSim-Dyn twins
    t_twin = time.time()
    pred_free = pred_sync = None
    if twin_ok:
        try:
            # 3. Advance both twins with the SAME yaw FAST.Farm just used; the twins follow
            #    the InflowWind profile from the .fstf themselves.
            twin_free.set_command(yaw=yaw_cmd)
            twin_sync.set_command(yaw=yaw_cmd)
            twin_free.step()
            twin_sync.step()
            # One-step predictions, read BEFORE syncing so twin_sync is a true prediction
            pred_free, pred_sync = {}, {}
            for pred, twin in ((pred_free, twin_free), (pred_sync, twin_sync)):
                for s in TWIN_SIGNALS:
                    v = twin.get_measure(s)
                    pred[s] = np.degrees(v) if s in ("pitch", "platform_rdy") else v

            # 4. Sync twin_sync to FAST.Farm: platform position/velocity, yaw, rotor speed,
            #    pitch, torque. Wake states are not measured and keep propagating in the twin.
            twin_sync.sync_from_ffconnect(interface, fields=SYNC_FIELDS)

            # 5. Rollout: twin_sync predicts ROLLOUT_H steps ahead on a copy (twin unchanged),
            #    using the yaw that will actually be commanded over that horizon.
            if k % ROLLOUT_EVERY == 0 and k + ROLLOUT_H < max_iter:
                if MODE == "shadow":
                    sched = np.array([shadow_schedule(n_turbines, (k + 1 + j) * dt) for j in range(ROLLOUT_H)])
                else:
                    sched = ctrl.ramp(yaw_cmd, ctrl.target, ROLLOUT_H)
                res = twin_sync.rollout(sched, measures=("power", "platform_tdx", "platform_tdy"))
                rollouts.append({"k": k, "t": t_now, "yaw": sched, **res})
        except Exception:
            twin_ok = False
            print(f"[{run_name}] twin failed at step {k}; FAST.Farm continues\n{traceback.format_exc()}")
    twin_s = time.time() - t_twin

    # 6. Store results (DOFO format: <quantity>_T<i>, angles in deg)
    ws, wd = twin_free._wind_at(t_now)   # inflow wind from the IW file at this time
    step_result = {"t": t_now, "wind_speed_SI": ws, "wind_direction_SI": wd,
                   "ff_step_s": ff_s, "twin_s": twin_s, "ctrl_s": ctrl_s}
    for i in range(n_turbines):
        for m, v in ff.items():
            step_result[f"{LOG_NAME.get(m, m)}_T{i}"] = float(np.degrees(v[i]) if m in ANGLES else v[i])
        step_result[f"ctrl_yaw_cmd_T{i}"] = float(yaw_cmd[i])   # yaw applied during this step
        for tag, pred in (("twin_free", pred_free), ("twin_sync", pred_sync)):
            if pred is not None:
                for s, v in pred.items():
                    step_result[f"{tag}_{s}_T{i}"] = float(v[i])
    step_result["total_power"] = float(sum(step_result.get(f"power_T{i}", 0.0) for i in range(n_turbines)))
    results.append(step_result)

    if (k + 1) % SAVE_EVERY == 0:
        save_results()
        p_free = sum(pred_free["power"]) / 1e6 if pred_free else float("nan")
        print(f"[{run_name}] t={t_now:.0f}s  P_FF={step_result['total_power'] / 1e6:.2f} MW  "
              f"P_twin_free={p_free:.2f} MW  FF {ff_s:.2f}s/step twin {twin_s:.2f}s/step  "
              f"wall {time.time() - run_start:.0f}s", flush=True)

    if done or k + 1 == max_iter:
        break

    # 7. Derive the yaw for the next step
    t_ctrl = time.time()
    if MODE == "shadow":
        yaw_cmd = shadow_schedule(n_turbines, t_now)
    else:
        if twin_ok and (k + 1) % ctrl.every == 0:
            try:
                info = ctrl.decide(twin_sync, yaw_cmd)   # coordinate search over twin rollouts
                info.update(k=k + 1, t=t_now)
                decisions.append(info)
                print(f"[{run_name}] t={t_now:.0f}s target {np.round(info['target'], 1)} "
                      f"pred gain {info['pred_gain'] / 1e3:+.1f} kW ({info['n_rollouts']} rollouts)", flush=True)
            except Exception:
                print(traceback.format_exc())
        yaw_cmd = ctrl.command(yaw_cmd)   # rate-limited step towards ctrl.target
    ctrl_s = time.time() - t_ctrl

    # 8. Send commands (buffered, consumed by the NEXT step())
    for i in range(n_turbines):
        interface.set_command(yaw=float(yaw_cmd[i]), turb_idx=i)

print(f"[{run_name}] finished {len(results)} steps in {time.time() - run_start:.0f} s")

# ================================= Save Results =================================
save_results()
print(f"Results saved to {run_dir / f'{run_name}.pkl'} ({len(results)} steps)")

# ================================= Plotting =================================
t_arr = np.array([r["t"] for r in results])


def series(key):
    """(steps, N) array of <key>_T<i>; NaN where missing (e.g. after a twin failure)."""
    return np.array([[r.get(f"{key}_T{i}", np.nan) for i in range(n_turbines)] for r in results])


def _savefig(fig, name):
    if SAVE_FIGURES:
        path = run_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


if SHOW_FIGURES or SAVE_FIGURES:
    # 1. Farm power: FAST.Farm vs free twin vs synced twin (one-step prediction)
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(t_arr, series("power").sum(1) / 1e6, label="FAST.Farm", lw=2)
    ax1.plot(t_arr, series("twin_free_power").sum(1) / 1e6, label="twin free", ls="--")
    ax1.plot(t_arr, series("twin_sync_power").sum(1) / 1e6, label="twin synced (1-step)", ls=":")
    ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Farm power (MW)")
    ax1.set_title("Farm power")
    ax1.legend(); ax1.grid(True); fig1.tight_layout()
    _savefig(fig1, "power")

    # 2. Yaw: commanded vs measured by FAST.Farm
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    yaw_cmd_arr, yaw_meas = series("ctrl_yaw_cmd"), series("yaw")
    for i in range(n_turbines):
        ax2.plot(t_arr, yaw_cmd_arr[:, i], label=f"T{i} cmd")
        ax2.plot(t_arr, yaw_meas[:, i], label=f"T{i} meas", ls="--")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Yaw (deg)")
    ax2.set_title("Yaw command vs. measured yaw")
    ax2.legend(); ax2.grid(True); fig2.tight_layout()
    _savefig(fig2, "yaw")

    # 3. Platform surge / sway: FAST.Farm vs free twin
    fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, key, label in ((ax3a, "platform_tdx", "Surge (m)"), (ax3b, "platform_tdy", "Sway (m)")):
        ff_arr, free_arr = series(key), series(f"twin_free_{key}")
        for i in range(n_turbines):
            line, = ax.plot(t_arr, ff_arr[:, i], label=f"T{i} FAST.Farm")
            ax.plot(t_arr, free_arr[:, i], ls="--", color=line.get_color(), label=f"T{i} twin free")
        ax.set_ylabel(label); ax.grid(True)
    ax3a.legend(ncol=2, fontsize=8); ax3b.set_xlabel("Time (s)")
    ax3a.set_title("Platform displacement")
    fig3.tight_layout()
    _savefig(fig3, "platform")

    # 4. Wind condition from the InflowWind file
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    line_speed, = ax4.plot(t_arr, [r["wind_speed_SI"] for r in results], color="tab:blue", lw=2)
    ax4.set_xlabel("Time (s)"); ax4.set_ylabel("Wind speed (m/s)", color="tab:blue")
    ax4.tick_params(axis="y", labelcolor="tab:blue")
    ax4d = ax4.twinx()
    line_dir, = ax4d.plot(t_arr, [r["wind_direction_SI"] for r in results], color="tab:orange", lw=2)
    ax4d.set_ylabel("Wind direction (deg)", color="tab:orange")
    ax4d.tick_params(axis="y", labelcolor="tab:orange")
    ax4.set_title("Wind condition (InflowWind)")
    ax4.legend([line_speed, line_dir], ["Wind speed", "Wind direction"])
    ax4.grid(True); fig4.tight_layout()
    _savefig(fig4, "wind")
