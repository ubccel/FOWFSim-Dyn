"""Run FAST.Farm (via an ffconnect interface) with FOWFSim-Dyn twins in the loop.

Per control step:
  1. choose the yaw (prescribed schedule, or the twin-based controller);
  2. FAST.Farm steps;
  3. ``twin_free`` steps with the same wind and yaw and is never corrected;
  4. ``twin_sync`` steps (one-step-ahead prediction) and is then synced to the
     FAST.Farm measurements;
  5. every ``rollout_every`` steps the synced twin predicts ``rollout_h`` steps ahead.

The log is a list of dicts in the DOFO format (``power_T0``, ``yaw_T0`` in deg, ...)
plus twin predictions and timings, so ``fowfsim_dyn.validation`` can load it.
"""
from __future__ import annotations

import pickle
import time
import traceback
from pathlib import Path

import numpy as np

from ..simulator import FOWFSimDyn
from .controller import TwinYawController
from .schedules import shadow_schedule

FF_MEASURES = ("power", "yaw", "pitch", "pitch_blade2", "pitch_blade3", "torque", "rotor_speed",
               "generator_speed", "platform_tdx", "platform_tdy", "platform_tdz", "platform_rdx",
               "platform_rdy", "platform_rdz", "platform_tvx", "platform_tvy", "wind_speed",
               "wind_direction", "rotor_avg_wind_speed", "shaft_thrust")
ANGLES = {"yaw", "pitch", "pitch_blade2", "pitch_blade3", "platform_rdx", "platform_rdy", "platform_rdz"}
LOG_NAME = {"pitch": "pitch_b1", "pitch_blade2": "pitch_b2", "pitch_blade3": "pitch_b3"}
TWIN_SIGNALS = ("power", "platform_tdx", "platform_tdy", "rotor_speed", "torque", "pitch", "wind_speed",
                "hub_wind_speed", "platform_rdy")
SYNC_FIELDS = ("platform", "yaw", "rotor_speed", "pitch", "torque")


def _ff_measures(plant) -> dict:
    available = getattr(plant, "measure_map", None) or {}
    out = {}
    for name in FF_MEASURES:
        if available and name not in available:
            continue
        try:
            v = np.asarray(plant.get_measure(name), float).reshape(-1)
        except Exception:
            continue
        out[name] = v
    return out


def _twin_values(twin) -> dict:
    out = {}
    for s in TWIN_SIGNALS:
        v = twin.get_measure(s)
        out[s] = np.degrees(v) if s in ("pitch", "platform_rdy") else v
    return out


def run_live(plant, fstf, mode: str, name: str, out_dir, profile: str = "tuned_ti",
             rollout_every: int = 12, rollout_h: int = 24, controller_kw: dict | None = None,
             log=print) -> Path:
    """Drive ``plant`` (ffconnect interface or FakeFastFarm) with twins in the loop."""
    if mode not in ("shadow", "twinctrl"):
        raise ValueError("mode must be 'shadow' or 'twinctrl'")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n, dt = plant.num_turbines, plant.dt

    twin_free = FOWFSimDyn.from_fstf(fstf, profile=profile, logging=False)
    twin_sync = FOWFSimDyn.from_fstf(fstf, profile=profile, logging=False)
    for tw in (twin_free, twin_sync):
        tw.cfg.solver.dt_ctrl = dt
        tw.init()
    ctrl = TwinYawController(n, dt, **(controller_kw or {})) if mode == "twinctrl" else None

    records, rollouts, decisions = [], [], []
    yaw_cmd = np.zeros(n)
    twin_ok = True
    log(f"[{name}] init FAST.Farm: {n} turbines, dt {dt} s, {plant.max_iter} steps, mode {mode}")
    plant.init()

    def save():
        with open(out_dir / f"{name}.pkl", "wb") as f:
            pickle.dump(records, f)
        with open(out_dir / f"{name}_rollouts.pkl", "wb") as f:
            pickle.dump({"rollouts": rollouts, "decisions": decisions, "dt": dt, "n": n,
                         "rollout_h": rollout_h, "mode": mode}, f)

    t_wall0 = time.time()
    for k in range(plant.max_iter):
        t_now = k * dt
        # 1. yaw command
        tc = time.time()
        if mode == "shadow":
            yaw_cmd = shadow_schedule(n, t_now)
        else:
            if twin_ok and k > 0 and k % ctrl.every == 0:
                try:
                    info = ctrl.decide(twin_sync, yaw_cmd)
                    info.update(k=k, t=t_now)
                    decisions.append(info)
                    log(f"[{name}] t={t_now:.0f}s target {np.round(info['target'], 1)} "
                        f"pred gain {info['pred_gain'] / 1e3:+.1f} kW ({info['n_rollouts']} rollouts)")
                except Exception:
                    log(traceback.format_exc())
            yaw_cmd = ctrl.command(yaw_cmd)
        ctrl_s = time.time() - tc
        for i in range(n):
            plant.set_command(yaw=float(yaw_cmd[i]), turb_idx=i)

        # 2. FAST.Farm
        tf = time.time()
        done = plant.step()
        ff_s = time.time() - tf
        ff = _ff_measures(plant)

        # 3-5. twins
        tt = time.time()
        pred_free = pred_sync = None
        if twin_ok:
            try:
                twin_free.set_command(yaw=yaw_cmd)
                twin_sync.set_command(yaw=yaw_cmd)
                twin_free.step()
                twin_sync.step()
                pred_free, pred_sync = _twin_values(twin_free), _twin_values(twin_sync)
                twin_sync.sync_from_ffconnect(plant, fields=SYNC_FIELDS)
                if k % rollout_every == 0 and k + rollout_h < plant.max_iter:
                    if mode == "shadow":
                        sched = np.array([shadow_schedule(n, (k + 1 + j) * dt) for j in range(rollout_h)])
                    else:
                        sched = ctrl.ramp(yaw_cmd, ctrl.target, rollout_h)
                    res = twin_sync.rollout(sched, measures=("power", "platform_tdx", "platform_tdy"))
                    rollouts.append({"k": k, "t": (k + 1) * dt, "yaw": sched, **res})
            except Exception:
                twin_ok = False
                log(f"[{name}] twin failed at step {k}; FAST.Farm continues\n{traceback.format_exc()}")
        twin_s = time.time() - tt

        # 6. log
        ws, wd = twin_free._wind_at((k + 1) * dt)
        e = {"t": (k + 1) * dt, "wind_speed_SI": ws, "wind_direction_SI": wd,
             "ff_step_s": ff_s, "twin_s": twin_s, "ctrl_s": ctrl_s}
        for i in range(n):
            for m, v in ff.items():
                e[f"{LOG_NAME.get(m, m)}_T{i}"] = float(np.degrees(v[i]) if m in ANGLES else v[i])
            e[f"ctrl_yaw_cmd_T{i}"] = float(yaw_cmd[i])
            for tag, pred in (("twin_free", pred_free), ("twin_sync", pred_sync)):
                if pred is not None:
                    for s, v in pred.items():
                        e[f"{tag}_{s}_T{i}"] = float(v[i])
        e["total_power"] = float(sum(e.get(f"power_T{i}", 0.0) for i in range(n)))
        records.append(e)
        if (k + 1) % 50 == 0:
            save()
            log(f"[{name}] t={e['t']:.0f}s  P_FF={e['total_power'] / 1e6:.2f} MW  "
                f"P_twin_free={sum(pred_free['power']) / 1e6 if pred_free else float('nan'):.2f} MW  "
                f"FF {ff_s:.2f}s/step twin {twin_s:.2f}s/step  wall {time.time() - t_wall0:.0f}s")
        if done:
            break
    save()
    log(f"[{name}] finished {len(records)} steps in {time.time() - t_wall0:.0f} s")
    return out_dir / f"{name}.pkl"
