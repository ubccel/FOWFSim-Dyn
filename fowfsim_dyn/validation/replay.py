"""Replay a FAST.Farm run in FOWFSim-Dyn.

Modes
-----
``free``     same free-stream wind and yaw as FAST.Farm; the twin's platforms
             move on their own (pure simulation).
``synced``   digital-twin mode: after every step the twin is synced to the
             measured platform position / velocity and yaw. Recorded values are
             one-step-ahead predictions from the synced state.
``rollout``  ``synced``, plus every ``every`` steps a rollout of ``horizon``
             steps with the logged yaw; returns prediction errors by horizon.
"""
from __future__ import annotations

import numpy as np

from ..config import load_config
from ..io_openfast import read_fstf
from ..simulator import FOWFSimDyn
from .dataset import Run

SIGNALS = ("power", "platform_tdx", "platform_tdy", "platform_rdy", "hub_wind_speed", "wind_speed")


def nest(flat: dict | None) -> dict:
    """{"turbine.cp_scale": 0.9} -> {"turbine": {"cp_scale": 0.9}}."""
    out: dict = {}
    for key, value in (flat or {}).items():
        d = out
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = value
    return out


def make_sim(run: Run, profile: str = "tuned_ti", params: dict | None = None,
             turbines=None, logging: bool = False) -> FOWFSimDyn:
    """Twin set up like the FAST.Farm run (optionally only some turbines)."""
    case = read_fstf(run.fstf)
    sel = list(range(run.n)) if turbines is None else list(turbines)
    cfg = load_config(profile=profile, **nest(params))
    cfg.farm.neutral_positions = case.neutral_positions[sel].tolist()
    cfg.farm.initial_offsets = case.initial_offsets[sel].tolist()
    if np.all(np.isfinite(case.initial_rotor_speed)):
        cfg.initial.rotor_speed = case.initial_rotor_speed[sel].tolist()
    cfg.initial.pitch_deg = case.initial_pitch_deg[sel].tolist()
    cfg.initial.yaw_deg = case.initial_yaw_deg[sel].tolist()
    cfg.solver.dt_ctrl = run.dt
    cfg.solver.t_max = run.t_end
    cfg.wind.inflow_file = None
    sim = FOWFSimDyn(cfg, logging=logging)
    sim.set_wind_profile(run.wind_profile())
    sim.init()
    return sim


def _record(sim, out, k):
    for s in out:
        v = sim.get_measure(s)
        out[s][k] = np.degrees(v) if s == "platform_rdy" else v


def replay(run: Run, mode: str = "free", profile: str = "tuned_ti", params: dict | None = None,
           turbines=None, horizon: int = 24, every: int = 12, signals=SIGNALS,
           measured_platform_yaw: bool = False) -> dict:
    """Run the twin through a FAST.Farm run; returns arrays aligned with ``run.t``.

    Result keys: each signal -> (K, n_sel); for ``rollout`` also ``rollout_<signal>``
    -> (starts, horizon, n_sel) errors (twin - FAST.Farm) and ``rollout_start``.
    """
    sel = list(range(run.n)) if turbines is None else list(turbines)
    sim = make_sim(run, profile, params, sel)
    K = len(run.t)
    out = {s: np.full((K, len(sel)), np.nan) for s in signals}
    yaw = run.yaw[:, sel]
    synced = mode in ("synced", "rollout")
    if synced:
        tvx = np.gradient(run.tdx[:, sel], run.t, axis=0)
        tvy = np.gradient(run.tdy[:, sel], run.t, axis=0)
    roll = {f"rollout_{s}": [] for s in ("power", "platform_tdx", "platform_tdy")}
    roll_start = []

    yaw_prev = np.asarray(sim.get_yaw_command(), float)
    rdz = np.radians(run.rdz[:, sel])
    for k in range(K):
        sim.set_command(yaw=yaw_prev)
        if measured_platform_yaw and k > 0:
            sim.set_platform_yaw(rdz[k - 1])     # exogenous: FAST.Farm platform yaw
        sim.step()
        _record(sim, out, k)
        yaw_prev = yaw[k]
        if synced:
            sim.sync({"platform_tdx": run.tdx[k, sel], "platform_tdy": run.tdy[k, sel],
                      "platform_tvx": tvx[k], "platform_tvy": tvy[k],
                      "yaw": np.radians(yaw[k])}, fields=("platform", "yaw"))
            if mode == "rollout" and k % every == 0 and k + horizon < K and run.t[k] >= 200.0:
                res = sim.rollout(yaw[k:k + horizon], measures=tuple(s.split("rollout_")[1] for s in roll))
                for key in roll:
                    s = key.split("rollout_")[1]
                    ref = {"power": run.power, "platform_tdx": run.tdx,
                           "platform_tdy": run.tdy}[s][k + 1:k + 1 + horizon][:, sel]
                    roll[key].append(res[s] - ref)
                roll_start.append(k)
    out["t"] = run.t.copy()
    out["turbines"] = np.array(sel)
    if mode == "rollout":
        for key, v in roll.items():
            out[key] = np.array(v)
        out["rollout_start"] = np.array(roll_start)
    return out
