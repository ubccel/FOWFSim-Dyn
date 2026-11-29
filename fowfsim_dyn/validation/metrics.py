"""Error metrics between FOWFSim-Dyn replays and FAST.Farm runs."""
from __future__ import annotations

import numpy as np

from .dataset import Run

# Normalisation scales for the balanced objective: 1 MW of power error counts
# as much as 10 m of surge or sway error (and 1 deg of platform pitch).
REFS = {"power": 1e6, "platform_tdx": 10.0, "platform_tdy": 10.0, "platform_rdy": 1.0,
        "wind_speed": 1.0, "hub_wind_speed": 1.0}
RUN_FIELD = {"power": "power", "platform_tdx": "tdx", "platform_tdy": "tdy", "platform_rdy": "rdy",
             "wind_speed": "wind_speed", "hub_wind_speed": "wind_speed"}
T_SKIP = 200.0   # s, start-up excluded from all statistics


def reference(run: Run, signal: str, turbines) -> np.ndarray:
    return getattr(run, RUN_FIELD[signal])[:, list(turbines)]


def residuals(run: Run, out: dict, signals, turbines=None, stride: int = 1,
              t_skip: float = T_SKIP) -> np.ndarray:
    """Normalised residual vector; each run counts equally (divided by sqrt(length))."""
    sel = list(out["turbines"])
    cols = [sel.index(i) for i in (turbines if turbines is not None else sel)]
    mask = run.t >= t_skip
    res = []
    for s in signals:
        ref = reference(run, s, sel)[mask][::stride][:, cols]
        sim = out[s][mask][::stride][:, cols]
        r = (sim - ref) / REFS[s]
        r = r[np.isfinite(r)] if np.all(np.isfinite(ref)) else np.nan_to_num(r)
        res.append(r.ravel())
    res = np.concatenate(res) if res else np.zeros(0)
    return res / np.sqrt(max(len(res), 1))


def run_metrics(run: Run, out: dict, t_skip: float = T_SKIP) -> dict:
    """Bias / RMSE per signal and turbine, plus farm power."""
    sel = list(out["turbines"])
    mask = run.t >= t_skip
    m = {}
    for s in ("power", "platform_tdx", "platform_tdy", "platform_rdy", "hub_wind_speed", "wind_speed"):
        if s not in out:
            continue
        ref = reference(run, s, sel)[mask]
        sim = out[s][mask]
        d = sim - ref
        m[s] = {"ff_mean": np.nanmean(ref, 0), "sim_mean": np.nanmean(sim, 0),
                "bias": np.nanmean(d, 0), "rmse": np.sqrt(np.nanmean(d ** 2, 0))}
    if "power" in out and len(sel) == run.n:
        ref = run.power[mask].sum(1)
        sim = out["power"][mask].sum(1)
        d = sim - ref
        m["farm_power"] = {"ff_mean": ref.mean(), "sim_mean": sim.mean(), "bias": d.mean(),
                           "rmse": np.sqrt(np.mean(d ** 2)),
                           "nrmse": np.sqrt(np.mean(d ** 2)) / abs(ref.mean())}
    if "rollout_power" in out and len(out["rollout_power"]):
        for s in ("power", "platform_tdx", "platform_tdy"):
            e = out[f"rollout_{s}"]                      # (starts, H, N)
            m[f"rollout_{s}"] = {"rmse_by_h": np.sqrt(np.mean(e ** 2, axis=(0, 2))),
                                 "farm_rmse_by_h": np.sqrt(np.mean(e.sum(2) ** 2, axis=0))
                                 if s == "power" else None}
    return m
