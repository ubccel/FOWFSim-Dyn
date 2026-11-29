"""Discover and load FAST.Farm (ffconnect / DOFO-style) logs."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "configs" / "fastfarm_dataset.yaml"


@dataclass
class Run:
    """One FAST.Farm run. Arrays are (K,) or (K, N), sampled at the end of each step."""
    name: str
    source: str
    path: Path
    fstf: Path
    layout: str
    split: str                      # "train" or "val"
    n: int
    dt: float
    t: np.ndarray
    yaw: np.ndarray                 # deg, absolute rotor heading
    power: np.ndarray               # W
    tdx: np.ndarray                 # m, relative to the turbine origin
    tdy: np.ndarray
    rdy: np.ndarray                 # deg, platform pitch
    rdz: np.ndarray                 # deg, platform yaw
    wind_speed: np.ndarray          # m/s, FAST.Farm measured wind at each turbine
    ws: np.ndarray                  # (K,) free-stream speed
    wd: np.ndarray                  # (K,) free-stream direction, FLORIS convention
    meta: dict = field(default_factory=dict)

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def wind_profile(self):
        t, ws, wd = self.t, self.ws, self.wd
        return lambda tt: (float(np.interp(tt, t, ws)), float(np.interp(tt, t, wd)))


def _col(log, key, n, default=np.nan):
    out = np.full((len(log), n), default, float)
    for i in range(n):
        k = f"{key}_T{i}"
        if k in log[0]:
            out[:, i] = [float(np.atleast_1d(r[k])[0]) for r in log]
    return out


def load_dataset_config(path=None) -> dict:
    with open(path or DEFAULT_DATASET) as f:
        return yaml.safe_load(f)


def load_run(pkl: Path, source: dict, cfg: dict) -> Run:
    pkl = Path(pkl)
    name = pkl.stem
    with open(pkl, "rb") as f:
        log = pickle.load(f)
    n = sum(1 for k in log[0] if k.startswith("power_T"))
    t = np.array([float(r["t"]) for r in log])

    layouts = source["layouts"]
    layout = None
    for key in sorted(layouts, key=len, reverse=True):
        if f"-{key}-" in f"-{name}-":
            layout = key
            break
    if layout is None:
        raise ValueError(f"Cannot tell the layout of run '{name}'")
    case_dir = Path(source["case_dir"])
    if source.get("case_dir_per_run"):      # live runs: each has its own case copy
        case_dir = case_dir / name
    fstf = case_dir / layouts[layout]

    default_ws, default_wd = cfg.get("default_wind", [10.0, 270.0])
    ws = np.array([float(r.get("wind_speed_SI", np.nan)) for r in log])
    wd = np.array([float(r.get("wind_direction_SI", np.nan)) for r in log])
    ws = np.where(np.isfinite(ws), ws, default_ws)
    wd = np.where(np.isfinite(wd), wd, default_wd)

    return Run(
        name=name, source=source["name"], path=pkl, fstf=fstf, layout=layout,
        split="train" if name in set(cfg.get("train", [])) else "val",
        n=n, dt=float(np.median(np.diff(t))) if len(t) > 1 else float(t[0]), t=t,
        yaw=_col(log, "yaw", n), power=_col(log, "power", n),
        tdx=_col(log, "platform_tdx", n), tdy=_col(log, "platform_tdy", n),
        rdy=_col(log, "platform_rdy", n), rdz=_col(log, "platform_rdz", n),
        wind_speed=_col(log, "wind_speed", n), ws=ws, wd=wd,
        meta={"has_ctrl": f"ctrl_yaw_cmd_T0" in log[0]},
    )


def discover(dataset=None, split: str | None = None, names=None) -> list[Run]:
    """All runs of the dataset config (optionally only one split or some names)."""
    cfg = load_dataset_config(dataset)
    exclude = set(cfg.get("exclude", []))
    runs = []
    prefixes = tuple(cfg.get("exclude_prefix", []))
    for src in cfg["sources"]:
        data_dir = Path(src["data_dir"])
        if not data_dir.is_absolute():
            data_dir = ROOT / data_dir
            src = dict(src, case_dir=str(ROOT / src["case_dir"]))
        if not data_dir.exists():
            continue
        for pkl in sorted(data_dir.glob("*/*.pkl")):
            if pkl.parent.name in exclude or pkl.stem != pkl.parent.name or pkl.stem.startswith(prefixes):
                continue
            run = load_run(pkl, src, cfg)
            if split is not None and run.split != split:
                continue
            if names is not None and run.name not in names:
                continue
            runs.append(run)
    return runs
