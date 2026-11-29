"""Readers for the FAST.Farm / InflowWind files used by the DOFO-FOWF cases,
plus the angle conventions that link the two simulators.

Conventions
-----------
* Twin wind direction: FLORIS convention in degrees (270 = flow towards +x),
  the same as DOFO's ``wind_direction_SI``.
* InflowWind ``PropagationDir`` / ``.wnd`` direction ``d`` (positive rotates
  the flow towards -y) maps to FLORIS ``270 + d`` (``dynamic_wind_profile.py``).
* Model flow angle: ``theta = 270 - floris_dir`` (deg), so the free stream is
  ``U [cos theta, sin theta]``.
* ffconnect ``wind_direction`` measure: ``270 + theta`` in degrees.
* Nacelle yaw is positive counter-clockwise (OpenFAST ``NacYaw`` and MATLAB
  ``YawAngle`` agree).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Angle conventions
# --------------------------------------------------------------------------- #
def floris_dir_to_flow_angle(floris_dir_deg):
    return np.radians(270.0 - np.asarray(floris_dir_deg, float))


def wind_vector(speed, floris_dir_deg):
    th = floris_dir_to_flow_angle(floris_dir_deg)
    return float(speed) * np.array([np.cos(th), np.sin(th)])


def flow_angle_to_floris_dir(theta_rad):
    return (270.0 - np.degrees(theta_rad)) % 360.0


def inflow_dir_to_floris_dir(prop_dir_deg):
    return (270.0 + np.asarray(prop_dir_deg, float)) % 360.0


# --------------------------------------------------------------------------- #
# Wind profiles (copied from DOFO-FOWF/dynamic_wind_profile.py)
# --------------------------------------------------------------------------- #
def parse_wnd(wnd_path):
    """Parse an InflowWind uniform-wind time series (.wnd).

    Columns: Time WindSpeed WindDir VertSpeed HorizShear VertShear LinVShear Gust.
    Only the first three are used.
    """
    times, speeds, dirs = [], [], []
    with open(wnd_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("!"):
                continue
            parts = line.split()
            times.append(float(parts[0]))
            speeds.append(float(parts[1]))
            dirs.append(float(parts[2]))
    return np.asarray(times), np.asarray(speeds), np.asarray(dirs)


@dataclass
class WindProfile:
    """Free-stream wind as a function of time: ``profile(t) -> (speed, floris_dir)``."""
    times: np.ndarray | None = None
    speeds: np.ndarray | None = None
    inflow_dirs: np.ndarray | None = None      # InflowWind convention, deg
    steady_speed: float | None = None
    steady_floris_dir: float | None = None

    @classmethod
    def steady(cls, speed, floris_dir=270.0):
        return cls(steady_speed=float(speed), steady_floris_dir=float(floris_dir))

    @classmethod
    def from_wnd(cls, path):
        t, s, d = parse_wnd(path)
        return cls(times=t, speeds=s, inflow_dirs=d)

    @classmethod
    def from_inflow(cls, inflow_path):
        """From an InflowWind input file (WindType 1 = steady, 2 = uniform .wnd)."""
        inflow_path = Path(inflow_path)
        if inflow_path.suffix.lower() == ".wnd":
            return cls.from_wnd(inflow_path)
        inflow = _read_fast_file(inflow_path)
        wind_type = int(inflow["WindType"])
        if wind_type == 1:
            return cls.steady(float(inflow["HWindSpeed"]),
                              float(inflow_dir_to_floris_dir(float(inflow["PropagationDir"]))))
        if wind_type == 2:
            fname = str(inflow["Filename_Uni"]).replace('"', "").strip()
            return cls.from_wnd(inflow_path.parent / fname)
        raise NotImplementedError(f"InflowWind WindType={wind_type} is not supported")

    def __call__(self, t):
        """Linear interpolation in time, held constant outside the samples (np.interp)."""
        if self.steady_speed is not None:
            return self.steady_speed, self.steady_floris_dir
        speed = float(np.interp(t, self.times, self.speeds))
        direction = float(inflow_dir_to_floris_dir(np.interp(t, self.times, self.inflow_dirs)))
        return speed, direction


def as_wind_profile(wind):
    """Accept a WindProfile, a callable, an IW.dat / .wnd path or a (speed, dir) pair."""
    if wind is None or isinstance(wind, WindProfile) or callable(wind):
        return wind
    if isinstance(wind, (str, Path)):
        return WindProfile.from_inflow(wind)
    speed, direction = wind
    return WindProfile.steady(speed, direction)


# --------------------------------------------------------------------------- #
# FAST.Farm case files
# --------------------------------------------------------------------------- #
def _read_fast_file(path):
    try:
        from openfast_toolbox.io.fast_input_file import FASTInputFile
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading OpenFAST files needs `openfast_toolbox` "
                          "(pip install openfast_toolbox)") from e
    return FASTInputFile(str(path))


@dataclass
class FastFarmCase:
    fstf_path: Path
    neutral_positions: np.ndarray     # (N, 2) WT_X, WT_Y
    dt_low: float
    t_max: float
    inflow_file: Path | None
    turbine_files: list
    initial_offsets: np.ndarray       # (N, 2) PtfmSurge / PtfmSway
    initial_rotor_speed: np.ndarray   # (N,) rad/s
    initial_pitch_deg: np.ndarray     # (N,)
    initial_yaw_deg: np.ndarray       # (N,)


def read_fstf(fstf_path) -> FastFarmCase:
    """Read the layout, time settings and turbine initial conditions of a FAST.Farm case."""
    fstf_path = Path(fstf_path)
    fstf = _read_fast_file(fstf_path)
    wt = np.asarray(fstf["WindTurbines"], dtype=object)
    neutral = np.column_stack([wt[:, 0].astype(float), wt[:, 1].astype(float)])
    n = len(neutral)
    turbine_files = [str(f).replace('"', "").strip() for f in wt[:, 3]]

    inflow = None
    try:
        name = str(fstf["InflowFile"]).replace('"', "").strip()
        inflow = (fstf_path.parent / name).resolve()
    except KeyError:
        pass

    offsets = np.zeros((n, 2))
    rot_speed = np.full(n, np.nan)
    pitch = np.zeros(n)
    yaw = np.zeros(n)
    for i, tf in enumerate(turbine_files):
        try:
            fst_path = (fstf_path.parent / tf).resolve()
            fst = _read_fast_file(fst_path)
            ed_name = str(fst["EDFile"]).replace('"', "").strip()
            ed = _read_fast_file(fst_path.parent / ed_name)
            offsets[i] = [float(ed["PtfmSurge"]), float(ed["PtfmSway"])]
            rot_speed[i] = float(ed["RotSpeed"]) * 2 * np.pi / 60.0
            pitch[i] = float(ed["BlPitch(1)"])
            yaw[i] = float(ed["NacYaw"])
        except Exception:  # missing / unreadable turbine files: keep defaults
            continue

    def _get(key, default):
        try:
            return float(fstf[key])
        except (KeyError, TypeError, ValueError):
            return default

    return FastFarmCase(
        fstf_path=fstf_path, neutral_positions=neutral,
        dt_low=_get("DT_Low", 5.0), t_max=_get("TMax", np.nan),
        inflow_file=inflow, turbine_files=turbine_files,
        initial_offsets=offsets, initial_rotor_speed=rot_speed,
        initial_pitch_deg=pitch, initial_yaw_deg=yaw,
    )


# --------------------------------------------------------------------------- #
# DOFO-style log entries -> ffconnect-unit measures
# --------------------------------------------------------------------------- #
def measures_from_log_entry(entry: dict, num_turbines: int) -> dict:
    """Convert one DOFO log dict (``yaw_T0`` in deg, ...) into ffconnect-unit arrays.

    Missing quantities are simply left out.
    """
    def col(key, scale=1.0):
        keys = [f"{key}_T{i}" for i in range(num_turbines)]
        if all(k in entry for k in keys):
            return np.array([float(np.atleast_1d(entry[k])[0]) for k in keys]) * scale
        return None

    out = {}
    deg = np.pi / 180.0
    for name, key, scale in [
        ("power", "power", 1.0), ("yaw", "yaw", deg), ("pitch", "pitch_b1", deg),
        ("pitch", "pitch", deg), ("platform_tdx", "platform_tdx", 1.0),
        ("platform_tdy", "platform_tdy", 1.0), ("platform_tvx", "platform_tvx", 1.0),
        ("platform_tvy", "platform_tvy", 1.0), ("platform_rdz", "platform_rdz", deg),
        ("rotor_speed", "rotor_speed", 1.0), ("torque", "torque", 1.0),
        ("wind_speed", "wind_speed", 1.0),
    ]:
        if name in out:
            continue
        v = col(key, scale)
        if v is not None:
            out[name] = v
    return out
