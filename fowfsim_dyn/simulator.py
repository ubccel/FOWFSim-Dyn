"""FOWFSimDyn: ffconnect-style interface to the FOWFSim-Dyn model.

Typical loop (same shape as ``ffconnect.FastFarmInterface``)::

    sim = FOWFSimDyn.from_yaml("configs/1x3.yaml")
    sim.init()
    while True:
        sim.set_wind(speed, direction)          # m/s, FLORIS-convention deg
        sim.set_command(yaw=deg, turb_idx=i)    # pitch / torque optional
        done = sim.step()                       # advances one control interval
        p = sim.get_measure("power")
        if done:
            break

Digital-twin helpers: ``sync``, ``sync_from_ffconnect``, ``get_state`` /
``set_state``, ``copy`` and ``rollout``. All user-facing arrays use the user's
turbine order (YAML / .fstf order); the model runs in upstream-first order.
"""
from __future__ import annotations

import copy as _copy
import pickle
from pathlib import Path

import numpy as np

from .config import Config, load_config
from .controller import BaselineController
from .integrator import STEPPERS
from .io_openfast import (WindProfile, as_wind_profile, read_fstf, wind_vector)
from .model import Inputs, ModelParams, build_params, evaluate, initial_state

# ffconnect measure names (and units) the twin can provide
MEASURE_NAMES = (
    "power", "yaw", "pitch", "torque", "rotor_speed", "generator_speed",
    "platform_tdx", "platform_tdy", "platform_tvx", "platform_tvy",
    "wind_speed", "wind_direction",
    # twin-only extras
    "hub_wind_speed", "platform_rdy",
    "thrust", "thrust_x", "thrust_y", "ct", "cp", "tsr", "incident_wind_x", "incident_wind_y",
    "shutdown", "abs_position_x", "abs_position_y", "mooring_force_x", "mooring_force_y",
    "axial_induction",
)


class FOWFSimDyn:
    """Dynamic floating offshore wind farm model with an ffconnect-like API."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self, config: Config | dict | str | Path | None = None, logging: bool = True,
                 profile: str | None = None, **overrides):
        """``profile``: "tuned_ti" (default; three-input model fitted to FAST.Farm),
        "tuned_ai" (axial-induction model fitted to FAST.Farm) or "original" (paper / MATLAB values).

        In the "axial_induction" model the rotor speed is not a state (it stays at its
        initial value), ``tsr`` is 0, and the pitch / torque measures are not used by the plant.
        """
        self.cfg: Config = load_config(config, profile=profile, **overrides)
        self.n = self.cfg.num_turbines
        self.logging = logging
        self.params: ModelParams | None = None
        self._initialised = False
        self.log: list[dict] = []
        self._wind_profile = as_wind_profile(self.cfg.wind.inflow_file)

    @classmethod
    def from_yaml(cls, path, **kwargs):
        return cls(Path(path), **kwargs)

    @classmethod
    def from_fstf(cls, fstf_path, config=None, use_initial_conditions=True, profile=None, **kwargs):
        """Build from a FAST.Farm case: layout, DT_Low, TMax, InflowWind file and
        (optionally) each turbine's ElastoDyn initial conditions."""
        case = read_fstf(fstf_path)
        cfg = load_config(config, profile=profile)
        cfg.farm.neutral_positions = case.neutral_positions.tolist()
        cfg.solver.dt_ctrl = case.dt_low
        if np.isfinite(case.t_max):
            cfg.solver.t_max = case.t_max
        if case.inflow_file is not None:
            cfg.wind.inflow_file = str(case.inflow_file)
        if use_initial_conditions:
            cfg.farm.initial_offsets = case.initial_offsets.tolist()
            if np.all(np.isfinite(case.initial_rotor_speed)):
                cfg.initial.rotor_speed = case.initial_rotor_speed.tolist()
            cfg.initial.pitch_deg = case.initial_pitch_deg.tolist()
            cfg.initial.yaw_deg = case.initial_yaw_deg.tolist()
        sim = cls(cfg, **kwargs)
        sim.fastfarm_case = case
        return sim

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def num_turbines(self) -> int:
        return self.n

    @property
    def dt(self) -> float:
        """Control interval (one ``step()``), like ffconnect's ``dt``."""
        return self.cfg.solver.dt_ctrl

    @property
    def max_iter(self) -> int | None:
        t_max = self.cfg.solver.t_max
        return None if t_max is None else int(round(t_max / self.dt))

    @property
    def time(self) -> float:
        return self.t

    @property
    def num_iter(self) -> int:
        return self._num_iter

    # ------------------------------------------------------------------ #
    # Order helpers (user <-> internal)
    # ------------------------------------------------------------------ #
    def _to_int(self, a):
        return np.asarray(a)[self.params.order]

    def _to_user(self, a):
        a = np.asarray(a)
        out = np.empty_like(a)
        out[self.params.order] = a
        return out

    def _per_turbine(self, value, name):
        arr = np.asarray(value, float)
        if arr.ndim == 0:
            return np.full(self.n, float(arr))
        if arr.shape != (self.n,):
            raise ValueError(f"{name} must be a scalar or have shape ({self.n},), got {arr.shape}")
        return arr.copy()

    # ------------------------------------------------------------------ #
    # Initialisation
    # ------------------------------------------------------------------ #
    def init(self, wind_speed: float | None = None, wind_direction: float | None = None):
        """Build the mooring table and wake mesh, set the initial state, clear the log.

        Wind defaults: the configured InflowWind profile at t = 0 if any,
        otherwise ``cfg.initial``.
        """
        ic = self.cfg.initial
        if wind_speed is None or wind_direction is None:
            if self._wind_profile is not None:
                ws0, wd0 = self._wind_profile(0.0)
            else:
                ws0, wd0 = ic.wind_speed, ic.wind_direction
            wind_speed = ws0 if wind_speed is None else wind_speed
            wind_direction = wd0 if wind_direction is None else wind_direction

        ref = self.cfg.environment.ref_wind_speed or float(wind_speed)
        self.params = build_params(self.cfg, ref)
        p = self.params
        self._stepper = STEPPERS[self.cfg.solver.integrator]
        self._n_sub = max(1, int(round(self.dt / self.cfg.solver.dt)))
        self._dt_int = self.dt / self._n_sub

        self._wind = (float(wind_speed), float(wind_direction))
        self._wind_prev_vec = wind_vector(*self._wind)
        self._explicit_wind = False

        # Commands (user order). NaN = not commanded -> baseline controller.
        self._yaw_cmd_deg = self._per_turbine(ic.yaw_deg, "initial.yaw_deg")
        self._pitch_cmd_deg = np.full(self.n, np.nan)
        self._torque_cmd = np.full(self.n, np.nan)
        self._ai_cmd = self._per_turbine(ic.axial_induction, "initial.axial_induction")
        self._platform_yaw = np.zeros(self.n)       # rad, user order (set_platform_yaw / sync)

        # Initial rotor speed: optimal TSR, capped at rated
        D = self.cfg.turbine.rotor_diameter
        G = self.cfg.turbine.gearbox_ratio
        if ic.rotor_speed is None:
            w_opt = p.aero.optimal_tsr(0.0) * wind_speed / (D / 2)
            omega0 = np.full(self.n, min(w_opt, self.cfg.controller.vs_rt_gn_sp / G))
        else:
            omega0 = self._per_turbine(ic.rotor_speed, "initial.rotor_speed")

        offsets = np.zeros((self.n, 2)) if self.cfg.farm.initial_offsets is None \
            else np.asarray(self.cfg.farm.initial_offsets, float).reshape(self.n, 2)
        neutral_user = np.asarray(self.cfg.farm.neutral_positions, float).reshape(self.n, 2)
        pos0 = (neutral_user + offsets)[p.order]
        self.x = initial_state(p, wind_vector(*self._wind), pos0, omega0[p.order])

        # Baseline controller memory (internal order, generator side)
        self.controller = BaselineController(self.cfg.controller, self.n)
        pitch0 = np.radians(self._per_turbine(ic.pitch_deg, "initial.pitch_deg"))[p.order]
        self.controller.reset(omega0[p.order] * G, pitch=pitch0)
        self._applied_pitch_deg = np.degrees(pitch0)            # internal order
        self._applied_torque = self.controller.torque.copy()   # internal order, HSS

        self._preshut = np.zeros(self.n, bool)
        self.t = 0.0
        self._num_iter = 0
        self.log = []
        self._initialised = True
        self._update_outputs()
        return self

    def settle(self, duration: float, lock_platforms: bool = True, reset_time: bool = True):
        """Let the wakes develop (e.g. before starting a twin), without logging.

        With ``lock_platforms`` the platforms are held (paper: locked for the first
        1000 s). With ``reset_time`` the clock and iteration counter restart at 0.
        """
        self._require_init()
        saved_motion, saved_logging = self.params.turb_motion, self.logging
        if lock_platforms:
            self.params.turb_motion = 0.0
            pos, vel, wake, omega = self.params.split(self.x)
            self.x = self.params.join(pos, np.zeros_like(vel), wake, omega)
        self.logging = False
        try:
            for _ in range(int(round(duration / self.dt))):
                self.step()
        finally:
            self.params.turb_motion, self.logging = saved_motion, saved_logging
        if reset_time:
            self.t, self._num_iter = 0.0, 0
        self._update_outputs()
        return self

    def _require_init(self):
        if not self._initialised:
            raise RuntimeError("Call `init()` first")

    # ------------------------------------------------------------------ #
    # Wind and commands
    # ------------------------------------------------------------------ #
    def set_wind(self, speed: float, direction: float = 270.0):
        """Free-stream wind for the next step(s): m/s, FLORIS-convention deg."""
        self._wind = (float(speed), float(direction))
        self._explicit_wind = True

    def set_wind_profile(self, wind):
        """Drive the free stream from an IW.dat / .wnd path, a WindProfile or a
        callable ``t -> (speed, floris_dir)``. Overrides earlier ``set_wind`` calls."""
        self._wind_profile = as_wind_profile(wind)
        self._explicit_wind = False

    def _wind_at(self, t):
        if self._wind_profile is not None and not self._explicit_wind:
            return self._wind_profile(t)
        return self._wind

    def set_command(self, yaw=None, pitch=None, torque=None, axial_induction=None, turb_idx=None):
        """Buffer commands for the next ``step()`` (they persist until changed).

        Args:
            yaw: nacelle yaw, deg (positive counter-clockwise).
            pitch: collective pitch, deg. Overrides the baseline controller.
            torque: generator torque, N m (HSS side). Overrides the baseline controller.
            axial_induction: axial induction factor ("axial_induction" model only).
            turb_idx: turbine index (user order). ``None`` -> all turbines
                (scalar or array of shape (N,)).
        """
        for value, buf in ((yaw, self._yaw_cmd_deg), (pitch, self._pitch_cmd_deg),
                           (torque, self._torque_cmd), (axial_induction, self._ai_cmd)):
            if value is None:
                continue
            if turb_idx is None:
                buf[:] = self._per_turbine(value, "command")
            else:
                buf[turb_idx] = float(np.asarray(value).reshape(-1)[0])

    def release_command(self, pitch=False, torque=False, turb_idx=None):
        """Hand pitch and/or torque back to the baseline controller."""
        sel = slice(None) if turb_idx is None else turb_idx
        if pitch:
            self._pitch_cmd_deg[sel] = np.nan
        if torque:
            self._torque_cmd[sel] = np.nan

    def set_platform_yaw(self, platform_yaw_rad, turb_idx=None):
        """Platform yaw [rad] (e.g. measured ``platform_rdz``). It rotates the fairleads in
        the mooring model; the rotor heading is still the yaw command. Held until changed."""
        if turb_idx is None:
            self._platform_yaw = self._per_turbine(platform_yaw_rad, "platform_yaw")
        else:
            self._platform_yaw[turb_idx] = float(np.asarray(platform_yaw_rad).reshape(-1)[0])

    def _platform_yaw_int(self):
        if not np.any(self._platform_yaw):
            return None
        return self._to_int(self._platform_yaw)

    def update_command(self, yaw=None, pitch=None, torque=None, axial_induction=None):
        """Set commands for all turbines and advance one step (ffconnect style)."""
        self.set_command(yaw=yaw, pitch=pitch, torque=torque, axial_induction=axial_induction)
        return self.step()

    def get_yaw_command(self):
        return self._yaw_cmd_deg.copy()

    # ------------------------------------------------------------------ #
    # Time stepping
    # ------------------------------------------------------------------ #
    def _resolve_inputs(self, omega_int, dt):
        """Combine user commands and the baseline controller (internal order)."""
        p = self.params
        G = self.cfg.turbine.gearbox_ratio
        pitch_cmd = self._to_int(self._pitch_cmd_deg)
        torque_cmd = self._to_int(self._torque_cmd)
        if self.cfg.controller.enabled:
            meas_pitch = np.where(np.isnan(pitch_cmd), np.radians(self._applied_pitch_deg),
                                  np.radians(pitch_cmd))
            tq_base, pitch_base = self.controller.update(omega_int * G, dt, measured_pitch=meas_pitch)
        else:
            tq_base, pitch_base = self._applied_torque, np.radians(self._applied_pitch_deg)
        pitch_deg = np.where(np.isnan(pitch_cmd), np.degrees(pitch_base), pitch_cmd)
        torque = np.where(np.isnan(torque_cmd), tq_base, torque_cmd)
        self._applied_pitch_deg, self._applied_torque = pitch_deg, torque
        return Inputs(yaw=np.radians(self._to_int(self._yaw_cmd_deg)), pitch_deg=pitch_deg,
                      torque=torque * G, axial_induction=self._to_int(self._ai_cmd),
                      platform_yaw=self._platform_yaw_int())

    def step(self) -> bool:
        """Advance one control interval. Returns True when ``max_iter`` is reached."""
        self._require_init()
        p = self.params
        for _ in range(self._n_sub):
            ws, wd = self._wind_at(self.t)
            wind_vec = wind_vector(ws, wd)
            wind_acc = (wind_vec - self._wind_prev_vec) / self._dt_int
            self._wind_prev_vec = wind_vec
            omega = p.split(self.x)[3]
            u = self._resolve_inputs(omega, self._dt_int)
            preshut = self._preshut.copy()
            f = lambda x: evaluate(x, u, wind_vec, p, preshut, wind_acc)  # noqa: E731
            self.x, out0 = self._stepper(f, self.x, self._dt_int)
            # Simulink Delay1: shutdown at this sample drives the next sample
            self._preshut = out0.shutdown.copy()
            self._last_inputs = u
            self.t += self._dt_int
        self._num_iter += 1
        self._update_outputs()
        if self.logging:
            self.log.append(self._log_entry())
        return self.max_iter is not None and self._num_iter >= self.max_iter

    def _update_outputs(self):
        """Outputs at the current state with the currently applied inputs."""
        p = self.params
        G = self.cfg.turbine.gearbox_ratio
        u = Inputs(yaw=np.radians(self._to_int(self._yaw_cmd_deg)), pitch_deg=self._applied_pitch_deg,
                   torque=self._applied_torque * G, axial_induction=self._to_int(self._ai_cmd),
                   platform_yaw=self._platform_yaw_int())
        ws, wd = self._wind_at(self.t)
        self._out_wind = (ws, wd)
        _, self.outputs = evaluate(self.x, u, wind_vector(ws, wd), p, self._preshut)

    # ------------------------------------------------------------------ #
    # Measurements
    # ------------------------------------------------------------------ #
    def get_measure(self, name: str, turb_idx: int | None = None):
        """Current value of a measure in ffconnect units, user turbine order.

        Returns shape (N,), or (1,) when ``turb_idx`` is given.
        """
        self._require_init()
        vals = self._measure(name)
        return np.atleast_1d(vals if turb_idx is None else vals[turb_idx])

    def get_all_measures(self) -> dict:
        return {name: self._measure(name) for name in MEASURE_NAMES}

    def _measure(self, name):
        p, o = self.params, self.outputs
        G = self.cfg.turbine.gearbox_ratio
        pos, vel, _, omega = p.split(self.x)
        neutral = p.neutral
        if name == "power":
            v = o.power * self.cfg.turbine.generator_efficiency
        elif name == "yaw":
            return np.radians(self._yaw_cmd_deg.copy())
        elif name == "pitch":
            v = np.radians(self._applied_pitch_deg)
        elif name == "torque":
            v = self._applied_torque
        elif name == "rotor_speed":
            v = omega
        elif name == "generator_speed":
            v = omega * G
        elif name == "platform_tdx":
            v = pos[:, 0] - neutral[:, 0]
        elif name == "platform_tdy":
            v = pos[:, 1] - neutral[:, 1]
        elif name == "platform_tvx":
            v = vel[:, 0]
        elif name == "platform_tvy":
            v = vel[:, 1]
        elif name == "abs_position_x":
            v = pos[:, 0]
        elif name == "abs_position_y":
            v = pos[:, 1]
        elif name == "wind_speed":
            v = np.linalg.norm(o.incident_wind, axis=1)
        elif name == "wind_direction":
            v = 270.0 + np.degrees(np.arctan2(o.incident_wind[:, 1], o.incident_wind[:, 0]))
        elif name == "incident_wind_x":
            v = o.incident_wind[:, 0]
        elif name == "incident_wind_y":
            v = o.incident_wind[:, 1]
        elif name == "thrust":
            v = np.linalg.norm(o.thrust, axis=1)
        elif name == "thrust_x":
            v = o.thrust[:, 0]
        elif name == "thrust_y":
            v = o.thrust[:, 1]
        elif name == "mooring_force_x":
            v = o.mooring_force[:, 0]
        elif name == "mooring_force_y":
            v = o.mooring_force[:, 1]
        elif name in ("ct", "cp", "tsr"):
            v = getattr(o, name)
        elif name == "hub_wind_speed":
            v = o.hub_wind_speed
        elif name == "platform_rdy":
            v = o.platform_pitch
        elif name == "axial_induction":
            # effective a after the rated-power cap (axial_induction model; NaN otherwise)
            v = o.axial_induction
        elif name == "shutdown":
            v = o.shutdown.astype(float)
        else:
            raise KeyError(f"Unknown measure '{name}'. Available: {MEASURE_NAMES}")
        return self._to_user(np.asarray(v, float))

    def total_power(self) -> float:
        return float(self._measure("power").sum())

    # ------------------------------------------------------------------ #
    # Logging (DOFO style)
    # ------------------------------------------------------------------ #
    def _log_entry(self) -> dict:
        ws, wd = self._out_wind
        m = {k: self._measure(k) for k in (
            "power", "pitch", "torque", "rotor_speed", "platform_tdx", "platform_tdy",
            "platform_tvx", "platform_tvy", "wind_speed", "wind_direction", "thrust", "ct", "cp",
            "hub_wind_speed", "platform_rdy", "axial_induction")}
        entry = {"t": self.t, "wind_speed_SI": ws, "wind_direction_SI": wd}
        for i in range(self.n):
            entry[f"power_T{i}"] = float(m["power"][i])
            entry[f"yaw_T{i}"] = float(self._yaw_cmd_deg[i])
            entry[f"pitch_T{i}"] = float(np.degrees(m["pitch"][i]))
            entry[f"torque_T{i}"] = float(m["torque"][i])
            entry[f"rotor_speed_T{i}"] = float(m["rotor_speed"][i])
            for k in ("platform_tdx", "platform_tdy", "platform_tvx", "platform_tvy",
                      "wind_speed", "wind_direction", "thrust", "ct", "cp", "hub_wind_speed",
                      "axial_induction"):
                entry[f"{k}_T{i}"] = float(m[k][i])
            entry[f"platform_rdy_T{i}"] = float(np.degrees(m["platform_rdy"][i]))
        entry["total_power"] = float(m["power"].sum())
        return entry

    def save_log(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.log, f)
        return path

    def log_array(self, key: str) -> np.ndarray:
        """Stack a logged quantity: ``log_array("power")`` -> (steps, N); ``"t"`` -> (steps,)."""
        if self.log and key in self.log[0]:
            return np.array([r[key] for r in self.log])
        return np.array([[r[f"{key}_T{i}"] for i in range(self.n)] for r in self.log])

    # ------------------------------------------------------------------ #
    # Digital-twin helpers
    # ------------------------------------------------------------------ #
    def sync(self, measures: dict, fields=("platform", "yaw", "rotor_speed", "pitch", "torque"),
             include_platform_yaw: bool = False):
        """Overwrite the turbine states with measurements (ffconnect units, user order).

        * ``platform``: position = neutral + (platform_tdx, platform_tdy); velocity from
          ``platform_tvx/tvy`` if given, otherwise the model velocity is kept.
        * ``yaw``: held yaw command = measured yaw (+ ``platform_rdz`` if
          ``include_platform_yaw``).
        * ``rotor_speed``: rotor speed state.
        * ``pitch`` / ``torque``: re-initialise the baseline controller around the
          measured values so it continues smoothly.

        Wake states are not measured; they keep propagating inside the twin.
        """
        self._require_init()
        p = self.params
        pos, vel, wake, omega = p.split(self.x)
        pos, vel, omega = pos.copy(), vel.copy(), omega.copy()
        m = {k: np.asarray(v, float).reshape(-1) for k, v in measures.items()}
        if "platform" in fields and "platform_tdx" in m and "platform_tdy" in m:
            td = np.column_stack([m["platform_tdx"], m["platform_tdy"]])[p.order]
            pos = p.neutral + td
            if "platform_tvx" in m and "platform_tvy" in m:
                vel = np.column_stack([m["platform_tvx"], m["platform_tvy"]])[p.order]
        if "yaw" in fields and "yaw" in m:
            yaw = m["yaw"] + (m["platform_rdz"] if include_platform_yaw and "platform_rdz" in m else 0.0)
            self._yaw_cmd_deg = np.degrees(yaw)
        if "rotor_speed" in fields and "rotor_speed" in m:
            omega = m["rotor_speed"][p.order]
        if "platform_yaw" in fields and "platform_rdz" in m:
            self._platform_yaw = m["platform_rdz"].copy()
        self.x = p.join(pos, vel, wake, omega)

        pitch = m["pitch"][p.order] if ("pitch" in fields and "pitch" in m) else None
        torque = m["torque"][p.order] if ("torque" in fields and "torque" in m) else None
        if pitch is not None or "rotor_speed" in fields or torque is not None:
            G = self.cfg.turbine.gearbox_ratio
            self.controller.reset(omega * G,
                                  pitch=np.radians(self._applied_pitch_deg) if pitch is None else pitch,
                                  torque=self._applied_torque if torque is None else torque)
            self._applied_pitch_deg = np.degrees(self.controller.pitch)
            self._applied_torque = self.controller.torque.copy()
        self._update_outputs()

    def sync_from_ffconnect(self, interface, fields=("platform", "yaw", "rotor_speed", "pitch", "torque"),
                            include_platform_yaw: bool = False):
        """``sync`` using a live ``ffconnect`` interface (reads whatever it measures)."""
        names = ["platform_tdx", "platform_tdy", "platform_tvx", "platform_tvy", "platform_rdz",
                 "yaw", "rotor_speed", "pitch", "torque"]
        available = getattr(interface, "measure_map", {}) or {}
        measures = {}
        for name in names:
            if available and name not in available:
                continue
            try:
                measures[name] = np.asarray(interface.get_measure(name), float)
            except Exception:
                continue
        self.sync(measures, fields=fields, include_platform_yaw=include_platform_yaw)
        return measures

    def get_state(self) -> dict:
        """Snapshot of everything needed to continue the simulation."""
        self._require_init()
        return _copy.deepcopy({
            "x": self.x, "t": self.t, "num_iter": self._num_iter,
            "wind": self._wind, "explicit_wind": self._explicit_wind,
            "wind_prev_vec": self._wind_prev_vec,
            "yaw_cmd_deg": self._yaw_cmd_deg, "pitch_cmd_deg": self._pitch_cmd_deg,
            "torque_cmd": self._torque_cmd, "ai_cmd": self._ai_cmd,
            "applied_pitch_deg": self._applied_pitch_deg, "applied_torque": self._applied_torque,
            "preshut": self._preshut, "controller": self.controller.get_state(),
            "platform_yaw": self._platform_yaw,
        })

    def set_state(self, state: dict):
        self._require_init()
        s = _copy.deepcopy(state)
        self.x, self.t, self._num_iter = s["x"], s["t"], s["num_iter"]
        self._wind, self._explicit_wind = s["wind"], s["explicit_wind"]
        self._wind_prev_vec = s["wind_prev_vec"]
        self._yaw_cmd_deg, self._pitch_cmd_deg = s["yaw_cmd_deg"], s["pitch_cmd_deg"]
        self._torque_cmd, self._ai_cmd = s["torque_cmd"], s["ai_cmd"]
        self._applied_pitch_deg, self._applied_torque = s["applied_pitch_deg"], s["applied_torque"]
        self._preshut = s["preshut"]
        self._platform_yaw = s.get("platform_yaw", np.zeros(self.n))
        self.controller.set_state(s["controller"])
        self._update_outputs()

    def copy(self, logging: bool = False) -> "FOWFSimDyn":
        """Independent copy sharing the (read-only) precomputed parameters."""
        self._require_init()
        new = _copy.copy(self)
        new.params = _copy.copy(self.params)          # own turb_motion flag
        new.controller = _copy.copy(self.controller)
        new.cfg = self.cfg
        new.log = []
        new.logging = logging
        new.set_state(self.get_state())
        return new

    def rollout(self, yaw_schedule, wind_schedule=None, pitch_schedule=None, torque_schedule=None,
                measures=("power", "platform_tdx", "platform_tdy", "wind_speed"),
                substeps: int | None = None, axial_induction_schedule=None) -> dict:
        """Simulate ahead on a copy; the twin itself is not changed.

        Args:
            yaw_schedule: (H, N) yaw commands in deg, one row per control step.
            wind_schedule: optional (H, 2) rows of (speed, FLORIS dir). Default: hold
                the current wind (or follow the wind profile, if one drives the twin).
            pitch_schedule / torque_schedule: optional (H, N) overrides.
            axial_induction_schedule: optional (H, N) axial induction factors
                ("axial_induction" model only; default: hold the current ones).
            measures: names to record.
            substeps: integration steps per control step for this rollout only
                (default: the twin's own). Fewer substeps = cheaper, coarser rollouts.

        Returns:
            dict with ``t`` (H,), ``total_power`` (H,) and each measure as (H, N).
        """
        yaw_schedule = np.atleast_2d(np.asarray(yaw_schedule, float))
        H = yaw_schedule.shape[0]
        sim = self.copy(logging=False)
        if substeps is not None:
            sim._n_sub = max(1, int(substeps))
            sim._dt_int = sim.dt / sim._n_sub
        rec = {name: np.zeros((H, self.n)) for name in measures}
        rec["t"] = np.zeros(H)
        rec["total_power"] = np.zeros(H)
        for k in range(H):
            sim.set_command(yaw=yaw_schedule[k])
            if pitch_schedule is not None:
                sim.set_command(pitch=np.asarray(pitch_schedule)[k])
            if torque_schedule is not None:
                sim.set_command(torque=np.asarray(torque_schedule)[k])
            if axial_induction_schedule is not None:
                sim.set_command(axial_induction=np.asarray(axial_induction_schedule)[k])
            if wind_schedule is not None:
                sim.set_wind(*np.asarray(wind_schedule)[k])
            sim.step()
            for name in measures:
                rec[name][k] = sim._measure(name)
            rec["t"][k] = sim.t
            rec["total_power"][k] = sim.total_power()
        return rec

    # ------------------------------------------------------------------ #
    # One-line run
    # ------------------------------------------------------------------ #
    def run(self, t_end: float | None = None, control_fn=None, wind=None, progress: bool = False):
        """Run from the current time to ``t_end`` (default: ``t_max``) and return the log.

        Args:
            t_end: end time, s.
            control_fn: optional ``control_fn(sim) -> dict`` of commands
                (keys of ``set_command``), called before every step.
            wind: optional IW.dat / .wnd path, WindProfile, callable or (speed, dir).
        """
        if wind is not None:
            self.set_wind_profile(wind)
        if not self._initialised:
            self.init()
        if t_end is None:
            if self.cfg.solver.t_max is None:
                raise ValueError("Give t_end or set solver.t_max")
            t_end = self.cfg.solver.t_max
        n_steps = int(round((t_end - self.t) / self.dt))
        for k in range(n_steps):
            if control_fn is not None:
                cmd = control_fn(self) or {}
                self.set_command(**cmd)
            self.step()
            if progress and (k + 1) % max(1, n_steps // 10) == 0:
                print(f"t = {self.t:8.1f} s  P_farm = {self.total_power() / 1e6:7.3f} MW")
        return self.log
