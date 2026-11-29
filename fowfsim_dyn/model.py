"""FOWFSim-Dyn state-space model: a faithful port of the MATLAB ``StateDerivVec``.

The original code is the MATLAB Function block inside
``Simulink_StateDerivVec.slx`` (FOWFSimDyn1). Line numbers in the comments
refer to that function. Places where the MATLAB code differs from the paper or
looks unintended are tagged ``MATLAB-QUIRK`` and switchable through
``config.Quirks``.

Everything here is in *internal* turbine order (sorted upstream -> downstream)
and MATLAB units (rad, rotor-side N m, W).

State vector layout (length 4N + 4P + N, P = total number of wake points)::

    x = [ r_1x, r_1y, ..., r_Nx, r_Ny,        platform positions (global frame)
          v_1x, v_1y, ..., v_Nx, v_Ny,        platform velocities
          y, u, v, D for every wake point,    wake states (turbine-1 points first)
          omega_1, ..., omega_N ]             rotor speeds (rad/s, rotor side)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Config
from .mesh import upstream_order, wake_point_positions
from .mooring import MooringTable, build_from_config
from .spline import FixedKnotSpline

DATA_DIR = Path(__file__).parent / "data"


# --------------------------------------------------------------------------- #
# Aerodynamic tables (paraVal.mat, NREL 5MW)
# --------------------------------------------------------------------------- #
@dataclass
class AeroTable:
    """Cp(lambda, beta) and Ct(lambda, beta) on a regular grid, linear interpolation.

    Matches MATLAB ``interp2(Beta, Lambda, Cp, beta, lambda)`` (linear, NaN outside).
    """
    tsr: np.ndarray
    pitch_deg: np.ndarray
    cp: np.ndarray            # shape (n_tsr, n_pitch)
    ct: np.ndarray

    @classmethod
    def load_default(cls) -> "AeroTable":
        d = np.load(DATA_DIR / "aero_5mw.npz")
        return cls(d["tsr"], d["pitch_deg"], d["cp"], d["ct"])

    def _bilinear(self, table, tsr, pitch):
        x, y = self.tsr, self.pitch_deg
        if not (np.isfinite(tsr) and np.isfinite(pitch)) or tsr < x[0] or tsr > x[-1] \
                or pitch < y[0] or pitch > y[-1]:
            return np.nan
        i = min(int(np.searchsorted(x, tsr, side="right")) - 1, len(x) - 2)
        j = min(int(np.searchsorted(y, pitch, side="right")) - 1, len(y) - 2)
        tx = (tsr - x[i]) / (x[i + 1] - x[i])
        ty = (pitch - y[j]) / (y[j + 1] - y[j])
        return ((1 - tx) * (1 - ty) * table[i, j] + tx * (1 - ty) * table[i + 1, j]
                + (1 - tx) * ty * table[i, j + 1] + tx * ty * table[i + 1, j + 1])

    def cp_ct(self, tsr, pitch_deg):
        return self._bilinear(self.cp, tsr, pitch_deg), self._bilinear(self.ct, tsr, pitch_deg)

    def optimal_tsr(self, pitch_deg=0.0):
        cps = [self._bilinear(self.cp, t, pitch_deg) for t in self.tsr]
        return float(self.tsr[int(np.nanargmax(cps))])


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class ModelParams:
    """Precomputed constants, in internal (upstream-first) turbine order."""
    cfg: Config
    order: np.ndarray                 # internal index k -> user index order[k]
    n: int
    neutral: np.ndarray               # (N, 2)
    rotor_dia: np.ndarray             # (N,)
    rotor_area: np.ndarray
    total_mass: np.ndarray            # mass + added mass
    eff_drag: np.ndarray              # 0.5 rho_w sum(Cd A)
    inertia: np.ndarray
    fl_rel_g: np.ndarray              # (N, 3, 2) fairlead positions relative to CoG
    anchors: np.ndarray               # (N, 3, 2) anchor positions
    wake_x: list                      # per turbine, (Np_i,) downstream point positions
    num_points: np.ndarray            # (N,)
    wake_start: np.ndarray            # (N,) first wake-point index of each turbine
    total_points: int
    mooring: MooringTable
    aero: AeroTable
    wake_exp_rate: float              # k_t = k_x U_ref
    air_density: float
    gauss_slope: float
    gauss_inter: float
    turb_motion: float
    lin_damping: float
    model: str
    act_disc_model: str
    rotor_mom_model: str
    central_diff: int
    quirks: object = field(repr=False, default=None)
    # FAST.Farm-matching extensions (neutral values reproduce MATLAB)
    cp_scale: float = 1.0
    ct_scale: float = 1.0
    yaw_power_exp: float = 3.0
    yaw_thrust_exp: float = 0.0
    tilt: float = 0.0                    # rad
    hub_height: float = 90.0
    pitch_stiffness: float | None = None
    lin_damping_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    lateral_advection: float = 0.0
    init_wake_factor: float = 1.0
    wake_superposition: str = "freestream"
    thrust_direction_factor: float = 1.0
    side_force_coeff: float = 0.0
    side_force_wake_coeff: float = 0.0
    rated_power: float | None = None     # W, axial_induction model only (None: no cap)
    max_axial_induction: float | None = None   # axial_induction model only (None: no clip)
    _splines: dict = field(default_factory=dict, repr=False)

    def spline(self, up: int, ns: int) -> FixedKnotSpline:
        """Spline over [0, wake_x[up][:ns]] (cached; the knots never change)."""
        key = (up, ns)
        s = self._splines.get(key)
        if s is None:
            s = FixedKnotSpline(np.concatenate([[0.0], self.wake_x[up][:ns]]))
            self._splines[key] = s
        return s

    @property
    def state_size(self) -> int:
        return 4 * self.n + 4 * self.total_points + self.n

    # ---- state slicing ------------------------------------------------- #
    def split(self, x):
        n, p = self.n, self.total_points
        pos = x[0:2 * n].reshape(n, 2)
        vel = x[2 * n:4 * n].reshape(n, 2)
        wake = x[4 * n:4 * n + 4 * p].reshape(p, 4)
        omega = x[4 * n + 4 * p:4 * n + 4 * p + n]
        return pos, vel, wake, omega

    def join(self, pos, vel, wake, omega):
        return np.concatenate([np.ravel(pos), np.ravel(vel), np.ravel(wake), np.ravel(omega)])

    def wake_of(self, wake, k):
        s = self.wake_start[k]
        return wake[s:s + self.num_points[k]]


def build_params(cfg: Config, ref_wind_speed: float) -> ModelParams:
    t, m, env, sol = cfg.turbine, cfg.mooring, cfg.environment, cfg.solver
    neutral_user = np.asarray(cfg.farm.neutral_positions, float).reshape(-1, 2)
    order = upstream_order(neutral_user)
    neutral = neutral_user[order]
    n = len(neutral)

    D = t.rotor_diameter
    rho_w = env.water_density
    eff_drag = 0.5 * rho_w * (t.mid_cyl_drag_coeff * t.mid_cyl_dia * t.mid_cyl_length
                              + 3 * t.top_cyl_drag_coeff * t.top_cyl_dia * t.top_cyl_length
                              + 3 * t.bott_cyl_drag_coeff * t.bott_cyl_dia * t.bott_cyl_length)
    added_mass = np.pi / 4 * t.added_mass_coeff * rho_w * (
        t.mid_cyl_length * t.mid_cyl_dia ** 2 + 3 * t.top_cyl_length * t.top_cyl_dia ** 2
        + 3 * t.bott_cyl_length * t.bott_cyl_dia ** 2)

    # Fairleads and anchors (MainScript.m; wind-direction rotation Farm.AngleRelX = 0)
    ca, sa = np.cos(np.radians(m.anch_angle_rel_x)), np.sin(np.radians(m.anch_angle_rel_x))
    rot = np.array([[ca, -sa], [sa, ca]])
    dirs = np.array([rot @ [np.cos(np.radians(a)), np.sin(np.radians(a))] for a in m.line_angles_deg])
    fl = np.broadcast_to(t.fl_dist_rel_g * dirs, (n, len(dirs), 2)).copy()
    anchors = m.anch_dist_rel_g * dirs[None, :, :] + neutral[:, None, :]

    wake_x = wake_point_positions(neutral, D, sol.element_length_D * D, sol.num_mesh_red_elm,
                                  sol.extra_spacing_x_D * D)
    num_points = np.array([len(w) for w in wake_x])
    wake_start = np.concatenate([[0], np.cumsum(num_points)[:-1]])

    return ModelParams(
        cfg=cfg, order=order, n=n, neutral=neutral,
        rotor_dia=np.full(n, D), rotor_area=np.full(n, np.pi / 4 * D ** 2),
        total_mass=np.full(n, t.mass + t.added_mass_scale * added_mass),
        eff_drag=np.full(n, t.drag_scale * eff_drag),
        inertia=np.full(n, t.rotor_inertia),
        fl_rel_g=fl, anchors=anchors,
        wake_x=wake_x, num_points=num_points, wake_start=wake_start,
        total_points=int(num_points.sum()),
        mooring=build_from_config(m, env.grav_accel),
        aero=AeroTable.load_default(),
        wake_exp_rate=env.wake_exp_const * ref_wind_speed,
        air_density=env.air_density,
        gauss_slope=env.gauss_std_slope, gauss_inter=env.gauss_std_inter,
        turb_motion=1.0 if sol.turb_motion else 0.0,
        lin_damping=sol.lin_damping,
        model=sol.model, act_disc_model=sol.act_disc_model, rotor_mom_model=sol.rotor_mom_model,
        central_diff=int(sol.central_diff), quirks=cfg.quirks,
        cp_scale=t.cp_scale, ct_scale=t.ct_scale,
        yaw_power_exp=t.yaw_power_exp, yaw_thrust_exp=t.yaw_thrust_exp,
        tilt=np.radians(t.shaft_tilt_deg), hub_height=t.hub_height,
        pitch_stiffness=t.pitch_stiffness,
        lin_damping_xy=np.array([t.lin_damping_x, t.lin_damping_y], float),
        lateral_advection=env.lateral_advection, init_wake_factor=env.init_wake_factor,
        wake_superposition=env.wake_superposition,
        thrust_direction_factor=t.thrust_direction_factor,
        side_force_coeff=t.side_force_coeff, side_force_wake_coeff=t.side_force_wake_coeff,
        rated_power=t.rated_power, max_axial_induction=t.max_axial_induction,
    )


# --------------------------------------------------------------------------- #
# Inputs / initial state
# --------------------------------------------------------------------------- #
@dataclass
class Inputs:
    """Turbine inputs in internal order (held constant over one integration step)."""
    yaw: np.ndarray                 # rad, nacelle yaw, counter-clockwise from +x
    pitch_deg: np.ndarray           # deg, collective blade pitch
    torque: np.ndarray              # N m, generator torque referred to the rotor side
    axial_induction: np.ndarray     # -, axial_induction model only
    platform_yaw: np.ndarray | None = None   # rad, rotates the fairleads (None: no platform yaw)

    def copy(self) -> "Inputs":
        return Inputs(self.yaw.copy(), self.pitch_deg.copy(), self.torque.copy(),
                      self.axial_induction.copy(),
                      None if self.platform_yaw is None else self.platform_yaw.copy())


def initial_state(params: ModelParams, wind_vel, positions, omega) -> np.ndarray:
    """Initial conditions of MainScript.m (paper eqs. 35-37) with zero platform velocity."""
    wind_vel = np.asarray(wind_vel, float)
    pos = np.asarray(positions, float).reshape(params.n, 2)
    vel = np.zeros((params.n, 2))
    wake = np.zeros((params.total_points, 4))
    for k in range(params.n):
        xw = params.wake_x[k]
        s = params.wake_start[k]
        wake[s:s + len(xw), 0] = wind_vel[1] / wind_vel[0] * xw
        wake[s:s + len(xw), 1:3] = wind_vel - vel[k]
        wake[s:s + len(xw), 3] = (params.rotor_dia[k]
                                  + params.wake_exp_rate / np.linalg.norm(wind_vel) * xw)
    return params.join(pos, vel, wake, np.asarray(omega, float))


# --------------------------------------------------------------------------- #
# State derivative
# --------------------------------------------------------------------------- #
def angle_overlap(center_dist, wake_rad, turb_rad):
    """``AngleOLFunc.m``: arc angle of the circle of radius ``wake_rad`` (centred on
    the wake) that lies inside a rotor of radius ``turb_rad`` at ``center_dist``."""
    r = np.asarray(wake_rad, float)
    out = np.zeros_like(r)
    inside = center_dist <= np.abs(r - turb_rad) + 0.001
    out[inside & (r <= turb_rad)] = 2 * np.pi
    partial = (~inside) & (center_dist > np.abs(r - turb_rad)) & (center_dist < r + turb_rad)
    if np.any(partial):
        rp = r[partial]
        arg = (rp ** 2 - turb_rad ** 2 + center_dist ** 2) / (2 * rp * center_dist)
        out[partial] = 2 * np.arccos(np.clip(arg, -1.0, 1.0))
    return out


def _nan_to_zero(a):
    a = np.array(a, dtype=float, copy=True)
    a[~np.isfinite(a)] = 0.0
    return a


@dataclass
class Outputs:
    """Algebraic outputs of one derivative evaluation (internal order)."""
    power: np.ndarray               # W (zero when shut down)
    cp: np.ndarray
    ct: np.ndarray
    rotor_accel: np.ndarray         # rad/s^2
    tsr: np.ndarray
    incident_wind: np.ndarray       # (N, 2) wind incident on the rotor, global frame
    rel_wind: np.ndarray            # (N, 2) relative to the moving platform
    thrust: np.ndarray              # (N, 2) N
    mooring_force: np.ndarray       # (N, 2) N
    shutdown: np.ndarray            # (N,) bool, incident U < 3 m/s
    init_wake_vel: np.ndarray       # (N, 2) wake velocity just behind the rotor
    hub_wind_speed: np.ndarray      # (N,) wind speed at the hub point (Gaussian wake profile)
    platform_pitch: np.ndarray      # (N,) rad, quasi-static platform pitch (0 if not modelled)
    side_force: np.ndarray          # (N, 2) N, one-sided rotor side force (0 if not modelled)
    axial_induction: np.ndarray     # (N,) effective a after the rated-power cap (NaN in three_input)


def evaluate(x, u: Inputs, wind_vel, params: ModelParams, preshut=None, wind_accel=None):
    """Return ``(xdot, outputs)`` for state ``x`` (port of ``StateDerivVec``).

    ``preshut`` is the shutdown flag of the previous sample (Simulink Delay1).
    """
    with np.errstate(all="ignore"):
        return _evaluate(x, u, wind_vel, params, preshut, wind_accel)


def _evaluate(x, u, wind_vel, params, preshut, wind_accel):
    q = params.quirks
    n = params.n
    pos, vel, wake, omega = params.split(x)
    v_inf = np.asarray(wind_vel, float)
    # MATLAB-QUIRK 4 (line 73): Global.FreeStreamWindAccel = [0 0]'
    v_inf_dot = np.zeros(2) if (q.zero_wind_accel or wind_accel is None) else np.asarray(wind_accel, float)
    preshut = np.zeros(n, bool) if preshut is None else np.asarray(preshut, bool)
    speed_inf = np.linalg.norm(v_inf)
    n_inf = v_inf / speed_inf

    pos_dot = np.zeros((n, 2))
    vel_dot = np.zeros((n, 2))
    wake_dot = np.zeros_like(wake)
    omega_dot = np.zeros(n)

    out = Outputs(power=np.zeros(n), cp=np.zeros(n), ct=np.zeros(n), rotor_accel=np.zeros(n),
                  tsr=np.zeros(n), incident_wind=np.zeros((n, 2)), rel_wind=np.zeros((n, 2)),
                  thrust=np.zeros((n, 2)), mooring_force=np.zeros((n, 2)),
                  shutdown=np.zeros(n, bool), init_wake_vel=np.zeros((n, 2)),
                  hub_wind_speed=np.zeros(n), platform_pitch=np.zeros(n), side_force=np.zeros((n, 2)),
                  axial_induction=np.full(n, np.nan))

    for k in range(n):
        D_k = params.rotor_dia[k]
        A_k = params.rotor_area[k]

        # ---- Incident wind velocity (lines 83-155, paper eqs. 43-49) ---------- #
        hub_deficit_sq = 0.0
        if k == 0:
            v_inc = v_inf.copy()
        else:
            eff_vel_deficit = 0.0
            for up in range(k):
                # MATLAB-QUIRK 2 (lines 89-93): index shift when the turbine in front is shut down
                if q.preshut_index_shift and preshut[k - 1] and up > 0:
                    up1 = up - 1
                else:
                    up1 = up
                dx = pos[k, 0] - pos[up1, 0]
                if dx < 0:
                    continue
                # MATLAB-QUIRK 1 (lines 97-101): slice the upstream wake with turbine k's point count
                ns = params.num_points[k] if q.wake_slice_downstream_count else params.num_points[up1]
                w_up = params.wake_of(wake, up1)[:ns]
                data = np.empty((ns + 1, 4))
                data[0] = (0.0, out.init_wake_vel[up1, 0], out.init_wake_vel[up1, 1],
                           params.rotor_dia[up1])
                data[1:] = w_up
                if q.nan_to_zero:  # MATLAB-QUIRK 7 (lines 103-113)
                    data[:, 1:3] = _nan_to_zero(data[:, 1:3])
                # not-a-knot cubic spline (MATLAB interp1 'spline'), precomputed knots
                spl = params.spline(up1, ns)(dx, data)
                wake_pos_y = pos[up1, 1] + spl[0]
                wake_vel = vel[up1] + spl[1:3]
                wake_dia = spl[3]
                offset = abs(wake_pos_y - pos[k, 1])
                b = D_k * (params.gauss_slope * dx / D_k + params.gauss_inter)
                if params.wake_superposition == "local":
                    # deficit relative to the inflow of the wake-generating turbine
                    base = np.linalg.norm(out.incident_wind[up1]) * n_inf
                    amp = 0.5 * ((wake_dia / 2) / b) ** 2 * (base - wake_vel)
                    if amp @ n_inf < 0.0:
                        amp = np.zeros(2)
                else:
                    amp = 0.5 * ((wake_dia / 2) / b) ** 2 * (v_inf - wake_vel)
                # deficit at the hub point (for comparison with a hub-height wind measurement)
                hub_deficit_sq += (amp @ n_inf * np.exp(-(offset ** 2) / (2 * b ** 2))) ** 2
                if offset >= D_k / 2 + wake_dia / 2:
                    eff_vel = v_inf
                else:
                    # MATLAB-QUIRK 6 (line 131): lower bound uses the upstream rotor radius
                    r_low_rad = params.rotor_dia[up1] / 2 if q.overlap_upstream_radius else D_k / 2
                    r = np.linspace(max(offset - r_low_rad, 0.0), offset + D_k / 2, 10)
                    ang = angle_overlap(offset, r, D_k / 2)
                    gauss = np.exp(-(r ** 2) / (2 * b ** 2))
                    eff_vel = np.array([
                        np.trapezoid(r * ang * (v_inf[0] - amp[0] * gauss), r) / A_k,
                        np.trapezoid(r * ang * (v_inf[1] - amp[1] * gauss), r) / A_k,
                    ])
                eff_vel_deficit += (speed_inf - eff_vel @ n_inf) ** 2
            v_inc = (speed_inf - np.sqrt(eff_vel_deficit)) * n_inf
            # MATLAB-QUIRK 3 (lines 146-151): clip incident wind components to >= 0
            if q.clip_incident_wind:
                v_inc = np.maximum(v_inc, 0.0)

        out.hub_wind_speed[k] = speed_inf - np.sqrt(hub_deficit_sq)

        # ---- Rotor aerodynamics (lines 158-197) ------------------------------- #
        v_rel = v_inc - vel[k]
        rel_wind_angle = np.arctan(v_rel[1] / v_rel[0])
        rel_yaw = u.yaw[k] - rel_wind_angle
        v_rel_norm = np.linalg.norm(v_rel)
        cos_yaw = np.cos(rel_yaw)
        # Effective rotor tilt = shaft tilt + quasi-static platform pitch, where the
        # platform pitch follows from the thrust evaluated without the pitch itself.
        tilt = params.tilt

        if params.model == "three_input":
            # MATLAB: v_normal = |V_rel| cos(gamma). Extension: cos^(p/3) yaw loss and tilt.
            yaw_factor = cos_yaw if params.yaw_power_exp == 3.0 else \
                np.sign(cos_yaw) * np.abs(cos_yaw) ** (params.yaw_power_exp / 3.0)
            v_normal_yaw = v_rel_norm * yaw_factor
            tsr0 = omega[k] * D_k / 2 / (v_normal_yaw * np.cos(tilt))
            cp0, ct0 = params.aero.cp_ct(tsr0, u.pitch_deg[k])
            if params.pitch_stiffness:
                thrust0 = (0.5 * params.ct_scale * ct0 * params.air_density * A_k * v_rel_norm ** 2
                           * np.abs(cos_yaw) ** params.yaw_thrust_exp)
                out.platform_pitch[k] = thrust0 * params.hub_height / params.pitch_stiffness
                tilt = params.tilt + out.platform_pitch[k]
            v_normal = v_normal_yaw * np.cos(tilt)
            tsr = omega[k] * D_k / 2 / v_normal
            if tilt == params.tilt:
                cp, ct = cp0, ct0
            else:
                cp, ct = params.aero.cp_ct(tsr, u.pitch_deg[k])
            cp, ct = params.cp_scale * cp, params.ct_scale * ct
            aero_torque = 0.5 * params.air_density * A_k * v_normal ** 3 * cp / omega[k]
            rotor_acc = (aero_torque - u.torque[k]) / params.inertia[k]
            if not np.isfinite(rotor_acc):   # line 174
                rotor_acc = 0.0
            omega_dot[k] = rotor_acc
            out.tsr[k] = tsr
        elif params.model == "axial_induction":
            a = 0.0 if v_inc[0] <= 3 else u.axial_induction[k]
            if params.max_axial_induction is not None:   # greedy a = maximum power
                a = min(max(a, 0.0), params.max_axial_induction)
            cp, ct = _actuator_disc(params.act_disc_model, a, rel_yaw)
            # Extensions (neutral values reproduce MATLAB). The actuator disc already
            # carries the yaw dependence, so yaw_power_exp / yaw_thrust_exp are not used.
            cp, ct = params.cp_scale * cp, params.ct_scale * ct
            if params.pitch_stiffness:
                thrust0 = 0.5 * ct * params.air_density * A_k * v_rel_norm ** 2   # as three_input
                out.platform_pitch[k] = thrust0 * params.hub_height / params.pitch_stiffness
                tilt = params.tilt + out.platform_pitch[k]
            # Region 3 (rated-power cap): run at the largest a <= a_cmd that gives rated
            # power ("pitch to feather" for an actuator disc), so Cp, Ct, thrust, platform
            # pitch and the wake deficit all drop together.
            a_eff = a
            if params.rated_power is not None and a > 0.0 and params.cp_scale > 0.0:
                p_norm = 0.5 * params.air_density * A_k * v_rel_norm ** 3 * np.cos(tilt) ** 3
                if cp * p_norm > params.rated_power:
                    a_eff = _rated_induction(params.act_disc_model, a, rel_yaw,
                                             params.rated_power / (params.cp_scale * p_norm))
                    cp, ct = _actuator_disc(params.act_disc_model, a_eff, rel_yaw)
                    cp, ct = params.cp_scale * cp, params.ct_scale * ct
                    if params.pitch_stiffness:   # one fixed-point pass with the smaller thrust
                        thrust0 = 0.5 * ct * params.air_density * A_k * v_rel_norm ** 2
                        out.platform_pitch[k] = thrust0 * params.hub_height / params.pitch_stiffness
                        tilt = params.tilt + out.platform_pitch[k]
            out.axial_induction[k] = a_eff
            rotor_acc = 0.0
        else:
            raise ValueError(f"Unknown model '{params.model}'")

        rotor_normal = np.array([np.cos(u.yaw[k]), np.sin(u.yaw[k])])
        thrust_mag = 0.5 * ct * params.air_density * A_k * v_rel_norm ** 2
        if params.yaw_thrust_exp != 0.0 and params.model == "three_input":
            thrust_mag *= np.abs(cos_yaw) ** params.yaw_thrust_exp
        if tilt != 0.0:
            thrust_mag *= np.cos(tilt) ** 2
        if params.thrust_direction_factor != 1.0:
            # net rotor force between the rotor axis (factor 1) and the relative wind (0)
            ang = rel_wind_angle + params.thrust_direction_factor * (u.yaw[k] - rel_wind_angle)
            thrust = thrust_mag * np.array([np.cos(ang), np.sin(ang)])
        else:
            thrust = thrust_mag * rotor_normal
        side = np.zeros(2)
        if params.side_force_coeff != 0.0 or params.side_force_wake_coeff != 0.0:
            # one-sided in-plane rotor force (set by the rotation sense), to the left of the
            # rotor axis; grows with the wake deficit at the rotor
            deficit = max(0.0, 1.0 - np.linalg.norm(v_inc) / speed_inf)
            c_side = params.side_force_coeff + params.side_force_wake_coeff * deficit
            side = c_side * thrust_mag * np.array([-rotor_normal[1], rotor_normal[0]])
        out.side_force[k] = side

        # ---- Platform forces (lines 207-229, paper eqs. 20-30) ---------------- #
        drag = -params.eff_drag[k] * np.linalg.norm(vel[k]) * vel[k]
        # MATLAB-QUIRK 5 (line 209): extra linear damping, not in the paper
        lin_damp = -params.lin_damping * vel[k] if q.linear_damping else np.zeros(2)
        lin_damp = lin_damp - params.lin_damping_xy * vel[k]
        fl = params.fl_rel_g[k]
        if u.platform_yaw is not None and u.platform_yaw[k] != 0.0:
            c_, s_ = np.cos(u.platform_yaw[k]), np.sin(u.platform_yaw[k])
            fl = fl @ np.array([[c_, s_], [-s_, c_]])      # rotate fairleads counter-clockwise
        fl_rel_anch = pos[k][None, :] + fl - params.anchors[k]
        dist = np.linalg.norm(fl_rel_anch, axis=1)
        hor_force = params.mooring.horizontal_force(dist)
        moor = -(hor_force[:, None] * fl_rel_anch / dist[:, None]).sum(axis=0)
        force = thrust + side + moor + drag + lin_damp
        accel = params.turb_motion * force / params.total_mass[k]

        # ---- Power (lines 233-260) -------------------------------------------- #
        if params.model == "three_input":
            # MATLAB: rotor speed * rotor-side generator torque, no efficiency
            power = 0.0 if preshut[k] else omega[k] * u.torque[k]
        else:
            power = 0.5 * cp * params.air_density * A_k * v_rel_norm ** 3
            if tilt != 0.0:     # rotor-normal wind |V_rel| cos(tilt), as in three_input
                power *= np.cos(tilt) ** 3
            if params.rated_power is not None:   # the pitch update moves it by < 0.1 %
                power = min(power, params.rated_power)
            # (lines 245-259 recompute Cp/Ct with identical formulas; no effect)

        # ---- Wake boundary condition (lines 264-278, paper eqs. 41-42) -------- #
        if params.rotor_mom_model == "Jimenez":
            init_mag = v_rel_norm * np.sqrt(abs(1 - ct))
            init_ang = -(np.cos(rel_yaw) ** 2) * np.sin(rel_yaw) * ct / 2
        elif params.rotor_mom_model == "Bastankhah":
            init_mag = v_rel_norm * np.sqrt(1 - ct)
            init_ang = -0.3 * rel_yaw / np.cos(rel_yaw) * (1 - np.sqrt(1 - ct * np.cos(rel_yaw)))
        else:
            raise ValueError(f"Unknown rotor momentum model '{params.rotor_mom_model}'")
        if params.init_wake_factor != 1.0:
            init_mag = v_rel_norm - params.init_wake_factor * (v_rel_norm - init_mag)
        init_wake_vel = init_mag * np.array([np.cos(init_ang + rel_wind_angle),
                                             np.sin(init_ang + rel_wind_angle)])
        out.init_wake_vel[k] = init_wake_vel

        # ---- Wake propagation (lines 282-298, paper eqs. 32-34) --------------- #
        w = params.wake_of(wake, k)
        xw = params.wake_x[k]
        np_k = len(xw)
        c = params.central_diff
        prop_vel = v_inf[0] - vel[k, 0]
        k_t = params.wake_exp_rate
        y_w, vw, d_w = w[:, 0], w[:, 1:3], w[:, 3]
        recov = ((1 / (np.pi / 4 * d_w ** 2)) * (np.pi / 2 * d_w * k_t))[:, None] \
            * (v_inf[None, :] - (vel[k][None, :] + vw))

        # Values "behind" each point; the first point uses the rotor boundary
        # condition at x_hat = 0 (y = 0, v = v_init, D = rotor diameter).
        x_b = np.concatenate([[0.0], xw[:-1]])
        y_b = np.concatenate([[0.0], y_w[:-1]])
        vw_b = np.vstack([init_wake_vel[None, :], vw[:-1]])
        d_b = np.concatenate([[D_k], d_w[:-1]])
        # Point "ahead": p + central_diff, except the last point (backward difference)
        fwd = np.arange(np_k) + c
        fwd[-1] = np_k - 1
        dxs = xw[fwd] - x_b
        dy_dx = (y_w[fwd] - y_b) / dxs
        dv_dx = (vw[fwd] - vw_b) / dxs[:, None]
        dd_dx = (d_w[fwd] - d_b) / dxs

        wake_dot_k = np.empty((np_k, 4))
        # centreline transport velocity: wake crosswind (paper eq. 33), optionally
        # blended with the free-stream crosswind seen from the moving turbine
        lat_vel = vw[:, 1]
        if params.lateral_advection != 0.0:
            a_lat = params.lateral_advection
            lat_vel = (1.0 - a_lat) * vw[:, 1] + a_lat * (v_inf[1] - vel[k, 1])
        wake_dot_k[:, 0] = lat_vel - prop_vel * dy_dx
        wake_dot_k[:, 1:3] = v_inf_dot[None, :] - accel[None, :] - prop_vel * dv_dx + recov
        wake_dot_k[:, 3] = k_t - prop_vel * dd_dx
        s = params.wake_start[k]
        wake_dot[s:s + np_k] = wake_dot_k

        pos_dot[k] = vel[k]
        vel_dot[k] = accel

        out.power[k] = power
        out.cp[k] = cp
        out.ct[k] = ct
        out.rotor_accel[k] = rotor_acc
        out.incident_wind[k] = v_inc
        out.rel_wind[k] = v_rel
        out.thrust[k] = thrust
        out.mooring_force[k] = moor

    xdot = params.join(pos_dot, vel_dot, wake_dot, omega_dot)
    if q.nan_to_zero:   # MATLAB-QUIRK 7 (lines 315-319)
        xdot = _nan_to_zero(xdot)

    # Outputs (lines 322-337): shut down when incident U < 3 m/s
    out.shutdown = out.incident_wind[:, 0] < 3.0
    out.power = np.where(out.shutdown, 0.0, out.power)
    return xdot, out


def _actuator_disc(model, a, rel_yaw):
    """Ct and Cp of a yawed actuator disc (lines 184-196)."""
    if model == "Momentum":
        ct = 4 * a * (np.cos(rel_yaw) - a)
        cp = 4 * a * (np.cos(rel_yaw) - a) ** 2
    elif model == "Glauert":
        root = np.sqrt(1 - a * (2 * np.cos(rel_yaw) - a))
        ct = 4 * a * root
        cp = 4 * a * (np.cos(rel_yaw) - a) * root
    elif model == "Vortex":
        chi = (0.6 * a + 1) * rel_yaw
        common = np.cos(rel_yaw) + np.tan(chi / 2) * np.sin(rel_yaw) - a / np.cos(chi / 2) ** 2
        ct = 4 * a * common
        cp = 4 * a * (np.cos(rel_yaw) - a) * common
    else:
        raise ValueError(f"Selected actuator disc model '{model}' does not exist")
    return cp, ct


def _rated_induction(model, a_cmd, rel_yaw, cp_max, n_grid=64, n_bisect=30):
    """Smallest a in [0, a_cmd] with actuator-disc Cp(a, yaw) = ``cp_max`` (``a_cmd`` if
    Cp(a_cmd) <= cp_max). A grid finds the first crossing, so the root is the lower one
    even when a_cmd lies past the Cp peak; bisection refines it from below (Cp <= cp_max)."""
    a = np.linspace(0.0, a_cmd, n_grid)
    above = np.nonzero(_actuator_disc(model, a, rel_yaw)[0] > cp_max)[0]
    if len(above) == 0:
        return a_cmd
    j = max(int(above[0]), 1)
    lo, hi = a[j - 1], a[j]
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if _actuator_disc(model, mid, rel_yaw)[0] > cp_max:
            hi = mid
        else:
            lo = mid
    return lo
