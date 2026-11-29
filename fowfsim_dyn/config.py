"""Configuration for FOWFSim-Dyn.

Default values reproduce ``MainScript.m`` of the original MATLAB code
(``FOWFSimDyn1/SystemSimulation``), with two agreed changes:

* rotor diameter 125.88 m (same as the FLORIS NREL 5MW turbine file), and
* mooring line length 970 m (same as the DOFO-FOWF FAST.Farm / MoorPy cases).

A configuration can be given as a YAML file, a (nested) dict, or a ``Config``
object. Missing entries fall back to the defaults below.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class FarmConfig:
    # Neutral (installed) positions of the turbines, shape (N, 2) [m], in the
    # user's turbine order. For FAST.Farm cases these are WT_X / WT_Y of the .fstf.
    neutral_positions: list = field(default_factory=lambda: [[5.0, 0.0], [635.0, 0.0], [1265.0, 0.0]])
    # Initial platform displacement relative to the neutral position, shape (N, 2)
    # [m]. None -> zeros. (FAST.Farm cases start with PtfmSurge = 5 m.)
    initial_offsets: list | None = None


@dataclass
class TurbineConfig:
    """Floating wind turbine properties (identical for all turbines, as in MATLAB)."""
    rotor_diameter: float = 125.88       # m (MATLAB: 126)
    mass: float = 1.4e7                  # kg
    rotor_inertia: float = 4.3703e7      # kg m^2, rotor side (MATLAB Turb.MomentInertia)
    gearbox_ratio: float = 97.0          # -, generator torque * ratio = rotor-side torque
    generator_efficiency: float = 1.0    # -, MATLAB uses none (power = rotor speed * rotor-side torque)
    # Platform (OC4 semi-submersible) dimensions
    fl_dist_rel_g: float = 40.87         # fairlead radius from centre of gravity, m
    mid_cyl_dia: float = 6.5
    top_cyl_dia: float = 12.0
    bott_cyl_dia: float = 24.0
    mid_cyl_length: float = 20.0
    top_cyl_length: float = 14.0
    bott_cyl_length: float = 6.0
    # Platform hydrodynamic properties
    mid_cyl_drag_coeff: float = 0.56
    top_cyl_drag_coeff: float = 0.61
    bott_cyl_drag_coeff: float = 0.68
    added_mass_coeff: float = 0.63

    # ---- FAST.Farm-matching extensions (neutral values reproduce MATLAB) ---- #
    cp_scale: float = 1.0                # multiplies the Cp table
    ct_scale: float = 1.0                # multiplies the Ct table
    yaw_power_exp: float = 3.0           # rotor-normal wind |V| cos(g)^(p/3): power ~ cos^p (MATLAB: 3)
    yaw_thrust_exp: float = 0.0          # thrust ~ cos(g)^p (MATLAB: 0, thrust uses |V_rel|^2)
    shaft_tilt_deg: float = 0.0          # rotor shaft tilt (NREL 5MW: 5 deg)
    hub_height: float = 90.0             # m, lever arm for the quasi-static platform pitch
    pitch_stiffness: float | None = None # N m/rad; platform pitch = thrust*hub_height/K (None: no pitch)
    lin_damping_x: float = 0.0           # N s/m, linear platform damping in x (in addition to quirk 5)
    lin_damping_y: float = 0.0           # N s/m, linear platform damping in y
    drag_scale: float = 1.0              # multiplies the quadratic hydrodynamic drag
    added_mass_scale: float = 1.0        # multiplies the added mass
    thrust_direction_factor: float = 1.0 # 1: rotor force along the rotor axis; <1: turned towards the wind
    side_force_coeff: float = 0.0        # one-sided in-plane rotor force / thrust (left of the rotor axis)
    side_force_wake_coeff: float = 0.0   # extra side force / thrust per unit wake deficit (1 - U_inc/U_inf)
    # axial_induction model only: mechanical (aerodynamic) power limit, W. Above it the
    # induction factor is lowered until P = rated_power (region 3). None: no limit (MATLAB).
    # (three_input gets region 3 from the baseline controller instead.)
    rated_power: float | None = None
    # axial_induction model only: largest induction factor (commands are clipped to
    # [0, max_axial_induction]). Set it to the greedy a, so greedy is the maximum power:
    # a larger command cannot give power the turbine does not have. None: no clip (MATLAB).
    max_axial_induction: float | None = None


@dataclass
class MooringConfig:
    cable_net_density: float = 108.63    # kg/m (in water)
    cable_stiff: float = 753.6e6         # N, EA
    seabed_fric_coeff: float = 1.0       # -
    cable_length: float = 970.0          # m (MATLAB: 910)
    cable_dia: float = 0.0766            # m
    ver_dist: float = 186.0              # fairlead height above seabed, m
    anch_dist_rel_g: float = 837.6       # anchor radius from neutral position, m
    anch_angle_rel_x: float = 0.0        # rotation of the anchor pattern, deg
    line_angles_deg: list = field(default_factory=lambda: [60.0, 180.0, 300.0])
    # Lookup table settings (MainScript.m)
    hor_dist_spacing: float = 1.0        # m
    max_fac: float = 1.5                 # table extends to max_fac * sqrt(L^2 - z^2)


@dataclass
class EnvironmentConfig:
    grav_accel: float = 9.81
    air_density: float = 1.225
    water_density: float = 1028.0
    wake_exp_const: float = 0.08              # spatial (diametrical) wake expansion k_x
    ref_wind_speed: float | None = None       # U_ref for k_t = k_x U_ref; None -> wind speed at init()
    gauss_std_slope: float = 0.0250176061678923
    gauss_std_inter: float = 0.396350723166689
    # ---- FAST.Farm-matching extensions (neutral values reproduce MATLAB) ---- #
    lateral_advection: float = 0.0       # 0..1, share of the free-stream crosswind that moves the wake centreline
    init_wake_factor: float = 1.0        # scales the wake velocity deficit right behind the rotor
    # How overlapping wakes combine (root sum of squares in both cases):
    #   "freestream": each deficit relative to the free stream (MATLAB, paper eq. 43-47);
    #   "local": each wake's deficit relative to the inflow of the turbine that made it,
    #            so a waked turbine's wake does not count the upstream deficit twice.
    wake_superposition: str = "freestream"


@dataclass
class SolverConfig:
    model: str = "three_input"           # "three_input" (yaw, pitch, torque) or "axial_induction" (yaw, a)
    dt: float = 1.0                      # internal integration step, s (MATLAB SampleTime)
    dt_ctrl: float = 5.0                 # control interval = one step(), s (ffconnect DT_Low)
    t_max: float | None = None           # optional end time, s -> max_iter
    integrator: str = "rk4"              # "rk4" or "ode3"
    element_length_D: float = 1.0        # wake element length in rotor diameters
    num_mesh_red_elm: int = 4            # extra halving elements at the end of each wake
    central_diff: int = 1                # 1 = central differences, 0 = upwind
    extra_spacing_x_D: float = 7.0       # wake domain beyond the farm, rotor diameters
    turb_motion: bool = True             # False locks all platforms (MATLAB Solver.TurbMotion)
    act_disc_model: str = "Vortex"       # axial_induction mode only: Momentum / Glauert / Vortex
    rotor_mom_model: str = "Jimenez"     # Jimenez or Bastankhah (initial wake velocity)
    lin_damping: float = 1.0e6           # N s/m, see Quirks.linear_damping


@dataclass
class InitialConfig:
    wind_speed: float = 9.0              # m/s
    wind_direction: float = 270.0        # deg, FLORIS convention (270 = flow along +x)
    yaw_deg: float | list = 0.0          # nacelle yaw, deg, positive counter-clockwise
    pitch_deg: float | list = 0.0
    rotor_speed: float | list | None = None   # rad/s; None -> optimal TSR, capped at rated
    axial_induction: float | list = 1.0 / 3.0


@dataclass
class ControllerConfig:
    """NREL 5MW baseline controller (Jonkman et al. 2009; OC3 floating pitch gains)."""
    enabled: bool = True
    corner_freq: float = 1.570796        # rad/s, generator speed low-pass filter
    pc_ki: float = 0.0008965149          # s^0, OC3 detuned integral gain
    pc_kp: float = 0.006275604           # s, OC3 detuned proportional gain
    pc_kk: float = 0.1099965             # rad, gain-scheduling pitch
    pc_max_pit: float = 1.570796         # rad
    pc_min_pit: float = 0.0              # rad
    pc_max_rat: float = 0.1396263        # rad/s
    pc_ref_spd: float = 122.9096         # rad/s (HSS)
    vs_ct_in_sp: float = 70.16224        # rad/s (HSS)
    vs_max_rat: float = 15000.0          # N m/s
    vs_max_tq: float = 47402.91          # N m (HSS)
    vs_rgn2_k: float = 2.332287          # N m/(rad/s)^2 (HSS)
    vs_rgn2_sp: float = 91.21091         # rad/s (HSS)
    vs_rgn3_mp: float = 0.01745329       # rad
    vs_rt_gn_sp: float = 121.6805        # rad/s (HSS)
    vs_rt_pwr: float = 5296610.0         # W (mechanical)
    vs_rt_tq: float = 43093.55           # N m (HSS), rated torque
    vs_sl_pc: float = 10.0               # %
    # DISCON_OC3Hywind (used by the DOFO FAST.Farm cases) holds torque constant in
    # region 3 instead of power, to avoid platform-pitch instability.
    region3_constant_torque: bool = True


@dataclass
class Quirks:
    """Behaviours of the MATLAB code that differ from the paper or look unintended.

    All default to True, i.e. reproduce the MATLAB code. Each one is marked
    ``MATLAB-QUIRK`` in ``model.py``.
    """
    # 1. Upstream wake samples are sliced with the *downstream* turbine's number of points.
    wake_slice_downstream_count: bool = True
    # 2. The `preshut` flag shifts the upstream turbine index by one.
    preshut_index_shift: bool = True
    # 3. Incident wind velocity components of downstream turbines are clipped to >= 0.
    clip_incident_wind: bool = True
    # 4. Free-stream wind acceleration is forced to zero in the wake equations.
    zero_wind_accel: bool = True
    # 5. Extra linear platform damping (-lin_damping * v), not in the paper.
    linear_damping: bool = True
    # 6. Rotor-overlap integral lower bound uses the upstream rotor radius.
    overlap_upstream_radius: bool = True
    # 7. NaN/Inf replaced by zero in wake samples, rotor acceleration and derivatives.
    nan_to_zero: bool = True


@dataclass
class WindConfig:
    # Optional InflowWind file (IW.dat) or uniform wind file (.wnd) that drives
    # the free stream when set_wind() is not called.
    inflow_file: str | None = None


@dataclass
class Config:
    profile: str = "original"             # which parameter profile the values started from
    farm: FarmConfig = field(default_factory=FarmConfig)
    turbine: TurbineConfig = field(default_factory=TurbineConfig)
    mooring: MooringConfig = field(default_factory=MooringConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    initial: InitialConfig = field(default_factory=InitialConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    quirks: Quirks = field(default_factory=Quirks)
    wind: WindConfig = field(default_factory=WindConfig)

    @property
    def num_turbines(self) -> int:
        return len(self.farm.neutral_positions)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_yaml(self, path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def _update_dataclass(obj, values: dict, prefix: str = ""):
    types = {f.name: str(f.type) for f in fields(obj)}
    for key, value in values.items():
        if key not in types:
            raise KeyError(f"Unknown configuration entry '{prefix}{key}'")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value, prefix=f"{prefix}{key}.")
        else:
            if isinstance(value, np.ndarray):
                value = value.tolist()
            # YAML 1.1 reads e.g. "1.2e9" (no exponent sign) as a string
            if isinstance(value, str) and ("float" in types[key] or types[key] == "int"):
                try:
                    value = float(value)
                except ValueError:
                    pass
            setattr(obj, key, value)
    return obj


PROFILE_DIR = Path(__file__).parent / "data" / "profiles"
DEFAULT_PROFILE = "tuned_ti"
PROFILES = ("original", "tuned_ti", "tuned_ai")
PROFILE_ALIASES = {"tuned": "tuned_ti"}          # old name -> current name (deprecated)
PROFILE_MODEL = {"tuned_ti": "three_input", "tuned_ai": "axial_induction"}


def resolve_profile(name: str) -> str:
    """Current profile name (maps the deprecated ``"tuned"`` to ``"tuned_ti"``)."""
    if name in PROFILE_ALIASES:
        new = PROFILE_ALIASES[name]
        warnings.warn(f"Profile '{name}' was renamed to '{new}'", DeprecationWarning, stacklevel=3)
        return new
    return name


def profile_values(name: str) -> dict:
    """Parameter overrides of a named profile (``original`` = the dataclass defaults)."""
    name = PROFILE_ALIASES.get(name, name)
    if name not in PROFILES:
        raise ValueError(f"Unknown profile '{name}', choose from {PROFILES}")
    path = PROFILE_DIR / f"{name}.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    data.pop("provenance", None)
    data.pop("profile", None)
    return data


def load_config(source: Any = None, profile: str | None = None, **overrides) -> Config:
    """Build a ``Config`` from a YAML path, a dict, or an existing ``Config``.

    Values are layered: profile (``"tuned_ti"`` by default, the three-input model
    fitted to FAST.Farm; ``"tuned_ai"``, the axial-induction model fitted to
    FAST.Farm; ``"original"`` reproduces the MATLAB code) < source < overrides. The
    profile can also be given as ``profile:`` inside the YAML / dict. Keyword
    overrides are nested dicts per section, e.g.
    ``load_config("1x3.yaml", solver={"dt": 0.5})``.
    """
    if isinstance(source, Config):
        cfg = copy.deepcopy(source)
        if profile is not None and resolve_profile(profile) != PROFILE_ALIASES.get(cfg.profile, cfg.profile):
            raise ValueError("Cannot change the profile of an existing Config")
        if overrides:
            _update_dataclass(cfg, overrides)
        return cfg

    path = None
    if source is None:
        data = {}
    elif isinstance(source, dict):
        data = copy.deepcopy(source)
    else:
        path = Path(source)
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    name = resolve_profile(profile or data.pop("profile", None) or DEFAULT_PROFILE)
    data.pop("profile", None)

    cfg = Config(profile=name)
    _update_dataclass(cfg, profile_values(name))
    _update_dataclass(cfg, data)
    if path is not None and cfg.wind.inflow_file and not Path(cfg.wind.inflow_file).is_absolute():
        # Resolve a relative inflow file against the YAML location
        cfg.wind.inflow_file = str((path.parent / cfg.wind.inflow_file).resolve())
    if overrides:
        _update_dataclass(cfg, overrides)
    _check_profile_model(cfg)
    return cfg


def _check_profile_model(cfg: Config) -> None:
    """Warn when a tuned profile is used with the model it was not fitted for."""
    fitted = PROFILE_MODEL.get(cfg.profile)
    if fitted is not None and cfg.solver.model != fitted:
        better = next((p for p, m in PROFILE_MODEL.items() if m == cfg.solver.model), None)
        hint = f"; use profile '{better}' instead" if better else ""
        warnings.warn(f"Profile '{cfg.profile}' was fitted for solver.model='{fitted}', "
                      f"not '{cfg.solver.model}'{hint}", UserWarning, stacklevel=3)
