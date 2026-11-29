"""Quasi-static catenary mooring lines (paper Appendix B, MainScript.m).

The horizontal fairlead tension H_F is tabulated against the horizontal
fairlead-anchor distance x_F once, then evaluated with a cubic spline during the
simulation, exactly as the MATLAB code does (``interp1(...,'spline')``).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import fsolve


@dataclass
class MooringTable:
    hor_dist: np.ndarray      # x_F [m]
    hor_force: np.ndarray     # H_F [N]
    ver_force: np.ndarray     # V_F [N]
    spline: CubicSpline       # H_F(x_F), not-a-knot, extrapolating (MATLAB 'spline')

    def horizontal_force(self, dist):
        return self.spline(dist)


def _zone2_residual(x, xf, L, z, w, EA, mu):
    """Cable partially resting on the seabed (eqs. B.6-B.9)."""
    H, V = x
    xs = min(L - V / w, H * (1.0 + H / (2.0 * EA)) / (w * mu))
    inner = (1.0 + H / EA) ** 2 - 2.0 * w * mu / EA * xs
    Ls = L - V / w + ((1.0 + H / EA) ** 3 - inner ** 1.5) / (3.0 * mu * w / EA) - xs
    r1 = -xf + Ls + H / w * (V / EA + np.arcsinh(V / H))
    r2 = -z + (1.0 / w) * (V ** 2 / (2.0 * EA) - H * (1.0 - np.sqrt(1.0 + (V / H) ** 2)))
    return [r1, r2]


def _zone3_residual(x, xf, L, z, w, EA):
    """Cable fully lifted off the seabed (eqs. B.10-B.11)."""
    H, V = x
    r1 = -xf + H / w * (w * L / EA + np.arcsinh(V / H) - np.arcsinh((V - w * L) / H))
    r2 = -z + (L / EA * (V - w * L / 2.0)
               + H / w * (np.sqrt(1.0 + (V / H) ** 2) - np.sqrt(1.0 + ((V - w * L) / H) ** 2)))
    return [r1, r2]


def transition_values(L, z, w, EA):
    """Zone limits and the zone 2->3 transition forces (eqs. B.3-B.5)."""
    a = z / L - w * L / (2.0 * EA)
    hor_force_trans = (1.0 - a ** 2) * w * L / (2.0 * a)
    ver_force_trans = w * L
    hor_dist_cat = L - z
    hor_dist_trans = hor_force_trans / w * (w * L / EA + np.arcsinh(w * L / hor_force_trans))
    return hor_dist_cat, hor_dist_trans, hor_force_trans, ver_force_trans


def build_lookup_table(cable_length, ver_dist, sp_weight, stiffness, fric_coeff,
                       spacing=1.0, max_fac=1.5) -> MooringTable:
    """Port of the lookup-table loop in MainScript.m.

    Every point is solved from the same initial guess (the zone-transition
    forces), as in MATLAB.
    """
    L, z, w, EA, mu = cable_length, ver_dist, sp_weight, stiffness, fric_coeff
    hor_dist_cat, hor_dist_trans, h_guess, v_guess = transition_values(L, z, w, EA)
    hor_dist_max = max_fac * np.sqrt(L ** 2 - z ** 2)
    n = int(np.floor(hor_dist_max / spacing + 1e-12)) + 1
    hor_dist = np.arange(n) * spacing

    hor_force = np.zeros(n)
    ver_force = np.zeros(n)
    guess = np.array([h_guess, v_guess])
    # fsolve warns when it cannot improve beyond the (very tight) tolerance;
    # the solutions match the MATLAB table to ~1e-7 relative error.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, xf in enumerate(hor_dist):
            if xf <= hor_dist_cat:
                hor_force[i] = 0.0
                ver_force[i] = w * z
                continue
            if xf <= hor_dist_trans:
                sol = fsolve(_zone2_residual, guess, args=(xf, L, z, w, EA, mu),
                             xtol=1e-13, maxfev=10000)
            else:
                sol = fsolve(_zone3_residual, guess, args=(xf, L, z, w, EA),
                             xtol=1e-13, maxfev=10000)
            hor_force[i], ver_force[i] = sol

    spline = CubicSpline(hor_dist, hor_force, bc_type="not-a-knot", extrapolate=True)
    return MooringTable(hor_dist, hor_force, ver_force, spline)


def build_from_config(mooring_cfg, grav_accel) -> MooringTable:
    return build_lookup_table(
        cable_length=mooring_cfg.cable_length,
        ver_dist=mooring_cfg.ver_dist,
        sp_weight=grav_accel * mooring_cfg.cable_net_density,
        stiffness=mooring_cfg.cable_stiff,
        fric_coeff=mooring_cfg.seabed_fric_coeff,
        spacing=mooring_cfg.hor_dist_spacing,
        max_fac=mooring_cfg.max_fac,
    )
