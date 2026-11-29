"""NREL 5MW baseline torque / collective-pitch controller.

Python version of the Bladed-style DISCON controller (Jonkman et al. 2009,
NREL/TP-500-38060, Appendix A), with the OC3-Hywind floating modifications
(detuned pitch gains, constant torque in region 3) used by
``DISCON_OC3Hywind`` in the DOFO FAST.Farm cases. It stands in for the turbine
controller whenever pitch or torque is not commanded by the user.

All quantities are on the generator (high-speed shaft) side: speed in rad/s,
torque in N m, pitch in rad.
"""
from __future__ import annotations

import numpy as np


class BaselineController:
    def __init__(self, cfg, num_turbines: int):
        self.cfg = cfg
        self.n = num_turbines
        c = cfg
        self.sy_sp = c.vs_rt_gn_sp / (1.0 + 0.01 * c.vs_sl_pc)
        self.slope15 = c.vs_rgn2_k * c.vs_rgn2_sp ** 2 / (c.vs_rgn2_sp - c.vs_ct_in_sp)
        self.slope25 = (c.vs_rt_pwr / c.vs_rt_gn_sp) / (c.vs_rt_gn_sp - self.sy_sp)
        if c.vs_rgn2_k == 0:
            self.tr_gn_sp = self.sy_sp
        else:
            self.tr_gn_sp = (self.slope25 - np.sqrt(self.slope25 * (self.slope25 - 4.0 * c.vs_rgn2_k
                                                                    * self.sy_sp))) / (2.0 * c.vs_rgn2_k)
        self.gen_speed_f = np.zeros(num_turbines)
        self.pitch = np.zeros(num_turbines)
        self.torque = np.zeros(num_turbines)
        self.int_spd_err = np.zeros(num_turbines)

    # ------------------------------------------------------------------ #
    def torque_law(self, gen_speed_f, pitch):
        """Steady torque schedule (no rate limit)."""
        c = self.cfg
        w = np.asarray(gen_speed_f, float)
        tq = np.where(w <= c.vs_ct_in_sp, 0.0,
             np.where(w < c.vs_rgn2_sp, self.slope15 * (w - c.vs_ct_in_sp),
             np.where(w < self.tr_gn_sp, c.vs_rgn2_k * w ** 2,
                      self.slope25 * (w - self.sy_sp))))
        region3 = (w >= c.vs_rt_gn_sp) | (np.asarray(pitch) >= c.vs_rgn3_mp)
        tq3 = np.full_like(w, c.vs_rt_tq) if c.region3_constant_torque else c.vs_rt_pwr / np.maximum(w, 1e-6)
        tq = np.where(region3, tq3, tq)
        return np.minimum(tq, c.vs_max_tq)

    def _gain_correction(self, pitch):
        return 1.0 / (1.0 + np.asarray(pitch) / self.cfg.pc_kk)

    def reset(self, gen_speed, pitch=None, torque=None):
        """Initialise the controller memory consistently with measured values."""
        self.gen_speed_f = np.array(gen_speed, float, copy=True)
        self.pitch = np.zeros(self.n) if pitch is None else np.array(pitch, float, copy=True)
        self.torque = (self.torque_law(self.gen_speed_f, self.pitch) if torque is None
                       else np.array(torque, float, copy=True))
        gk = self._gain_correction(self.pitch)
        self.int_spd_err = self.pitch / (gk * self.cfg.pc_ki)

    def update(self, gen_speed, dt, measured_pitch=None):
        """Advance the controller by ``dt``; returns ``(torque, pitch)`` commands."""
        c = self.cfg
        alpha = np.exp(-dt * c.corner_freq)
        self.gen_speed_f = (1.0 - alpha) * np.asarray(gen_speed, float) + alpha * self.gen_speed_f
        pitch_meas = self.pitch if measured_pitch is None else np.asarray(measured_pitch, float)

        # Torque (uses the pitch of the previous step, as DISCON does)
        tq = self.torque_law(self.gen_speed_f, pitch_meas)
        max_dtq = c.vs_max_rat * dt
        self.torque = self.torque + np.clip(tq - self.torque, -max_dtq, max_dtq)

        # Gain-scheduled PI pitch control
        gk = self._gain_correction(pitch_meas)
        err = self.gen_speed_f - c.pc_ref_spd
        self.int_spd_err = self.int_spd_err + err * dt
        self.int_spd_err = np.clip(self.int_spd_err, c.pc_min_pit / (gk * c.pc_ki),
                                   c.pc_max_pit / (gk * c.pc_ki))
        cmd = np.clip(gk * c.pc_kp * err + gk * c.pc_ki * self.int_spd_err, c.pc_min_pit, c.pc_max_pit)
        max_dp = c.pc_max_rat * dt
        self.pitch = pitch_meas + np.clip(cmd - pitch_meas, -max_dp, max_dp)
        return self.torque.copy(), self.pitch.copy()

    # ------------------------------------------------------------------ #
    def get_state(self) -> dict:
        return {"gen_speed_f": self.gen_speed_f.copy(), "pitch": self.pitch.copy(),
                "torque": self.torque.copy(), "int_spd_err": self.int_spd_err.copy()}

    def set_state(self, s: dict) -> None:
        for k, v in s.items():
            setattr(self, k, np.array(v, float, copy=True))
