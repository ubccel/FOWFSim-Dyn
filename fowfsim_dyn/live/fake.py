"""A stand-in for ``ffconnect.FastFarmInterface`` that uses FOWFSim-Dyn as the plant.

It mimics the ffconnect API and units (angles in rad, generator-side torque),
so the live loop can be tested without FAST.Farm and MPI. The plant uses
different parameters from the twin (original profile) so the comparison is not trivial.
"""
from __future__ import annotations

import numpy as np

from ..io_openfast import read_fstf
from ..simulator import FOWFSimDyn

FULL_MAP_NAMES = ("power", "yaw", "pitch", "pitch_blade2", "pitch_blade3", "torque", "rotor_speed",
                  "generator_speed", "platform_tdx", "platform_tdy", "platform_tdz", "platform_rdx",
                  "platform_rdy", "platform_rdz", "platform_tvx", "platform_tvy", "wind_speed",
                  "wind_direction", "rotor_avg_wind_speed", "shaft_thrust", "time")


class FakeFastFarm:
    def __init__(self, fstf, profile: str = "original"):
        case = read_fstf(fstf)
        self.sim = FOWFSimDyn.from_fstf(fstf, profile=profile, logging=False)
        self.num_turbines = self.sim.num_turbines
        self.dt = case.dt_low
        self.max_iter = int(case.t_max // case.dt_low)
        self.measure_map = {k: None for k in FULL_MAP_NAMES}
        self._it = 0

    def init(self, wind_speed=None, wind_direction=None):
        self.sim.init()
        self._it = 0

    def set_command(self, yaw=None, pitch=None, torque=None, ipc=None, turb_idx=None):
        self.sim.set_command(yaw=yaw, pitch=pitch, torque=torque, turb_idx=turb_idx)

    def step(self):
        self.sim.step()
        self._it += 1
        return self._it >= self.max_iter

    def get_measure(self, name, turb_idx=None):
        n = self.num_turbines
        alias = {"pitch_blade2": "pitch", "pitch_blade3": "pitch", "rotor_avg_wind_speed": "wind_speed",
                 "shaft_thrust": "thrust"}
        if name in ("platform_tdz", "platform_rdx", "platform_rdz"):
            v = np.zeros(n)
        elif name == "time":
            v = np.full(n, self.sim.t)
        else:
            v = self.sim.get_measure(alias.get(name, name))
        v = np.atleast_1d(np.asarray(v, float))
        return v if turb_idx is None else np.atleast_1d(v[turb_idx])
