"""Prescribed yaw schedules for the shadow test."""
from __future__ import annotations

import numpy as np

LEVELS = (0.0, 15.0, -15.0, 8.0, -8.0, 0.0)   # deg, upstream turbine
PERIOD = 300.0                                # s per level


def shadow_schedule(n_turbines: int, t: float, period: float = PERIOD) -> np.ndarray:
    """Yaw [deg] at time ``t``: T0 steps through LEVELS every ``period`` seconds; in a
    1x3 row T1 takes the opposite sign at 2/3 of the amplitude; the last turbine stays at 0."""
    a = LEVELS[int(t // period) % len(LEVELS)]
    yaw = np.zeros(n_turbines)
    yaw[0] = a
    if n_turbines >= 3:
        yaw[1] = -2.0 / 3.0 * a
    return yaw
