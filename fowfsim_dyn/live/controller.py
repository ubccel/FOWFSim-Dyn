"""A simple receding-horizon yaw controller that uses twin rollouts.

Every ``every`` control steps it searches, by coordinate descent over all
turbines (``sweeps`` passes), for the yaw targets that maximise the twin's
predicted mean farm power over ``horizon`` steps. Yawing a downstream turbine is
allowed, since on a floating farm it moves the platform sideways out of a wake.
Rollouts use ``substeps`` integration steps per control step (1 matches the
full-resolution twin to ~0.02 % in farm power and is ~4x cheaper). Commands move
towards the target at a limited yaw rate.
"""
from __future__ import annotations

import numpy as np


class TwinYawController:
    def __init__(self, n_turbines: int, dt: float, every: int = 20, horizon: int = 120,
                 bound: float = 25.0, rate: float = 0.5, candidates=(-20.0, -10.0, 0.0, 10.0, 20.0),
                 refine=(-5.0, 5.0), optimise="all", sweeps: int = 2, substeps: int | None = 1):
        self.n, self.dt = n_turbines, dt
        self.every, self.horizon = every, horizon
        self.bound, self.rate = bound, rate
        self.candidates, self.refine = tuple(candidates), tuple(refine)
        if optimise == "all":
            self.optimise = list(range(n_turbines))
        elif optimise == "upstream":          # the earlier test controller: last turbine held at 0
            self.optimise = list(range(n_turbines - 1))
        else:
            self.optimise = list(optimise)
        self.sweeps, self.substeps = sweeps, substeps
        self.target = np.zeros(n_turbines)

    def ramp(self, current, target, steps: int) -> np.ndarray:
        """Rate-limited yaw commands for the next ``steps`` steps, shape (steps, n)."""
        current = np.asarray(current, float)
        dmax = self.rate * self.dt
        out = np.empty((steps, self.n))
        y = current.copy()
        for k in range(steps):
            y = y + np.clip(target - y, -dmax, dmax)
            out[k] = y
        return out

    def command(self, current) -> np.ndarray:
        return self.ramp(current, self.target, 1)[0]

    def _score(self, twin, current, target) -> float:
        res = twin.rollout(self.ramp(current, target, self.horizon), measures=("power",),
                           substeps=self.substeps)
        return float(res["total_power"].mean())

    def decide(self, twin, current) -> dict:
        """Update ``self.target`` from the (synced) twin; returns decision info."""
        current = np.asarray(current, float)
        hold = self.target.copy()
        best_t, best_j = hold.copy(), self._score(twin, current, hold)
        j_hold, n_eval = best_j, 1
        for i in [j for _ in range(self.sweeps) for j in self.optimise]:
            for grid in (self.candidates, self.refine):
                base = best_t[i]
                for c in grid:
                    value = c if grid is self.candidates else base + c
                    value = float(np.clip(value, -self.bound, self.bound))
                    if value == best_t[i]:
                        continue
                    cand = best_t.copy()
                    cand[i] = value
                    j = self._score(twin, current, cand)
                    n_eval += 1
                    if j > best_j:
                        best_t, best_j = cand, j
        self.target = best_t
        return {"target": best_t.copy(), "pred_power_hold": j_hold, "pred_power_best": best_j,
                "pred_gain": best_j - j_hold, "n_rollouts": n_eval}
