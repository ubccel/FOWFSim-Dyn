"""Cubic spline with fixed knots, evaluated as a precomputed linear map.

A not-a-knot cubic spline (MATLAB ``interp1(...,'spline')`` / scipy
``CubicSpline(bc_type='not-a-knot')``) is linear in the data values. When the
knots never change, as for the wake mesh, the knot slopes are ``S @ y`` with a
matrix ``S`` computed once, and evaluating at a point is a dot product. This
gives the same results as building a ``CubicSpline`` every time, much faster.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


class FixedKnotSpline:
    def __init__(self, x):
        self.x = np.asarray(x, float)
        n = len(self.x)
        # slopes at the knots for unit data vectors: S[j, k] = d spline_k / dx at x_j
        self.S = CubicSpline(self.x, np.eye(n), bc_type="not-a-knot").derivative()(self.x)

    def weights(self, xe: float) -> np.ndarray:
        """Weights ``w`` such that ``spline(xe) = w @ y`` (extrapolates like scipy)."""
        x = self.x
        n = len(x)
        i = int(np.searchsorted(x, xe, side="right")) - 1
        i = min(max(i, 0), n - 2)
        h = x[i + 1] - x[i]
        t = (xe - x[i]) / h
        t2, t3 = t * t, t * t * t
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        w = h * h10 * self.S[i] + h * h11 * self.S[i + 1]
        w[i] += h00
        w[i + 1] += h01
        return w

    def __call__(self, xe, y):
        return self.weights(xe) @ np.asarray(y, float)
