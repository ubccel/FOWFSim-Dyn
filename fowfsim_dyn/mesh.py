"""Turbine ordering and finite-difference wake mesh (MainScript.m)."""
from __future__ import annotations

import numpy as np


def upstream_order(neutral_positions: np.ndarray) -> np.ndarray:
    """Indices that sort turbines by x (most upstream first), stable like ``sortrows``."""
    return np.argsort(np.asarray(neutral_positions, float)[:, 0], kind="stable")


def wake_point_positions(neutral_sorted: np.ndarray, rotor_diameter: float,
                         element_length: float, num_mesh_red_elm: int,
                         extra_spacing_x: float) -> list[np.ndarray]:
    """Downstream positions x_hat of the wake points of every turbine.

    Port of the "Build finite difference mesh" block of MainScript.m:
    each wake spans ``2 * LengthX + ExtraSpacingX - (x_i - x_1)`` with
    elements of about ``element_length``, followed by ``num_mesh_red_elm``
    elements that halve in length.
    """
    x = np.asarray(neutral_sorted, float)[:, 0]
    length_x = x.max() - x.min()
    points = []
    for xi in x:
        dns_length = length_x * 2.0 + extra_spacing_x - (xi - x[0])
        num_elm_a = int(np.ceil(dns_length / element_length))
        elm_length_a = dns_length / num_elm_a
        pts = list(np.arange(1, num_elm_a + 1) * elm_length_a)
        tmp = elm_length_a / 2.0
        for _ in range(num_mesh_red_elm):
            pts.append(pts[-1] + tmp)
            tmp /= 2.0
        points.append(np.asarray(pts))
    return points
