"""Hub-height velocity field reconstructed from the wake states (for plots).

Each wake is evaluated with the same Gaussian profile the model uses for wake
interaction (paper eq. 47), and the deficits of all wakes are combined by root
sum of squares along the free-stream direction (eq. 43).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def velocity_field(sim, x_range=None, y_range=None, resolution=10.0):
    """Return ``(X, Y, U)``: grid and wind speed along the free stream [m/s]."""
    p = sim.params
    pos, vel, wake, _ = p.split(sim.x)
    ws, wd = sim._out_wind
    from .io_openfast import wind_vector
    v_inf = wind_vector(ws, wd)
    speed = np.linalg.norm(v_inf)
    n_inf = v_inf / speed
    D = p.rotor_dia[0]
    if x_range is None:
        x_range = (pos[:, 0].min() - 2 * D, pos[:, 0].max() + 8 * D)
    if y_range is None:
        y_range = (pos[:, 1].min() - 3 * D, pos[:, 1].max() + 3 * D)
    xs = np.arange(x_range[0], x_range[1] + resolution, resolution)
    ys = np.arange(y_range[0], y_range[1] + resolution, resolution)
    X, Y = np.meshgrid(xs, ys)
    deficit_sq = np.zeros_like(X)

    for k in range(p.n):
        xw = np.concatenate([[0.0], p.wake_x[k]])
        w = p.wake_of(wake, k)
        data = np.column_stack([
            np.concatenate([[0.0], w[:, 0]]),
            np.concatenate([[sim.outputs.init_wake_vel[k, 0]], w[:, 1]]),
            np.concatenate([[sim.outputs.init_wake_vel[k, 1]], w[:, 2]]),
            np.concatenate([[p.rotor_dia[k]], w[:, 3]]),
        ])
        spl = CubicSpline(xw, data, bc_type="not-a-knot")
        xhat = xs - pos[k, 0]
        valid = (xhat > 0) & (xhat <= xw[-1])
        if not np.any(valid):
            continue
        vals = spl(xhat[valid])                       # (nx, 4)
        yc = pos[k, 1] + vals[:, 0]
        wake_vel = vel[k][None, :] + vals[:, 1:3]
        dia = vals[:, 3]
        sigma = D * (p.gauss_slope * xhat[valid] / D + p.gauss_inter)
        if p.wake_superposition == "local":
            base = np.linalg.norm(sim.outputs.incident_wind[k]) * n_inf
            amp = np.maximum(0.125 * (dia / sigma) ** 2 * ((base[None, :] - wake_vel) @ n_inf), 0.0)
        else:
            amp = 0.125 * (dia / sigma) ** 2 * ((v_inf[None, :] - wake_vel) @ n_inf)
        r = Y[:, valid] - yc[None, :]
        deficit = amp[None, :] * np.exp(-(r ** 2) / (2 * sigma[None, :] ** 2))
        deficit_sq[:, valid] += deficit ** 2
    return X, Y, speed - np.sqrt(deficit_sq)


def snapshot(sim, ax=None, x_range=None, y_range=None, resolution=10.0, path=None, title=None,
             vmin=None, vmax=None):
    """Contour plot of the reconstructed flow field with turbine positions and rotor discs."""
    import matplotlib.pyplot as plt

    X, Y, U = velocity_field(sim, x_range, y_range, resolution)
    p = sim.params
    pos = p.split(sim.x)[0]
    yaw = np.radians(sim._to_int(sim.get_yaw_command()))
    D = p.rotor_dia[0]

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure
    cs = ax.contourf(X / D, Y / D, U, levels=40, cmap="viridis", vmin=vmin, vmax=vmax)
    fig.colorbar(cs, ax=ax, label="Wind speed [m/s]")
    ax.plot(p.neutral[:, 0] / D, p.neutral[:, 1] / D, "w+", ms=10, mew=1.5, label="neutral position")
    for k in range(p.n):
        half = 0.5 * D * np.array([-np.sin(yaw[k]), np.cos(yaw[k])])
        a, b = pos[k] - half, pos[k] + half
        ax.plot([a[0] / D, b[0] / D], [a[1] / D, b[1] / D], "k-", lw=2.5)
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_aspect("equal")
    ax.set_title(title or f"t = {sim.t:.0f} s")
    if path is not None:
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        if own:
            plt.close(fig)
    return fig, ax
