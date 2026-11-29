"""Stand-alone FOWFSim-Dyn run: configure, run with one line, plot.

    python option1_standalone.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fowfsim_dyn import FOWFSimDyn  # noqa: E402
from fowfsim_dyn.flowfield import snapshot  # noqa: E402

OUT = ROOT / "outputs" / "standalone"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Predefine everything in a YAML file (or a dict), then run with one line.
sim = FOWFSimDyn.from_yaml(ROOT / "configs" / "1x3.yaml")
sim.init(wind_speed=8.0, wind_direction=270.0)
sim.settle(1000.0)                       # let the wakes develop with platforms locked (paper Sec. 3.4)


# Paper scenario 2: sinusoidal yaw, +-20 deg with a 400 s period, alternating sign
def control(s):
    a = 20.0 * np.sin(2 * np.pi * s.t / 400.0)
    return {"yaw": [-a, a, -a]}


log = sim.run(t_end=2000.0, control_fn=control)
sim.save_log(OUT / "log.pkl")

# 2. Plot the variables you care about
t = sim.log_array("t")
fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
for ax, key, scale, label in zip(axes, ["power", "platform_tdx", "platform_tdy"], [1e-6, 1, 1],
                                 ["Power [MW]", "Surge [m]", "Sway [m]"]):
    ax.plot(t, sim.log_array(key) * scale)
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend([f"T{i}" for i in range(sim.num_turbines)])
axes[-1].set_xlabel("Time [s]")
fig.tight_layout()
fig.savefig(OUT / "timeseries.png", dpi=130)

snapshot(sim, path=OUT / "flow_snapshot.png")
print(f"Final farm power {sim.total_power() / 1e6:.2f} MW. Outputs in {OUT}")
