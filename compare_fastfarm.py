"""Compare FOWFSim-Dyn with one FAST.Farm run (thin wrapper around fowfsim_dyn.validation).

    python compare_fastfarm.py no-control-1x3-timeVaryingWind
    python compare_fastfarm.py greedy-1x2-rampwind --profiles tuned_ti --mode synced

Runs are looked up in configs/fastfarm_dataset.yaml (DOFO-FOWF and ETC-FOWF logs).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fowfsim_dyn.validation import discover, replay, run_metrics  # noqa: E402

COLORS = {"original": "tab:blue", "tuned_ti": "tab:red", "tuned_ai": "tab:green"}
SIGNALS = [("power", 1e-6, "Power [MW]", "power"), ("platform_tdx", 1, "Surge [m]", "tdx"),
           ("platform_tdy", 1, "Sway [m]", "tdy"), ("platform_rdy", 1, "Pitch [deg]", "rdy")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--profiles", nargs="+", default=["original", "tuned_ti"])
    ap.add_argument("--mode", default="free", choices=["free", "synced"])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "compare")
    args = ap.parse_args(argv)

    run = discover(names=[args.case])[0]
    outs = {p: replay(run, mode=args.mode, profile=p) for p in args.profiles}
    fig, axes = plt.subplots(len(SIGNALS), run.n, figsize=(4.2 * run.n, 9), sharex=True, squeeze=False)
    for row, (s, sc, lab, fld) in enumerate(SIGNALS):
        for i in range(run.n):
            ax = axes[row, i]
            ax.plot(run.t, getattr(run, fld)[:, i] * sc, "k", lw=1, label="FAST.Farm")
            for p, out in outs.items():
                ax.plot(run.t, out[s][:, i] * sc, color=COLORS.get(p), lw=1, label=f"FOWFSim-Dyn ({p})")
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"T{i}")
            if i == 0:
                ax.set_ylabel(lab)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle(f"{run.name} ({args.mode})")
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{run.name}_{args.mode}.png"
    fig.savefig(path, dpi=120)

    for p, out in outs.items():
        m = run_metrics(run, out)
        fp = m["farm_power"]
        print(f"{p:>9}: farm power bias {100 * fp['bias'] / fp['ff_mean']:+.1f}%  nrmse {100 * fp['nrmse']:.1f}%  "
              f"tdx bias {m['platform_tdx']['bias'].round(1)}  tdy rmse {m['platform_tdy']['rmse'].round(1)}")
    print(f"plot: {path}")


if __name__ == "__main__":
    main()
