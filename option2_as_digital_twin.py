"""FOWFSim-Dyn as a digital twin next to FAST.Farm (ffconnect) - minimal example.

Each control step FAST.Farm and two twins advance with the same yaw. One twin runs
free and the other is synced to the FAST.Farm measurements. In ``twinctrl`` mode
the synced twin's rollouts choose the yaw (see fowfsim_dyn/live/controller.py).

With FAST.Farm (spawned through MPI):
    mpiexec -n 1 python option2_as_digital_twin.py --mode twinctrl
Without FAST.Farm (FOWFSim-Dyn plays the plant):
    python option2_as_digital_twin.py --fake

FAST.Farm needs the ffconnect env's Library\\bin on PATH (activate the env first)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fowfsim_dyn.live import prepare_case, run_live  # noqa: E402
from fowfsim_dyn.live.cases import LIVE_ROOT  # noqa: E402

FF_EXE = r"D:\2_PhD_UBC\Code\FASTv355\FAST.Farm_x64_OMP_v355.exe"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="use FOWFSim-Dyn as a stand-in for FAST.Farm")
    ap.add_argument("--mode", choices=["shadow", "twinctrl"], default="twinctrl")
    ap.add_argument("--layout", default="1x3")
    ap.add_argument("--wind", default="timeVaryingWind", choices=["steadyWind", "timeVaryingWind"])
    ap.add_argument("--tmax", type=float, default=600.0)
    args = ap.parse_args(argv)

    name = f"example-{args.mode}-{args.layout}-{args.wind}"
    fstf = prepare_case(args.layout, args.wind, args.tmax, name)    # private copy of the DOFO case
    if args.fake:
        from fowfsim_dyn.live.fake import FakeFastFarm
        plant = FakeFastFarm(fstf)
    else:
        from ffconnect.interface import FastFarmInterface
        plant = FastFarmInterface.from_file(str(fstf), fast_farm_executable=FF_EXE, per_turbine_flags=True)
    run_live(plant, fstf, args.mode, name, LIVE_ROOT / "data" / name)


if __name__ == "__main__":
    main()
