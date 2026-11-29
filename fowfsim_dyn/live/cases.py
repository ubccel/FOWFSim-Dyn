"""Prepare a private copy of a DOFO-FOWF FAST.Farm case for one live run.

The source folder is never modified. Only the top-level case files are copied
(the old ``lf_vtk_*`` output folders are skipped), the InflowWind file and the
.fstf are edited in the copy, and ``5MW_Baseline`` is copied next to the case
folders because the turbine .fst files reference ``../5MW_Baseline/...``.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOFO_CASE_DIR = Path(r"D:\2_PhD_UBC\Code\DOFO-FOWF\dynamic_CaseCtrl")
LIVE_ROOT = ROOT / "outputs" / "live"

WIND_SETTINGS = {
    "steadyWind": {"WindType": "1", "HWindSpeed": "10", "PropagationDir": "0"},
    "timeVaryingWind": {"WindType": "2", "Filename_Uni": '"IW_timevarying5000.wnd"', "PropagationDir": "0"},
}


def set_key(path: Path, key: str, value) -> None:
    """Replace the value of an OpenFAST ``value  KEY  - description`` line."""
    text = Path(path).read_text(encoding="latin-1")
    pattern = re.compile(rf"^(\s*)(\S+|\"[^\"]*\")(\s+{re.escape(key)}\b)", re.MULTILINE)
    new, count = pattern.subn(lambda m: f"{m.group(1)}{value}{m.group(3)}", text, count=1)
    if count != 1:
        raise KeyError(f"'{key}' not found in {path}")
    Path(path).write_text(new, encoding="latin-1")


def get_key(path: Path, key: str) -> str:
    m = re.search(rf"^\s*(\S+|\"[^\"]*\")\s+{re.escape(key)}\b", Path(path).read_text(encoding="latin-1"),
                  re.MULTILINE)
    if m is None:
        raise KeyError(f"'{key}' not found in {path}")
    return m.group(1)


def prepare_case(layout: str, wind: str, tmax: float, name: str, root: Path | None = None,
                 src: Path = DOFO_CASE_DIR, wrdisdt: float | None = 50.0) -> Path:
    """Copy the case, set wind and TMax, return the path of the copied .fstf."""
    if wind not in WIND_SETTINGS:
        raise ValueError(f"wind must be one of {list(WIND_SETTINGS)}")
    src = Path(src)
    root = Path(root) if root is not None else LIVE_ROOT / "cases"
    fstf_src = src / f"{layout}.fstf"
    if not fstf_src.exists():
        raise FileNotFoundError(fstf_src)
    root.mkdir(parents=True, exist_ok=True)

    baseline_src = src.parent / "5MW_Baseline"
    baseline_dst = root / "5MW_Baseline"
    if baseline_src.exists() and not baseline_dst.exists():
        shutil.copytree(baseline_src, baseline_dst)

    case = root / name
    if case.exists():
        shutil.rmtree(case)
    case.mkdir()
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, case / f.name)

    fstf = case / f"{layout}.fstf"
    set_key(fstf, "TMax", f"{float(tmax):.1f}")
    if wrdisdt is not None:
        set_key(fstf, "WrDisDT", f"{float(wrdisdt):.1f}")
    inflow = case / get_key(fstf, "InflowFile").strip('"')
    for key, value in WIND_SETTINGS[wind].items():
        set_key(inflow, key, value)
    return fstf
