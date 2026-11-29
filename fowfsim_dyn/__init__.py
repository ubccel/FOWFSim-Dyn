"""FOWFSim-Dyn: low-fidelity dynamic floating offshore wind farm model.

Python port of the MATLAB/Simulink FOWFSim-Dyn (Kheirabadi & Nagamune, Ocean
Engineering 234 (2021) 109313) with an ffconnect-style interface for use as a
digital twin next to FAST.Farm.
"""
from .config import Config, Quirks, load_config
from .io_openfast import WindProfile, read_fstf
from .simulator import MEASURE_NAMES, FOWFSimDyn

__all__ = ["FOWFSimDyn", "Config", "Quirks", "load_config", "WindProfile", "read_fstf",
           "MEASURE_NAMES"]
__version__ = "0.1.0"
