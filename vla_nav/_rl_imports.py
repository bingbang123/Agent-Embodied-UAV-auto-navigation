"""Expose the existing script-style AirSim modules to the repository-level tools."""

from pathlib import Path
import sys


def add_rl_import_path():
    directory = str(Path(__file__).resolve().parents[1] / "airsim_rl")
    if directory not in sys.path:
        sys.path.append(directory)
