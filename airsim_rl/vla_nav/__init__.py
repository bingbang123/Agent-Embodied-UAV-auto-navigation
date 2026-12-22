"""Find the repository-level VLA package when launched from airsim_rl."""

from pathlib import Path
import sys

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
__path__.append(str(_repo_root / "vla_nav"))
