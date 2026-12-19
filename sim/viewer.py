"""Cross-platform helper for the interactive MuJoCo viewer.

On macOS, `mujoco.viewer.launch_passive` must run under `mjpython`. With uv-managed Pythons,
mjpython also can't find libpython by itself, so we relaunch the current script under mjpython
with DYLD_FALLBACK_LIBRARY_PATH pointing at the interpreter's lib/ folder.
Call `ensure_viewer_runtime()` first thing in any script that opens a viewer.
"""
import os
import platform
import subprocess
import sys
from pathlib import Path

_FLAG = "KVA_UNDER_MJPYTHON"


def ensure_viewer_runtime() -> None:
    if platform.system() != "Darwin" or os.environ.get(_FLAG) == "1":
        return
    mjpython = Path(sys.executable).with_name("mjpython")
    if not mjpython.exists():
        raise RuntimeError(f"mjpython not found next to {sys.executable}; is mujoco installed?")
    env = dict(os.environ, **{_FLAG: "1"})
    libdir = str(Path(sys.base_prefix) / "lib")
    env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
        p for p in (libdir, env.get("DYLD_FALLBACK_LIBRARY_PATH")) if p)
    raise SystemExit(subprocess.call([sys.executable, str(mjpython), *sys.argv], env=env))
