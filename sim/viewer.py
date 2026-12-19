"""Cross-platform helper for the interactive MuJoCo viewer.

On macOS, `mujoco.viewer.launch_passive` must run under `mjpython`. With uv-managed Pythons,
mjpython also can't find libpython by itself, so we relaunch the current script under mjpython
with DYLD_FALLBACK_LIBRARY_PATH pointing at the interpreter's lib/ folder.
Call `ensure_viewer_runtime()` first thing in any script that opens a viewer.

Open the viewer with `launch_passive()` from this module, not `mujoco.viewer.launch_passive`.
On Linux, MuJoCo runs the viewer in a daemon thread and `Handle.close()` only *requests* exit.
If the script ends before that thread has torn down its window, Python's atexit runs
`glfw.terminate()` on the main thread while the viewer thread is still inside GLFW, and the
process aborts (exit 134/139: `_glfwPlatformSetTls` assertion, `GLXBadWindow`, `invalid pointer`).
Our wrapper closes the viewer and then joins that thread.
"""
import contextlib
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

_FLAG = "KVA_UNDER_MJPYTHON"
_JOIN_TIMEOUT_S = 10.0


@contextlib.contextmanager
def launch_passive(model, data, **kwargs):
    """`mujoco.viewer.launch_passive` that waits for the viewer to shut down on exit.

        with launch_passive(model, data) as viewer:
            while viewer.is_running(): ...
    """
    import mujoco.viewer

    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(model, data, **kwargs)
    # Linux: the new thread(s) running `_launch_internal`. macOS (mjpython): none, the viewer
    # lives on the UI thread, so there is nothing to join.
    viewer_threads = [t for t in threading.enumerate() if t not in before]
    try:
        yield viewer
    finally:
        viewer.close()
        for t in viewer_threads:
            t.join(_JOIN_TIMEOUT_S)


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
