"""Interactive viewer check (opens a window). Opt-in so `uv run pytest` stays headless:

    KVA_VIEWER_TEST=1 uv run pytest tests/test_viewer.py
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_DISPLAY = sys.platform == "darwin" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@pytest.mark.skipif(os.environ.get("KVA_VIEWER_TEST") != "1", reason="opens a window; set KVA_VIEWER_TEST=1")
@pytest.mark.skipif(not HAS_DISPLAY, reason="needs a desktop session")
def test_viewer_exits_cleanly():
    # Regression: on Linux the viewer runs in a daemon thread; if the process exits before that
    # thread finishes tearing down, GLFW aborts (exit 134/139, `_glfwPlatformSetTls` assertion).
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "smoke_test.py"), "--viewer-seconds", "1"],
        capture_output=True, text=True, timeout=120,
    )
    assert "[PASS] viewer opens" in proc.stdout, proc.stdout + proc.stderr
    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
