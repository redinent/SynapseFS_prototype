"""
Runs `tests/test_suite.py` -- the standalone runner -- under pytest.

See `conftest.py` for why it cannot be collected directly. Driving it as a subprocess
keeps `pytest tests/` a complete run: previously the runner's 18 checks were reachable
only by remembering to invoke it by hand.
"""

import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.slow
def test_standalone_suite_passes(tmp_path):
    proc = subprocess.run(
        [sys.executable, os.path.join("tests", "test_suite.py"),
         "--generate", "--size", "tiny", "--fixtures-dir", str(tmp_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
        env={**os.environ, "PYTHONPATH": REPO_ROOT},
    )
    assert proc.returncode == 0, (
        f"tests/test_suite.py exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout[-8000:]}\nstderr:\n{proc.stderr[-4000:]}")
    assert "Failed:  0" in proc.stdout, proc.stdout[-8000:]
