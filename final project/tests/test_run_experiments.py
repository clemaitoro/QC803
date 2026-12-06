"""The experiment script rejects bad command-line input with a clear message."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_experiments.py"


def test_negative_seed_is_rejected():
    result = subprocess.run([sys.executable, str(SCRIPT), "--seed", "-1"],
                            capture_output=True, text=True)
    assert result.returncode == 2   # argparse error exit code
    assert "--seed must be a non-negative integer" in result.stderr
