"""Make the challenge root importable so tests can `from closed_loop_retraining import ...`
regardless of how pytest is invoked.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
