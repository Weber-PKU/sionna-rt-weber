"""The doctor is tried on the small runs and jobs that the tests of the data layer make."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
