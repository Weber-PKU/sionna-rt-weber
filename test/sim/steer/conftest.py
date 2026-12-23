"""The tests of steering use the small scenes and folders of the other tests."""
import sys
from pathlib import Path

for name in ("data", "engine", "supervise"):
    sys.path.append(str(Path(__file__).resolve().parents[1] / name))
