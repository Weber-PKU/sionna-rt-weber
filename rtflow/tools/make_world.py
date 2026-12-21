"""Generate the worlds (agent trajectories) of the current site (channels/<site>/worlds/<id>.yaml -> <id>/data).
Export a standalone HTML replay only on request. Run from inside the site folder."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worldgen import WORLDS
from worldgen.generate import generate
from worldgen.replay import write_replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="also save a standalone HTML replay")
    mode.add_argument("--replay-only", action="store_true", help="export from existing data without regenerating trajectories")
    parser.add_argument("worlds", nargs="+", help="world IDs or YAML paths")
    args = parser.parse_args()
    for name in args.worlds:
        spec = Path(name) if name.endswith(".yaml") else WORLDS/(name+".yaml")
        if not args.replay_only:
            generate(spec)
        if args.replay or args.replay_only:
            print(write_replay(spec.with_suffix("")/"data", spec.stem))
