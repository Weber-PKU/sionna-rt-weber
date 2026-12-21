"""Offline export tests. Run with python -s -m unittest discover -s tests -p test_world_replay.py."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # rtflow/
from worldgen import ROOT, WORLDS, World  # noqa: E402
from worldgen.generate import generate
from worldgen.replay import write_replay


def payload(page):
    line = re.search(r"const D = (.*);", page)
    return json.loads(line[1])


class TestReplay(unittest.TestCase):
    def test_cli_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp)/"sample.yaml"
            shutil.copyfile(WORLDS/"person_crossing.yaml", spec)
            data = spec.with_suffix("")/"data"
            cmd = [sys.executable, "-s", str(Path(__file__).resolve().parents[1]/"tools/make_world.py"), str(spec)]
            subprocess.run(cmd, check=True)
            self.assertFalse(list(data.glob("*.html")))
            subprocess.run([*cmd, "--replay"], check=True)
            page, = data.glob("*.html")
            prior = (data/"traj.npz").stat().st_mtime_ns
            spec.unlink()
            subprocess.run([*cmd, "--replay-only"], check=True)
            self.assertEqual((data/"traj.npz").stat().st_mtime_ns, prior)
            self.assertEqual(list(data.glob("*.html")), [page])

    def test_export_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            generate(WORLDS/"pilot.yaml", data)
            self.assertFalse(list(data.glob("*.html")))
            path = write_replay(data, "pilot")
            page = path.read_text(encoding="utf-8")
            out = payload(page)
            self.assertEqual(out["duration"], 20000)
            self.assertEqual(len(out["agents"]), 100)
            self.assertEqual(sum(a[1] for a in out["agents"]), 16)
            self.assertNotRegex(page, r"(?i)\b(?:src|href)\s*=|\bfetch\s*\(|https?://|__DATA__")
            self.assertEqual(path, write_replay(data, "pilot"))
            generate(WORLDS/"person_crossing.yaml", data)
            new = write_replay(data, "pilot")
            self.assertNotEqual(path, new)
            self.assertEqual(path.read_text(encoding="utf-8"), page)
            self.assertEqual(payload(new.read_text(encoding="utf-8"))["duration"], 2000)

    @unittest.skipUnless(shutil.which("node"), "Node is optional for the interpolation check")
    def test_player_matches_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            generate(WORLDS/"pilot.yaml", data)
            world = World(data)
            page = write_replay(data, "pilot").read_text(encoding="utf-8")
            # Run just the pure interpolation function, independently of the DOM and canvas.
            source = page[page.index("function at("):page.index("function view(")]
            times = np.unique(np.r_[np.arange(0, 20001, 337), 0, 20000,
                                    [a["appearance_ms"] for a in world.agents],
                                    [a["departure_ms"] for a in world.agents]])
            program = source + """
const {agents, times} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(times.map(t=>agents.map(a=>at(a,t)))));
"""
            output = subprocess.check_output(["node", "-e", program], text=True,
                                            input=json.dumps(dict(agents=payload(page)["agents"], times=times.tolist())))
            poses = world.pose(times)
            reference = np.dstack([poses.position[:, :, :2], poses.yaw])
            for i, frame in enumerate(json.loads(output)):
                self.assertEqual([p is not None for p in frame], poses.present[i].tolist())
                np.testing.assert_allclose([p for p in frame if p is not None], reference[i, poses.present[i]],
                                           atol=1e-8, rtol=0)
