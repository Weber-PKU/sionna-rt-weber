"""scripts/sync_server.sh with a stand-in for ssh that runs the commands here: odd names stay names."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SSH = """#!/usr/bin/env bash
shift; cd "$THERE"; HOME=$THERE exec bash -c "$*"
"""


@pytest.mark.skipif(sys.platform != "linux" or not (REPOSITORY / ".git").exists(), reason="needs Linux and the repository under git")
@pytest.mark.parametrize("remote, folder", [("", "."), ("two words", "two words"), ("x; touch broken #", "x; touch broken #"), ("~/below", "below")])
def test_folders_with_odd_names(tmp_path, remote, folder):
    there, site, tools = tmp_path / "there", tmp_path / "site", tmp_path / "tools"
    for d in (there, site / "modeling/my place/v1/rt/simple", tools):
        d.mkdir(parents=True)
    (site / ".rtsite").write_text(json.dumps({"site": "my place", "name": "my place $(touch broken)", "scene": {"version": "v1"}}))
    (site / "modeling/my place/v1/rt/simple/a.xml").write_text("<scene/>")
    (tools / "ssh").write_text(SSH)
    (tools / "ssh").chmod(0o755)
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "THERE": str(there), **({"REMOTE": remote} if remote else {}), "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    r = subprocess.run([shutil.which("bash"), str(REPOSITORY / "scripts/sync_server.sh"), "server"], cwd=site, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (there / folder / "sionna-rt-weber/src/sionna/rt/sim/cli.py").exists() and (there / folder / "sionna-rt-weber/CODE_VERSION").read_text().strip()
    assert (there / folder / "my place $(touch broken)/modeling/my place/v1/rt/simple/a.xml").exists()
    assert not list(tmp_path.rglob("broken"))
