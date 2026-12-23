"""The page for an agent: complete commands, right for this job, this site and that server."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_job import STILL, site  # noqa: F401 (site: the fixture)

from sionna.rt.sim import cli
from sionna.rt.sim.supervise import brief
from sionna.rt.sim.supervise.agent import REPOSITORY


@pytest.fixture
def job(site):  # noqa: F811
    (site / ".rtsite").write_text('{"site": "x", "name": "my_site", "scene": {"version": "v1"}}')
    file = site / "jobs/static/still.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({**STILL, "name": "still", "note": "a try\nin two lines", "probes": "channels/x/links_v1.json"}))
    return file


def commands(page: str) -> list[str]:
    return [line for block in re.findall(r"```bash\n(.*?)```", page, re.S) for line in block.splitlines()]


def test_the_page_for_a_server(job, site):  # noqa: F811
    page = brief(job, server="gpu-box", gpu=1)
    assert commands(page) == [
        f"bash {REPOSITORY.as_posix()}/scripts/sync_server.sh gpu-box",
        "scp jobs/static/still.json gpu-box:my_site/jobs/static/still.json",
        "ssh gpu-box 'cd ~/my_site && ~/sionna-rt-weber/scripts/sim doctor jobs/static/still.json --gpu 1 --projects ~/rt_projects'",
        "ssh gpu-box 'cd ~/my_site && ~/sionna-rt-weber/scripts/sim start jobs/static/still.json --gpu 1 --projects ~/rt_projects'",
        "ssh gpu-box '~/sionna-rt-weber/scripts/sim doctor ~/rt_projects/still'",
        f"bash {REPOSITORY.as_posix()}/scripts/fetch_project.sh gpu-box '~/rt_projects/still'"]
    assert "a still scene, 2 stations x 3 users = 6 links" in page and "a try in two lines" in page and f"from `{site.resolve().as_posix()}`" in page
    assert not re.search(r"\{\w*\}", page) and len(page.splitlines()) < 90


def test_another_folder_on_the_server_and_a_job_from_elsewhere(job, tmp_path_factory):
    away = tmp_path_factory.mktemp("elsewhere") / "still.json"
    shutil.copy(job, away)
    page = "\n".join(commands(brief(away, server="gpu-box", projects="/data/projects/", remote="try/it")))
    assert "REMOTE=try/it bash " in page and f"scp {away.resolve().as_posix()} gpu-box:try/it/my_site/jobs/static/still.json" in page
    assert "cd ~/try/it/my_site && ~/try/it/sionna-rt-weber/scripts/sim doctor jobs/static/still.json --gpu 0 --projects /data/projects'" in page and "'/data/projects/still'" in page


def test_the_page_for_this_computer(job):
    page = brief(job, here=True, gpu=[0, 1])
    assert "sim start jobs/static/still.json --gpu 0,1 --projects" in page and "cards 0,1" in page
    assert "ssh" not in "".join(commands(page)) and "Nothing has to be fetched" in page and f"{REPOSITORY.as_posix()}/scripts/sim doctor ~/rt_projects/still" in page


def test_what_cannot_be_briefed_is_refused(job, tmp_path, capsys):
    for how in ({}, {"server": "a", "here": True}):
        with pytest.raises(ValueError, match="--server NAME, or --here"):
            brief(job, **how)
    job.write_text(json.dumps({**json.loads(job.read_text()), "pass1": {"max_dept": 3}}))
    assert cli.main(["brief", str(job), "--server", "a"]) == 1 and "max_depth" in capsys.readouterr().err


@pytest.mark.slow
def test_every_command_is_good_bash(job):
    if shutil.which("bash") is None:
        pytest.skip("no bash here")
    for line in commands(brief(job, server="gpu-box")):
        assert subprocess.run(["bash", "-n", "-c", line], capture_output=True).returncode == 0, line
        for path in re.findall(r"\S+/scripts/\w+\.sh", line.split("ssh ")[0]):
            assert Path(path).exists(), path


def test_a_folder_with_a_space_in_its_name(job):
    here, there = commands(brief(job, here=True, projects="~/my runs")), commands(brief(job, server="gpu-box", projects="/data/my runs"))
    assert here[0].endswith("--projects ~/'my runs'") and here[-1].endswith("doctor ~/'my runs/still'")
    assert there[-1].endswith("fetch_project.sh gpu-box '/data/my runs/still'")
    if shutil.which("bash"):                                            # what the shell of the server gets is one word
        inner = subprocess.run(["bash", "-c", there[2].replace("ssh gpu-box", "printf %s", 1)], capture_output=True, text=True).stdout
        assert inner.endswith("--projects '/data/my runs'")
