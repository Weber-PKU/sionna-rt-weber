"""A copy of a project for the public: the same run and exports, and nothing that tells where and by whom it was made."""
import json
import os

import numpy as np
import pytest
from small_runs import moving_run
from test_after_a_run import finished_still

from sionna.rt.sim.data import publish
from sionna.rt.sim.data.check import check_run
from sionna.rt.sim.data.export import export_run
from sionna.rt.sim.data.files import read_json
from sionna.rt.sim.data.project import ProjectError, pack_project, project_problems
from sionna.rt.sim.data.publish import NotClean, public_copy, search
from sionna.rt.sim.data.run import Run

HOST, REQUEST = "lab-pc-7", {"links": [0], "device": "numpy"}


@pytest.fixture
def packed(tmp_path):
    """A project that names a computer and folders wherever one does."""
    run, project = finished_still(tmp_path / "s"), tmp_path / "p" / "s"
    for name in ("run.json", "meta.json"):
        (run / name).write_text(json.dumps({**read_json(run / name), "host": HOST}))
    (run / "job.json").write_text(json.dumps({"name": "s", "site": "x", "note": "a try", "server_alias": HOST}))
    check_run(run), pack_project(project, run=run), export_run(project / "runs/x/s", REQUEST, project / "exports/first")
    (project / "exports/first/export.log").write_text(f"on {HOST}"), (project / "pipeline.log").write_text(f"== RUNNING on {HOST}"), (project / "STATUS").write_text("DONE")
    return project


def everything(folder) -> bytes:
    return b"".join(f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file())


def test_a_public_copy_is_the_same_run_without_names_and_places(packed, tmp_path):
    before = everything(packed)
    assert HOST.encode() in before and str(tmp_path).replace("\\", "\\\\").encode() in before
    public_copy(packed, tmp_path / "public")
    text = everything(tmp_path / "public").lower()
    assert HOST.encode() not in text and tmp_path.name.encode().lower() not in text and not (tmp_path / "public/pipeline.log").exists() and everything(packed) == before
    assert project_problems(tmp_path / "public") == [] and "server" not in read_json(tmp_path / "public/PROVENANCE.json")
    a, b = Run.open(packed / "runs/x/s"), Run.open(tmp_path / "public/runs/x/s")
    assert a.identity == b.identity and np.array_equal(a.channel(0), b.channel(0))
    assert export_run(b.folder, REQUEST, tmp_path / "public/exports/first")["status"] == "done"                 # it still belongs to this run
    assert "a try" in (tmp_path / "public/README.md").read_text(encoding="utf-8")


@pytest.mark.slow
@pytest.mark.parametrize("secret, says", [("made in /home/somebody/runs", "/home/somebody in"), ("see D:/work/secret", "D:/work in"), ("ask me@example.org", "me@example.org in"),
                                          (f"by {HOST}", f"{HOST} in"), ("at 192.168.1.20", "192.168.1.20 in")])
def test_what_still_tells_something_stops_the_copy(packed, tmp_path, secret, says):
    job = packed / "job.json"
    job.write_text(json.dumps({**read_json(job), "note": secret})), pack_project(packed)
    with pytest.raises(NotClean, match=says):
        public_copy(packed, tmp_path / "public")
    assert not (tmp_path / "public").exists() and not list(tmp_path.glob("public*"))


def test_a_project_that_is_not_sound_or_a_folder_in_use_is_refused(packed, tmp_path):
    (tmp_path / "there").mkdir()
    with pytest.raises(ProjectError, match="exists"):
        public_copy(packed, tmp_path / "there")
    (packed / "rtlib" / "synth.py").write_text("changed")
    with pytest.raises(ProjectError, match="is not sound: changed since packing: rtlib/synth.py"):
        public_copy(packed, tmp_path / "public")


def test_the_search_reads_names_and_texts_and_leaves_numbers_alone(tmp_path):
    (tmp_path / f"{HOST}.txt").write_text("nothing")
    np.savez(tmp_path / "numbers.npz", x=np.frombuffer(b"C:/Users/a /home/b " * 40, np.uint8))
    np.savez(tmp_path / "texts.npz", names=np.array(["wall", "/home/b/wall.ply"]))
    (tmp_path / "mesh.ply").write_bytes(b"ply\ncomment from E:\\scenes\\one\nend_header\n" + b"/home/b" * 9)
    (tmp_path / "fine.md").write_text("https://example.org/home/page, worlds/<id>/data/x.json, sim/data/run.py, sionna-rt-weber, 2.2.1+weber.4, a/b, 10.3 degrees, x: /y")
    found = {name: what for name, what in search(tmp_path, {HOST})}
    assert set(found) == {f"{HOST}.txt", "texts.npz", "mesh.ply"} and found["texts.npz"] == "/home/b"
    (tmp_path / "code").mkdir(), (tmp_path / "code/a.py").write_text("# after Anna, who measured it"), (tmp_path / "note.txt").write_text("by Anna")
    assert [name for name, what in search(tmp_path, set(), {"anna"}) if what.lower() == "anna"] == ["note.txt"]
    if os.name != "nt":
        (tmp_path / "link").symlink_to("/etc")
        assert ("link", "a link to another place") in search(tmp_path, set())


def test_words_that_tell_nothing_are_no_secrets(tmp_path, monkeypatch):
    moving_run(tmp_path / "p/runs/x/m")
    monkeypatch.setattr(publish.socket, "gethostname", lambda: "Ubuntu"), monkeypatch.setattr(publish.getpass, "getuser", lambda: "root")
    (tmp_path / "p/PROVENANCE.json").write_text(json.dumps({"server": {"alias": "gpu-9", "project_dir": "/home/anna/p", "run_dir": "C:\\Users\\Bob\\p"}, "made_with": {"host": "ubuntu"}}))
    assert publish.private_words(tmp_path / "p") == ({"gpu-9"}, {"anna", "Bob"})
