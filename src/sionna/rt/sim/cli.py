"""The command line of the simulation: make and check jobs, run them, and use the results.

    python -m sionna.rt.sim <command> --help
    python <path>/sim/cli.py <command> --help      the same without installing anything; commands that trace no rays
                                                   then start at once and need no Mitsuba

Answers for people go to stdout as text, `options` and `describe` answer in JSON. Exit code 0: done, or passed; 1: refused, or
not passed; 2: `doctor` wants somebody to look; 3: another process is writing the folder; 75: a run was paused.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

SIM = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------------------------ run as a file
class _Later(types.ModuleType):
    """Stands for sionna.rt until one of its own names is used, and then becomes it. Its parts can be imported before that,
    so a command that traces no rays never loads Mitsuba."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self.__class__ = types.ModuleType
        self.__spec__.loader.exec_module(self)
        return getattr(self, name)


def _stand_alone():
    """Make sionna.rt.sim importable from this folder when cli.py is started as a file."""
    for name, folder, kind in (("sionna", SIM.parents[1], types.ModuleType), ("sionna.rt", SIM.parent, _Later)):
        spec = importlib.util.spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
        module = kind(name)
        module.__spec__, module.__path__, module.__file__, module.__package__ = spec, [str(folder)], spec.origin, name
        sys.modules[name] = module
    sys.modules["sionna"].rt = sys.modules["sionna.rt"]


if not __package__:                    # also in the processes that a command starts, which load this file again
    _stand_alone()

from sionna.rt.sim.data.exportlock import BUSY, Busy  # noqa: E402
from sionna.rt.sim.data.jobspec import Job, JobError  # noqa: E402
from sionna.rt.sim.data.site import SiteError  # noqa: E402



# ------------------------------------------------------------------------------------------------ jobs
def options(a):
    from sionna.rt.sim.data.options import options as choices
    print(json.dumps(choices()))


def fields(a):
    from sionna.rt.sim.data.fields import FIELDS, in_words
    kinds = {"static": "still scenes only", "tracked": "moving scenes only", "both": ""}
    chosen = [f for f in FIELDS if (a.all or not f["expert"]) and f["path"].startswith(a.prefix or "")]
    if not chosen:
        raise JobError(f"no field begins with {a.prefix!r}" + ("" if a.all else "; --all shows the rarely changed ones too"))
    for f in chosen:
        limits = [f"default {json.dumps(f['default'])}"] if f["default"] is not None else []
        limits += [f"one of {', '.join(in_words(f))}"] if f["choices"] else []
        limits += [f"{f['min'] if f['min'] is not None else '...'} to {f['max'] if f['max'] is not None else '...'}"] if (f["min"], f["max"]) != (None, None) else []
        limits += [f"recommended {f['good'][0]:g} to {f['good'][1]:g}"] if f["good"] else []
        print(f"{f['path']}  ({'; '.join([*limits, f['unit'], kinds[f['for']]]).replace('; ;', ';').strip('; ')})\n    {f['label']}. {f['what']}" + (f"\n    {f['risk']}" if f["risk"] else ""))


def new(a):
    from sionna.rt.sim.data.site import site_scene
    scene = {"file": a.scene} if a.scene else site_scene()
    if a.kind == "still":
        job = Job.new_still(a.name, json.loads(a.points) if a.points else a.users or "", scene)
    else:
        job = Job.new_moving(a.name, a.world, *a.window, scene)
    for given in a.set or []:
        path, _, text = given.partition("=")
        _put(job.fields, path, text)
    _save(job.fitted(), a.out, a.overwrite)


def _put(at: dict, path: str, text: str):
    """Set a field by its dotted path to a value written as JSON or, failing that, to the text itself."""
    *above, last = path.split(".")
    for key in above:
        at = at.setdefault(key, {})
    try:
        at[last] = json.loads(text)
    except ValueError:
        at[last] = text


def _read_job(source: str, fit: bool) -> Job:
    """The job in a file, or on stdin for "-"."""
    try:
        job = Job(json.loads(sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")))
    except (OSError, ValueError) as e:
        raise JobError(f"cannot read the job: {e}") from None
    return job.fitted() if fit else job


def save(a):
    _save(_read_job(a.job, a.fit), None, a.overwrite)


def _save(job: Job, out, overwrite: bool):
    path = job.save(out, overwrite)
    print(f"wrote {path}")
    for r in job.risks():
        print("careful: " + r)
    print(_cost(job.estimate()))


def _cost(e: dict) -> str:
    from sionna.rt.sim.engine.progress import duration
    some = lambda n, what: f"{n} {what}{'' if n == 1 else 's'}"
    return f"{some(e['users'], 'user')}, {some(e['stations'], 'station')}: about {duration(e['seconds'])} on {e['on']}, {e['bytes'] / 1e9:.2f} GB" + (
        f"; users in {some(e['buildings'], 'building')} make it {e['times']:g} times as long" if "times" in e else "")


def describe(a):
    job = _read_job(a.job, a.fit)
    problems = job.mistakes()

    def known(what):
        """An answer that a mistake in the job may make impossible."""
        try:
            return what()
        except (JobError, OSError, KeyError, TypeError, ValueError, AttributeError):
            return None
    links = None if job.moving else known(job.links)
    stations = known(job.stations)
    count = known(lambda: job.estimate(len(a.gpu))) if not problems else None
    print(json.dumps({
        "job": job.fields, "problems": problems, "advice": [] if problems else job.risks(), "estimate": count,
        "site": known(lambda: job["site"]), "scene_folder": known(lambda: str(job.scene_xml().parent)), "stations": stations,
        "users": None if links is None else list({l["ue"]: l["position"] for l in links}.values()),
        "buildings": known(lambda: _open_buildings(job)),
        "wall_db": known(lambda: _wall_db(job)), "indoors": known(lambda: _indoors(job, links)),
        "links": len(links) if links is not None else known(lambda: _links_of_moving(job))}))


def _open_buildings(job: Job) -> list | None:
    houses = job.houses()
    return None if houses is None else houses.to_dicts()


def _wall_db(job: Job) -> dict | None:
    """The loss of an outer wall of each kind at the job's carrier, without what is lost inside and without the differences between rooms."""
    from sionna.rt.sim.propagation.walls import KINDS, wall_loss_db
    return None if job["buildings"] is None else {kind: round(wall_loss_db(kind, job["system.carrier_hz"]), 2) for kind in KINDS}


def _indoors(job: Job, links: list | None) -> list | None:
    """Who is in a building that the job opens: [{user, building, floor, walls}]. A user of a still scene is named by its place among the users,
    one of a moving scene by its number in the world, and is where it is at the start of the window."""
    houses = job.houses()
    if houses is None:
        return []
    if not job.moving:
        return [{"user": k, **{w: l[w] for w in ("building", "floor", "walls")}} for k, l in enumerate({l["ue"]: l for l in links}.values()) if "building" in l]
    if job["world.kind"] == "generated":
        from sionna.rt.sim.data.users import Trajectories
        users = Trajectories(job.root / f"channels/{job.site()}/worlds/{job['world.id']}/data").users(job["window.start_ms"])
        ids, position = users.ids, users.position
    else:
        from sionna.rt.sim.world.world import load_world
        ids, position, *_ = load_world(job["world"]).ue_state(job["window.start_ms"])
    return [{"user": int(u), "building": houses[k].name, "floor": int(p[2] // houses[k].storey_m) + 1, "walls": houses[k].kind}
            for u, p, k in zip(ids, position, houses.at(position)) if k >= 0 and (not job["ues"] or int(u) in job["ues"])]


def _links_of_moving(job: Job) -> int:
    from sionna.rt.sim.data.estimate import count
    users, stations = count(job)
    return users * stations


def users(a):
    from sionna.rt.sim.data.files import write_json
    from sionna.rt.sim.data.site import site_id, site_root
    from sionna.rt.sim.world.points import dropped_users, strongest_probes, user_links
    out = site_root() / (a.out or f"channels/{site_id()}/links_v1.json")
    if out.exists():
        raise ValueError(f"{out} exists; name another file with --out")
    made = dropped_users(a.drop, a.indoor, a.seed) if a.drop else strongest_probes(per_station=a.strongest) if a.strongest else user_links(classes=tuple(a.on))
    write_json(out, made)
    print(f"wrote {out}: {len(made['probes'])} links of {len(made['base_stations'])} stations")


def world(a):
    from sionna.rt.sim.data.options import world as about
    from sionna.rt.sim.world.gen.generate import generate
    from sionna.rt.sim.world.generated import world_data, worlds_folder
    source = Path(a.world) if Path(a.world).suffix == ".yaml" else worlds_folder() / f"{a.world}.yaml"
    if a.add or a.based_on:
        from sionna.rt.sim.world.gen.generate import describe_new
        describe_new(source, a.based_on, [json.loads(one) for one in a.add or []])
    generate(source)
    w = about(world_data(source.stem).parent)
    print(f"{w['id']}: {w['duration_ms']} ms, {len(w['users'])} users, " + ", ".join(f"{n} {kind}" for kind, n in w["bodies"].items()))
    if a.replay:
        from sionna.rt.sim.world.gen.replay import write_replay
        print(f"wrote {write_replay(world_data(source.stem), source.stem)}")


# ------------------------------------------------------------------------------------------------ running
def run(a):
    if a.gpu:                          # before anything loads Dr.Jit, which reads this once; other cards get processes of their own
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu[0]) if len(a.gpu) == 1 else "-1")      # with several, this process leads and needs none
    from sionna.rt.sim.api import Paused, Simulation
    from sionna.rt.sim.engine.run import FINISHED, PAUSED
    try:
        Simulation(a.job).run(a.out, a.gpu)
        code = FINISHED
    except Paused:
        code = PAUSED
    print(Path(a.out, "summary.log").read_text(encoding="utf-8").splitlines()[-1])
    return code


def trial(a):
    from sionna.rt.sim.engine.trial import serve
    serve()


# ------------------------------------------------------------------------------------------------ steering a run (sim/steer)
def start(a):
    from sionna.rt.sim.steer import start as begin
    return _answered(begin(a.job, a.gpu, a.projects, a.tries, a.anyway), a.json)


def pause(a):
    from sionna.rt.sim.steer import pause as ask
    return _answered(ask(a.project), a.json)


def resume(a):
    from sionna.rt.sim.steer import resume as go_on
    return _answered(go_on(a.project, a.gpu, a.anyway), a.json)


def stop(a):
    from sionna.rt.sim.steer import stop as end
    return _answered(end(a.project), a.json)


def _answered(answer: dict, as_json: bool) -> int:
    from sionna.rt.sim.data.files import strict
    if as_json:
        print(json.dumps(strict(answer)))
    else:
        print(f"{answer['project']}: {answer['says']}", file=sys.stdout if answer["ok"] else sys.stderr)
    return answer["code"]


def status(a):
    from sionna.rt.sim.data.files import strict
    from sionna.rt.sim.steer import status as look
    records = look(a.folder)
    if a.json:
        return print(json.dumps(strict({"projects": records})))
    for r in records:
        on = f" on card{'s' * (len(r['cards']) > 1)} {', '.join(map(str, r['cards']))}" if r["cards"] and "stop" in r["can"] else ""
        print(f"{r['name']:<24} {r['state']:<10}{on} {r['headline']}" + "".join(f"\n{'':<25}careful: {w}" for w in r["warnings"]))
    if not records:
        print(f"no project in {a.folder}")


def cards(a):
    from sionna.rt.sim.data.files import strict
    from sionna.rt.sim.steer import cards as look
    found = look(a.projects)
    if a.json:
        return print(json.dumps(strict({"cards": found})))
    for c in found:
        ours = f"; {', '.join(r['name'] for r in c['runs'])}" if c["runs"] else ""
        print(f"{c['index']}  {c['name']}  {c['free'] / 1e9:.1f} of {c['total'] / 1e9:.1f} GB free, works {c['busy']:.0%} of the time, {len(c['programs'])} programs{ours}")
    if not found:
        print("nvidia-smi does not answer: no NVIDIA card, or no driver")


def _card_list(text: str) -> list[int]:
    """Cards as they are given on the command line: 0 or 0,1."""
    return [int(c) for c in text.split(",")]


# ------------------------------------------------------------------------------------------------ after a run
def check(a):
    from sionna.rt.sim.data.project import is_project
    failed = 0
    for path in map(Path, a.paths):
        if path.is_file():
            failed += _check_job(path, a.same_as)
        elif is_project(path):
            failed += _check_project(path, a.quick)
        elif (path / "run.json").exists():
            failed += _check_run(path, a)
        else:
            print(f"{path}: neither a job file, nor a run folder (run.json), nor a project (.rtviewer)")
            failed += 1
    return 1 if failed else 0


def _told(what, problems: list, notes=()) -> bool:
    """Print the outcome of one check; True if there are problems."""
    print(f"{what}: " + ("OK" if not problems else f"{len(problems)} problem(s)"))
    for line in [*("  - " + p for p in problems), *("  careful: " + n for n in notes)]:
        print(line)
    return bool(problems)


def _check_job(path: Path, same_as: str | None) -> bool:
    try:
        job = _read_job(str(path), False)
        problems = job.mistakes()
        if same_as and not problems:
            problems = [f"it is not the job of {same_as}: they differ in {', '.join(d)}" for d in [_read_job(same_as, False).differences(job)] if d]
    except JobError as e:
        return _told(path, [str(e)])
    return _told(path, problems, [] if problems else job.risks())


def _check_project(path: Path, quick: bool) -> bool:
    from sionna.rt.sim.data.project import project_problems
    return _told(path.name, project_problems(path, quick))


def _check_run(path: Path, a) -> bool:
    from sionna.rt.sim.data.check import check_run, write_curves
    if a.series:
        write_curves(path)
        print(f"{path}: check/series.npz written; pack the project again to renew its checksums")
        return False
    r = check_run(path, gpu=not a.no_gpu, samples=a.samples, diffuse_samples=a.diffuse_samples)
    print(f"{r['name']}: {r['verdict']} (" + ", ".join(f"{k} {c['verdict']}" for k, c in r["checks"].items()) + f"); see {path / 'check' / 'SUMMARY.md'}")
    return r["verdict"] != "pass"


def doctor(a):
    from sionna.rt.sim.data.files import strict
    from sionna.rt.sim.supervise import judge
    from sionna.rt.sim.supervise.report import EXIT_CODE
    report = judge(a.path, a.gpu, a.projects, a.trying)
    print(json.dumps(strict(report.to_dict())) if a.json else report.text())
    return EXIT_CODE[report.verdict]


def brief(a):
    from sionna.rt.sim.supervise.agent import page
    print(page(a.job, a.server, a.gpu, a.projects, a.here, a.remote))


def pack(a):
    from sionna.rt.sim.data.project import pack_project
    if a.public:
        from sionna.rt.sim.data.publish import public_copy
        public_copy(a.project, a.public)
        return print(f"copied {a.project} to {a.public}, without names of computers and people and without places of files")
    r = pack_project(a.project, a.job, a.run)
    print(f"packed {a.project} ({r['kind']}, {len(r['run_files'])} run files, {sum(v[0] for v in r['run_files'].values()) / 2 ** 20:.0f} MiB)")


def export(a):
    from sionna.rt.sim.data.export import export_run, try_export
    from sionna.rt.sim.data.project import run_of
    run, request = run_of(a.run), json.loads(Path(a.request).read_text(encoding="utf-8"))
    if a.test:
        t = try_export(run, request, a.out)
        per = sum(t["link_tick_s"].values()) / len(t["link_tick_s"])
        return print(f"wrote {Path(a.out) / 'test.json'}: {t['load_s']:.1f} s to start, then {per * 1000:.1f} ms per link and time")
    r = export_run(run, request, a.out)
    print(f"{a.out}: {r['status']}, {r.get('seconds', 0):.0f} s, {r.get('bytes', 0) / 2 ** 20:.0f} MiB" + "".join(f"\ncareful: {w}" for w in r["warnings"]))


def compare(a):
    from sionna.rt.sim.data.compare import compare_runs, same_as_repeat
    from sionna.rt.sim.data.project import run_of
    how = dict(passes=tuple(a.passes), samples=a.samples, device=a.device, unfinished=a.unfinished)
    difference = compare_runs(run_of(a.reference), run_of(a.run), **how)
    print(difference.text())
    if a.repeat is None:
        return 0
    repeat = compare_runs(run_of(a.reference), run_of(a.repeat), **how)
    print(repeat.text())
    return 1 if _told("no worse than the repeat", same_as_repeat(difference, repeat)) else 0


# ------------------------------------------------------------------------------------------------ the parser
def _parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="sim", description=__doc__.split("\n\n")[0], epilog="Jobs, scenes and worlds belong to a site: run from inside its "
                                  "folder (the one with .rtsite), or set RT_SITE_ROOT. A job on a scene of Sionna itself needs none.")
    commands = top.add_subparsers(dest="command", required=True, metavar="<command>")

    def command(work, help_: str, more: str = ""):
        p = commands.add_parser(work.__name__, help=help_, description=help_[0].upper() + help_[1:] + ". " + more, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.set_defaults(work=work)
        return p

    p = command(new, "write a new job file with every production setting", "Edit the file, or set fields here:\n\n"
                "  sim new still first --scene simple_street_canyon --points '[[-10, 0, 1.5]]' --out first.json \\\n"
                "      --set 'stations=[{\"name\": \"A\", \"position\": [-33, 11, 32], \"azimuth_deg\": 0, \"downtilt_deg\": 20}]'\n"
                "  sim new still square --users channels/x/links.json --set part='[0, 100]'\n"
                "  sim new moving crowd --world crowd_A --window 0 2000 --set solve_ms=0.5")
    p.add_argument("kind", choices=["still", "moving"])
    p.add_argument("name", help="names the run and its project")
    p.add_argument("--scene", help="a scene of Sionna or an XML file [the current scene of the site]")
    p.add_argument("--users", help="still: file with the users, relative to the site folder")
    p.add_argument("--points", help="still: users placed by hand, as JSON: [[x, y, z], ...]")
    p.add_argument("--world", help="moving: id of a world of the site")
    p.add_argument("--window", type=int, nargs=2, default=(0, 1000), metavar=("START_MS", "STOP_MS"), help="moving: the simulated time [0 1000]")
    p.add_argument("--set", action="append", metavar="FIELD=VALUE", help="set any field, for example pass1.max_depth=5; may be repeated")
    p.add_argument("--out", help="where to write the file [jobs/static/ or jobs/track/ of the site]")
    p.add_argument("--overwrite", action="store_true", help="replace the job file if it is there")

    p = command(fields, "explain the fields of a job file")
    p.add_argument("prefix", nargs="?", help="only fields that begin with this, for example pass1 or solve_ms")
    p.add_argument("--all", action="store_true", help="show the rarely changed ones too")

    command(options, "what this site offers for a new job, as JSON")

    for work, help_ in ((describe, "what a job means: mistakes, risks, hours and disk, stations and users, as JSON"), (save, "check a job and put it in its place in the site")):
        p = command(work, help_)
        p.add_argument("job", help="job file, or - for stdin")
        p.add_argument("--fit", action="store_true", help="first move the spacings that depend on discovery_ms to values that fit it")
        if work is describe:
            p.add_argument("--gpu", type=_card_list, default=[0], metavar="N[,N]", help="graphics cards that share the work, for the time it takes [0]")
        if work is save:
            p.add_argument("--overwrite", action="store_true", help="replace the job file if it is there")

    p = command(users, "place users on the streets of a site and write a users file", "By default every point of the sidewalks with every station. Needs a GPU.")
    p.add_argument("--out", help="file, relative to the site folder [channels/<site>/links_v1.json]")
    p.add_argument("--on", nargs="+", default=["sidewalk"], choices=["sidewalk", "road"], help="where users may be [sidewalk]")
    p.add_argument("--strongest", type=int, metavar="N", help="instead: N users per station, drawn from those it serves best")
    p.add_argument("--drop", type=int, metavar="N", help="instead: N users at random, as 3GPP TR 38.901 drops them, a part of them inside buildings; needs no GPU")
    p.add_argument("--indoor", type=float, default=0.8, metavar="SHARE", help="with --drop: the share of users inside buildings [0.8]")
    p.add_argument("--seed", type=int, default=0, help="with --drop: another number gives other users [0]")

    p = command(world, "make a world of moving people and cars for a site", "It is described in channels/<site>/worlds/<world>.yaml.")
    p.add_argument("world", help="its id, or the path of the YAML file")
    p.add_argument("--add", action="append", metavar="BODY", help="write the YAML file first, with this body in it, as JSON; may be repeated. A user on a floor: "
                   """'{"class": "standing", "asset_id": "adult", "carries_ue": true, "building": "hall", "floor": 3, "at": [12, 7]}'. A user in a car: """
                   """'{"class": "car", "asset_id": "suv", "carries_ue": true, "at": [3, -40], "heading_deg": 90, "speed_mps": 8}'""")
    p.add_argument("--from", dest="based_on", metavar="WORLD", help="with everything that this world has")
    p.add_argument("--replay", action="store_true", help="also write a page that shows it from above")

    p = command(run, "run a job on the graphics cards of this computer", "If the folder holds an unfinished run of the same job, it goes on; a finished one is left as it is, and a run of another job is refused. To pause a run, create a file named PAUSE in its folder.")
    p.add_argument("job", help="job file")
    p.add_argument("out", help="run folder")
    card = dict(type=_card_list, metavar="N[,N]")
    p.add_argument("--gpu", help="graphics cards, as nvidia-smi counts [the first of CUDA_VISIBLE_DEVICES, else the first there is]", **card)

    p = command(start, "start a job with nobody watching: run, check, pack, judge", "It asks the doctor, starts the work in the background, and returns at once. The work goes on when you log out. The project is made at "
                "FOLDER/<name of the job>/; if it holds a part of this job already, that goes on. Exit code 1: the doctor objects, and nothing was started; 3: it is under way already.")
    p.add_argument("job", help="job file")
    p.add_argument("--gpu", default=[0], help="graphics cards, as nvidia-smi counts [0]", **card)
    p.add_argument("--projects", default="~/rt_projects", metavar="FOLDER", help="the folder in which the project is made [~/rt_projects]")
    p.add_argument("--tries", type=int, default=6, metavar="N", help="start the run at most this often if it breaks [6]")
    p.add_argument("--anyway", action="store_true", help="start although the doctor says ATTENTION and advises to wait")

    q = command(pause, "let a run save its state and free the card", "It ends after the step at hand; `sim status` says when. `sim resume` goes on from there, or calls the pause off if it has not come yet.")
    q.add_argument("project", help="project or run folder")

    r = command(resume, "go on with a project that was paused, stopped or cut off", "It asks the doctor and goes on from the last checkpoint, in the background.")
    r.add_argument("project", help="project folder")
    r.add_argument("--gpu", help="other graphics cards than before", **card)
    r.add_argument("--anyway", action="store_true", help="although the doctor says ATTENTION and advises to wait")

    s = command(stop, "end a run now", "Only its own processes are ended. What the last checkpoint holds stays, and `sim resume` goes on from there.")
    s.add_argument("project", help="project or run folder")

    t = command(status, "how a project is, or every project in a folder", "Fast, and without a look at all files: the doctor is the one who looks at everything.")
    t.add_argument("folder", nargs="?", default="~/rt_projects", help="project, run, or folder of projects [~/rt_projects]")

    c = command(cards, "the graphics cards of this computer: free memory, load, and which runs are on them")
    c.add_argument("--projects", default="~/rt_projects", metavar="FOLDER", help="where to look for runs [~/rt_projects]")
    for one in (p, q, r, s, t, c):
        one.add_argument("--json", action="store_true", help="the answer as JSON")

    p = command(check, "check a job file, a finished run or a project", "It looks at what it is given. The result of a run goes to its folder check/.")
    p.add_argument("paths", nargs="+", metavar="path")
    p.add_argument("--same-as", metavar="JOB", help="job: also compare it with this job file; they must give the same result")
    p.add_argument("--no-gpu", action="store_true", help="run: leave out what solves paths again")
    p.add_argument("--series", action="store_true", help="run: only write its curves over time")
    p.add_argument("--samples", type=int, default=16, help="run: links and times that are solved again [16]")
    p.add_argument("--diffuse-samples", type=int, default=4, help="run: previews that are solved again [4]")
    p.add_argument("--quick", action="store_true", help="project: compare the sizes of files only, not their SHA-256")

    p = command(doctor, "say whether all is well with a job, a project or a run, and what to do next", "It says one word and changes nothing:\n\n"
                "  READY      exit code 0   a job that can start here now\n"
                "  RUNNING    exit code 0   under way, and as it should be\n"
                "  SOUND      exit code 0   finished, complete, and every check passed\n"
                "  ATTENTION  exit code 2   it goes on, or could, but someone should look\n"
                "  FAILED     exit code 1   it stopped, it is broken, or a check failed")
    p.add_argument("path", help="job file, project folder or run folder")
    p.add_argument("--json", action="store_true", help="the same as JSON: {verdict, what, points: [{what, state, says, do}], next, may_start, progress, links}")
    p.add_argument("--gpu", default=[0], help="job: the cards it is to run on, as nvidia-smi counts [0]", **card)
    p.add_argument("--projects", default="~/rt_projects", metavar="FOLDER", help="job: the folder in which its project will be made [~/rt_projects]")
    p.add_argument("--try", action="store_true", dest="trying", help="job: also run the physics tests of this installation on that card")

    p = command(brief, "print a page for an AI agent that is to start a job, watch it and bring back the result", "Every command on it is complete. Give the page to the agent as its task.")
    p.add_argument("job", help="job file")
    p.add_argument("--server", metavar="NAME", help="the computer that is to run it, as ssh knows it")
    p.add_argument("--here", action="store_true", help="instead: this computer runs it")
    p.add_argument("--gpu", default=[0], help="the cards, as nvidia-smi counts [0]", **card)
    p.add_argument("--projects", default="~/rt_projects", metavar="FOLDER", help="folder for the project on that computer [~/rt_projects]")
    p.add_argument("--remote", default="", metavar="FOLDER", help="folder on the server for the engine and the site, below the home [the home itself]")

    p = command(pack, "make a finished run a project: a folder that can be viewed, checked and exported from anywhere", "Packing again renews all but the run, code/ and exports/.")
    p.add_argument("project", help="project folder")
    p.add_argument("job", nargs="?", help="job file that made the run [the project's job.json, or the one in the run]")
    p.add_argument("--run", help="run folder to copy in first")
    p.add_argument("--public", metavar="FOLDER", help="instead, copy the project to this folder without names of computers and people and without places of files")

    p = command(export, "write channels and paths of a run into files", "The request is a JSON file, for example {\"links\": [0], \"t0_ms\": 0, \"t1_ms\": 100}.")
    p.add_argument("run", help="folder of a run, or of the project that holds it")
    p.add_argument("request", help="request file")
    p.add_argument("out", help="folder for the export; a stopped export is continued")
    p.add_argument("--test", action="store_true", help="do a small piece only and write test.json: what the whole would take")

    p = command(compare, "how far two runs of the same links agree")
    p.add_argument("reference", help="folder of a run, or of the project that holds it")
    p.add_argument("run", help="the same for the run that is compared with it")
    p.add_argument("--repeat", help="another run of the reference's code: is the run no further from the reference than this one? (exit code 1: it is)")
    p.add_argument("--unfinished", action="store_true", help="also take runs that did not come to their end, as far as both go")
    p.add_argument("--samples", type=int, default=8, help="times compared [8]")
    p.add_argument("--passes", type=int, nargs="+", default=[1, 3], choices=[1, 2, 3], help="1 reflections and diffraction, 2 diffuse, 3 transmission [1 3]")
    p.add_argument("--device", default="numpy", choices=["numpy", "cpu", "cuda"], help="where channels are computed [numpy]")

    p = command(trial, "serve single instants to the viewer", "Reads one request per line on stdin and answers with one line each.")
    p.add_argument("--serve", action="store_true", required=True)
    return top


def main(argv=None) -> int:
    """Run one command; returns the exit code."""
    if "SIM_PARENT" in os.environ:     # started by a pipeline or by another process of ours
        from sionna.rt.sim.processes import end_with_parent
        end_with_parent()
    words = sys.argv[1:] if argv is None else argv
    try:
        if words[:1] == ["pipeline"]:  # what `start` leaves running, and nobody types
            from sionna.rt.sim.steer.pipeline import work
            return work(Path(words[1]))
        if words[:1] == ["card"]:      # one card of a run on several (engine/crew.py)
            from sionna.rt.sim.engine.crew import serve_card
            return serve_card() or 0
        a = _parser().parse_args(words)
        return a.work(a) or 0
    except Busy as e:
        print(e, file=sys.stderr)
        return BUSY
    except (ValueError, OSError, SiteError) as e:             # what the functions refuse, and files that are not there
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
