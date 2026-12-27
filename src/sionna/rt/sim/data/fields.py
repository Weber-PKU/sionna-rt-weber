"""Every field a job file can hold: what it is called, what it means, its default, its limits, and from where on it gets risky.

This table is the only place where these are written. The check of a job, the command line, the viewer's page and the manual
all read it. FIELDS holds one record per field:

    path          "max_depth" of the first pass is "pass1.max_depth"
    label         its name in plain words, which the page and every message use
    kind          number, integer, bool, choice, text, list or object
    for           "static" (still scenes), "tracked" (moving scenes) or "both"
    default       what a new job is written with, and what applies when the field is left out (exceptions: LEFT_OUT)
    unit          "" for a plain number
    min, max      values outside are refused; None: no limit
    good          [from, to], the range we recommend; None where any value is as good
    risky_below, risky_above    values beyond are accepted but named, with `risk`; for a bool, false counts as 0
    choices       the values of a choice, or those a list may hold
    words         the choices in plain words, in the same order; None where the values say it themselves
    expert        True: rarely changed
    what, risk    one or two sentences each

    default(path)       the default of a field
    given(job, path)    the value in a job, or what applies when it is left out
    mistakes(job)       fields that are unknown, of the wrong kind or outside their limits
    risks(job)          fields with a risky value

A message is one sentence for the reader of the page, who does not know the fields, and what to do about it. It ends with the
fields it is about in square brackets, for the reader of the job file: about().
"""
from __future__ import annotations

import difflib
import json
import math
from dataclasses import asdict

from .site import engine_version
from .tracing import GuardConfig, TraceConfig

SCS_HZ = [15e3, 30e3, 60e3, 120e3]
PATTERNS = ["iso", "dipole", "hw_dipole", "tr38901"]                 # of a job, which knows regular arrays only; antenna.py has more for afterwards
POLARIZATIONS = ["V", "H", "VH", "cross"]
SHEETS = {"glass_shelter": "panes of bus shelters", "vehicle_glass": "windows of vehicles", "vehicle_film_glass": "windows of vehicles with a film against the sun"}       # thin sheets of the material library
FIELDS: list[dict] = []


def _field(path: str, kind: str, scope: str, default, label: str, what: str, *, unit: str = "", min=None, max=None, good=None,
           risky_below=None, risky_above=None, choices=None, words=None, expert: bool = False, risk: str = ""):
    FIELDS.append({"path": path, "label": label, "kind": kind, "for": scope, "default": default, "unit": unit, "min": min, "max": max,
                   "good": good, "risky_below": risky_below, "risky_above": risky_above, "choices": choices, "words": words,
                   "expert": expert, "what": what, "risk": risk})


# ------------------------------------------------------------------------------------------------ the job itself
_field("name", "text", "both", None, "Name", "Names the run and its project folder: letters, digits, - and _.")
_field("note", "text", "both", "", "Note", "What this run is for, in your words.")
_field("site", "text", "both", None, "Site", "The site the scene belongs to; left out, the current one.", expert=True)
_field("server_alias", "text", "both", None, "Server", "Name by which ssh knows the machine that runs the job; kept with the project.", expert=True)
_field("sionna_rt", "text", "both", engine_version(), "Oldest engine", "The oldest engine that may run the job: the same version of Sionna RT, and the same or a "
       "later weber number.", expert=True)

# ------------------------------------------------------------------------------------------------ scene, stations, users
_field("scene.version", "text", "both", None, "Version of the scene", "Which export of the site's scene to use.")
_field("scene.file", "text", "both", None, "Scene file", "A scene of Sionna itself, such as simple_street_canyon, or an XML file, instead of a scene of the site; "
       "its surfaces keep their own materials.")
_field("scene.detail", "choice", "both", "simple", "Mesh detail", "How finely the scene is drawn. Simple leaves out features near or below a wavelength.",
       choices=["simple", "full"], expert=True)
_field("scene.clutter", "bool", "both", True, "Street furniture", "Metal posts, signs and the like stand in the scene.", expert=True)
_field("scene.rt_dir", "text", "both", "rt", "Variant of the meshes", "The folder of the scene that holds the meshes for ray tracing.", expert=True)
_field("library_version", "integer", "both", 4, "Material library", "Version of the library that gives every material its properties.", min=1, max=99, expert=True)
_field("material_overrides", "object", "both", None, "Changed materials", "Materials of the library that this run takes with other properties, such as "
       '{"brick_wall": {"scattering": {"S": 0.4, "K_x": 0.3, "pattern": "lambertian"}}}. A property given here replaces the whole of the library\'s.', expert=True)
_field("stations", "list", "both", None, "Stations",
       "Stations that transmit: names of the layout, or {name, position, azimuth_deg, downtilt_deg} for a moved or new one; left out, all of the layout. "
       'With "sectors": 3 a station has three panels, the first at azimuth_deg and the others 120 degrees further each, which are stations of their own in the run.')
_field("stations_file", "text", "tracked", None, "Stations file", "File with the stations, instead of the site's own.", expert=True)
_field("probes", "text", "static", None, "Users file", "File with the users of a still scene.")
_field("points", "list", "static", None, "Users placed by hand", "Users placed by hand, [x, y, z] in metres each, or {building, floor, at: [x, y]}, instead of a file; every one is traced to every station.")
_field("part", "list", "static", None, "Part of the users", "[k, n]: only every n-th user of each station, from the k-th on.", expert=True)
_field("max_users", "integer", "static", None, "Users per station, at most", "Of the users in the file, only so many of each station.", min=1, expert=True)
_field("world.kind", "choice", "tracked", "generated", "Movement", "Where the movement comes from: a generated world of the site, or straight tracks given in the job.",
       choices=["generated", "tracks", "static"], expert=True)
_field("world.id", "text", "tracked", None, "World", "The world: who moves where.")
_field("world.ue_orientation", "choice", "tracked", "random", "Orientation of the phones", "Drawn once per user, or along their way. It is put on after the tracing and "
       "changes no path.", choices=["random", "heading"], words=["any way", "facing ahead"])
_field("ues", "list", "tracked", None, "Users with links", "Users of the world that get links; the others stay in the scene as bodies. Left out, all.")

# ------------------------------------------------------------------------------------------------ time
_field("window.start_ms", "integer", "tracked", 0, "Start", "Where the simulated time begins in the world.", unit="ms", min=0)
_field("window.stop_ms", "integer", "tracked", 1000, "End", "Where the simulated time ends.", unit="ms", min=1)
_field("solve_ms", "number", "tracked", 1, "Time step", "Time step of the channel: every known path is solved this often. An export can take a coarser step, not a finer one.",
       unit="ms", min=0.05, good=[0.125, 1])
_field("discovery_ms", "integer", "tracked", 10, "Time between launches", "How often rays look for new paths; this decides most of the running time.", unit="ms", min=1,
       good=[5, 10], risky_above=20, risk="Paths that are strong for a moment, mostly off moving bodies, are missed or found late.")
_field("launch_max", "integer", "tracked", 1, "Launches at one time, at most", "While a launch still finds much that is new, another one with other rays follows it. "
       "Up to 4 at one time miss an eighth less power than one, for more than twice the launching time; launches from the users help much more.", min=1, max=16, good=[1, 4])
_field("launch_new_share", "number", "both", 0.03, "New power that calls for another launch", "A launch from a station or a user is repeated while it gives some link more "
       "than this share of its power through new paths, up to the number of launches allowed.", min=0, max=0.99, expert=True)
_field("user_launches", "integer", "both", 2, "Launches from each user, at most", "Rays start at the users as well, because they find edges that rays from a station hardly ever "
       "meet. The next one follows only while the last one found much that is new: so many in all in a still scene, and every 100 ms in a moving one. 0 turns them off.",
       min=0, max=16, good=[1, 4], risky_below=1, risk="Links in the shadow then miss about a fifth of their power in the median, and paths near people and trees are missing in the open as well.")
_field("vary_seed", "bool", "tracked", True, "New rays at every launch", "Send other rays at every launch, so that one finds what another misses.", expert=True, risky_below=1,
       risk="Every launch then sends the same rays, so what one misses all miss: about half the power of a link in the worst cases.")
_field("diffuse_discovery_ms", "integer", "tracked", 20, "Time between launches for diffuse paths", "How often rays look for surfaces that scatter.", unit="ms", min=1,
       good=[10, 20], risky_above=50, expert=True, risk="Scatterers on moving bodies are known at a launch only and are held until the next one.")
_field("lookahead_ms", "integer", "tracked", 200, "How far launches run ahead", "Rays look for paths this long before they are solved, so a path that one launch misses is "
       "filled in from a later one.", unit="ms", min=0, good=[100, 300], risky_below=100, expert=True, risk="Short-lived paths off moving bodies are then missing at their beginning.")
_field("keep_ms", "integer", "tracked", 1000, "How long a path stays in use", "A path stays in use this long after a launch last found it.", unit="ms", min=0, good=[500, 2000],
       risky_below=200, expert=True, risk="Weak paths that few launches hit drop out in between.")
_field("block_ms", "integer", "tracked", 500, "Simulated time per file", "The run is stored in files of this length.", unit="ms", min=1, expert=True)
_field("blockage", "choice", "tracked", "cut", "People and cars in the way", "Blocked at once, a path ends when a body touches it. Weakened gradually, it fades as the body comes "
       "closer, since waves bend around the body (3GPP TR 38.901, model B), and solving takes 1.8 times as long.", choices=["cut", "knife_edge"],
       words=["block the path at once", "weaken it gradually"])
_field("preview_ms", "integer", "tracked", 100, "Time between previews", "How often the strongest paths are kept with their points, for viewing.", unit="ms", min=1, expert=True)
_field("preview_top", "integer", "tracked", 500, "Paths in a preview", "The strongest paths of a link that a preview keeps, of each kind.", min=1, expert=True)
_field("preview_diffuse_share", "number", "tracked", 0.999, "Diffuse power in a preview", "A preview keeps diffuse paths up to this share of a link's power.", min=0, max=1, expert=True)
_field("preview_diffuse_min", "integer", "tracked", 100, "Diffuse paths in a preview, at least", "It keeps at least so many diffuse paths, whatever their power.", min=0, expert=True)
_field("preview_diffuse_max", "integer", "tracked", 5000, "Diffuse paths in a preview, at most", "It keeps at most so many diffuse paths.", min=1, expert=True)
_field("diffuse_batch", "integer", "tracked", 4, "Users per launch for diffuse paths", "Fewer users need less GPU memory.", min=1, max=64, expert=True)
_field("miss_alarm", "number", "tracked", 0.01, "Alarm from this share of late power", "Share of a link's power found too late from which the monitor raises an alarm.", min=0, max=1, expert=True)
_field("checkpoint_s", "number", "both", 300, "Time between safe points", "Work that a stop may lose at most, about.", unit="s", min=10, good=[60, 900], expert=True)
_field("progress_s", "number", "both", 300, "Time between summary lines", "How often a run writes down how far it is.", unit="s", min=1, good=[60, 900], expert=True)

# ------------------------------------------------------------------------------------------------ band and antennas
_field("system.carrier_hz", "number", "both", 3.5e9, "Carrier", "Materials have values of their own at 2.6, 3.5, 4.9, 7, 15 and 28 GHz; the last two are rough. Any other carrier takes what lies nearest.", unit="Hz", min=0.1e9, max=100e9)
_field("system.num_prb", "integer", "both", 106, "Resource blocks", "Width of the band; 106 at 15 kHz are 20 MHz.", min=1, max=275)
_field("system.scs_hz", "choice", "both", 15e3, "Subcarrier spacing", "A resource block has 12 subcarriers.", unit="Hz", choices=SCS_HZ)
_field("system.rbg_size", "integer", "both", 8, "Resource blocks per group", "The grid on which channels are given.", min=1, max=32)
_field("system.panel.num_rows", "integer", "both", 4, "Rows of the panel", "Elements above each other at a station.", min=1, max=64)
_field("system.panel.num_cols", "integer", "both", 8, "Columns of the panel", "Elements side by side at a station.", min=1, max=64)
_field("system.panel.vertical_spacing", "number", "both", 0.5, "Row spacing of the panel", "Distance between two rows.", unit="wavelengths", min=0.01, max=10, expert=True)
_field("system.panel.horizontal_spacing", "number", "both", 0.5, "Column spacing of the panel", "Distance between two columns.", unit="wavelengths", min=0.01, max=10, expert=True)
_field("system.panel.pattern", "choice", "both", "tr38901", "Elements of the panel", "How each element radiates: alike in all directions (iso), as a dipole, or as 3GPP TR 38.901 says.", choices=PATTERNS)
_field("system.panel.polarization", "choice", "both", "cross", "Polarisation of the panel", "Diffuse paths keep the polarisation and orientation they were traced with; all other "
       "paths take any antenna afterwards.", choices=POLARIZATIONS, words=["vertical", "horizontal", "vertical and horizontal", "a pair at 45 degrees either way"])
_field("system.ue.pattern", "choice", "both", "iso", "User's antenna", "How it receives, with the same choices as the elements of the panel.", choices=PATTERNS)
_field("system.ue.polarization", "choice", "both", "cross", "Polarisation of the user's antenna", "Put on after the tracing, to every path.", choices=POLARIZATIONS,
       words=["vertical", "horizontal", "vertical and horizontal", "a pair at 45 degrees either way"])
for _name, _default, _what in (("num_rows", 1, "Rows"), ("num_cols", 1, "Columns"), ("vertical_spacing", 0.5, "Row spacing"), ("horizontal_spacing", 0.5, "Column spacing")):
    _field(f"system.ue.{_name}", "integer" if _name.startswith("num") else "number", "both", _default, f"{_what} of the user's antenna",
           "Put on after the tracing. One element unless you say otherwise; Explore and Export take any antenna later.", min=1 if _name.startswith("num") else 0.01,
           max=16 if _name.startswith("num") else 10, unit="" if _name.startswith("num") else "wavelengths", expert=True)

# ------------------------------------------------------------------------------------------------ the three passes
_PASSES = {
    # pass: (what it finds, its settings where they differ from a plain launch, (good depths, risky below, risk), (good rays, risky below, risk))
    "pass1": ("main paths", {"max_depth": 6, "samples_per_src": 256_000_000, "seed": 7},
              ([5, 6], 5, "Links in the shadow of buildings lose paths they depend on."),
              ([256_000_000, 256_000_000], 256_000_000, "Fewer rays miss much more power and save little time.")),
    "pass2": ("diffuse paths", {"max_depth": 3, "samples_per_src": 4_000_000, "max_num_paths_per_src": 2_000_000, "los": False, "diffuse_reflection": True,
                                "diffraction": False, "specular_suffixes": True, "seed": 7},
              ([3, 3], 2, "Diffuse power is then underestimated."), ([4_000_000, 4_000_000], 1_000_000, "The diffuse field becomes a few strong samples.")),
    "pass3": ("paths through glass", {"max_depth": 5, "samples_per_src": 256_000_000, "refraction": True, "seed": 7},
              ([4, 6], 3, "Paths that cross a pane and reflect afterwards are missing."),
              ([256_000_000, 256_000_000], 256_000_000, "Fewer rays miss much more power and save little time.")),
}
_FLAGS = {"los": ("Line of sight", "The straight path from station to user."),
          "specular_reflection": ("Specular reflection", "Mirror-like reflections off walls, ground and bodies."),
          "diffuse_reflection": ("Diffuse scattering", "Rough walls scatter a part of every wave in all directions."),
          "refraction": ("Transmission", "Paths go through surfaces with the loss of a thin sheet."),
          "diffraction": ("Diffraction", "Waves bend around the edges of buildings."),
          "edge_diffraction": ("Diffraction at free edges", "Waves bend also around the free edges of single sheets."),
          "diffraction_lit_region": ("Diffraction in the light", "Diffraction also where the edge does not hide the station.")}
_MECHANISMS = {
    # the fields that switch a mechanism on: label, what it adds and costs, what is missing without it
    "pass1.los": ("Line of sight", "The straight path from station to user. It costs no time.", "Links in the open lose their strongest path."),
    "pass1.specular_reflection": ("Specular reflection", "Mirror-like reflections off walls, ground and bodies. Without them, finding paths takes a third of the time.",
                                  "All reflected paths are missing."),
    "pass1.diffraction": ("Diffraction", "Waves bend around the edges of buildings, and users in the shadow live on these paths. Without them, finding paths takes about "
                          "60 % of the time.",
                          "Links in the shadow of buildings lose most of their power."),
    "pass2.diffuse_reflection": ("Diffuse scattering", "Rough walls scatter a part of every wave in all directions: it adds little in the open and much in the shadow. It takes about a "
                                 "third of a run.", ""),
    "pass3.refraction": ("Transmission through glass", "Paths through thin panes, of bus shelters or vehicles, at the loss of the glass. It makes a run about 30 % longer.", ""),
}


def _pass_field(at: str, name: str, value) -> None:
    """One launch setting of a pass."""
    path, (finds, _, (depths, shallow, depth_risk), (rays, few, ray_risk)) = f"{at}.{name}", _PASSES[at]
    if name == "max_depth":
        along = {"pass1": "a path", "pass2": "a diffuse path", "pass3": "a path through glass"}[at]
        _field(path, "integer", "both", value, f"Bounces along {along}, at most", "Reflections, diffractions and the like along one path at most.", min=0, max=12, good=depths,
               risky_below=shallow, risk=depth_risk)
    elif name == "samples_per_src":
        _field(path, "integer", "both", value, "Rays per launch" + (f" for {finds}" if at != "pass1" else ""), "Rays per station and launch.", unit="rays", min=1000,
               max=4_000_000_000, good=rays, risky_below=few, risk=ray_risk, expert=at != "pass1")
    elif name == "max_num_paths_per_src":
        _field(path, "integer", "both", value, f"Room for {finds}", "Room for candidate paths; the engine enlarges it when it fills.", min=1000, expert=True)
    elif name == "seed":
        _field(path, "integer", "both", value, f"Start of the random rays for {finds}", "Another number gives other rays.", min=0, expert=True)
    elif name == "specular_suffixes":
        if at == "pass2":                                             # the other passes have no diffuse reflection to go on from
            _field(path, "bool", "both", value, "Mirrors after the last scattering", "Keep all paths that reach the user over a mirror after their last diffuse reflection, "
                   "each weighted by the chance to find it. Stores about 40 % more scatterers.", risky_below=1,
                   risk="About a third of the diffuse power is missing: 1.5 dB in the median, up to 6 dB on single links.")
    elif path in _MECHANISMS:
        label, what, risk = _MECHANISMS[path]
        _field(path, "bool", "both", value, label, what, expert=True, risky_below=1 if risk else None, risk=risk)
    else:
        label, what = _FLAGS[name]
        _field(path, "bool", "both", value, f"{label}, {finds}", what, expert=True)


for _pass, (_, _own, *_) in _PASSES.items():
    for _name, _value in {**asdict(TraceConfig()), **_own}.items():
        _pass_field(_pass, _name, _value)
_field("pass1.seeds", "list", "static", None, "Several launches, by their random starts", "Launches with these starts of the random rays, whose main paths are put together: "
       "[7, 8] launches twice and misses less.", expert=True)
_field("pass3.transmit_entries", "list", "both", None, "Panes that let waves through", "Thin panes that paths may cross, of the scene or of moving vehicles.",
       choices=list(SHEETS), words=list(SHEETS.values()))
_field("foliage.model", "choice", "both", None, "Tree crowns", "Tree crowns weaken every path that crosses them.", choices=["crowns"], words=["weaken the paths that cross them"],
       risk="Left out, the trees are bare trunks, and paths through crowns are several dB too strong.")
_field("foliage.season", "choice", "both", "leaf", "Season of the trees", "Trees in leaf, or bare branches in winter.", choices=["leaf", "bare"], words=["in leaf", "bare branches"],
       risk="Bare is not the same as no crowns: branches alone still take most of the loss.")
_field("foliage.db_per_m", "number", "both", None, "Loss per metre inside crowns", "Left out, 1.3 in leaf and 1.1 bare up to 7 GHz, and in leaf 1.8 at 15 and 2.7 at 28 GHz.",
       unit="dB/m", min=0, max=10, good=[0.9, 3], expert=True,
       risk="Measured trees differ by a factor of two, so results that hang on one tree are uncertain by several dB.")
_field("foliage.max_db", "number", "both", None, "Loss in crowns, at most", "The most a path can lose in crowns, however many it crosses. Left out, 20, and 30 above 10 GHz.", unit="dB", min=0, max=60, good=[15, 30], expert=True,
       risk="Higher values cut links behind rows of trees that waves around the crowns would keep alive.")
_field("foliage.crowns", "text", "both", None, "File with the crowns", "Relative to the site folder, or to the current one where the scene is not the site's; left out, crowns.json beside "
       "the scene's radio mesh.", expert=True, risk="A scene without such a file cannot have tree crowns.")

_field("buildings.high_loss_share", "number", "both", 0.5, "Buildings with high-loss walls", "The share of the buildings whose outer walls let little through, as with coated glass; "
       "at 3.5 GHz 27.5 dB are lost there, and 12.7 dB at the others (3GPP TR 38.901).", min=0, max=1)
_field("buildings.walls", "object", "both", None, "Walls of single buildings", 'Buildings by name with the kind of their walls, such as {"North / teaching": "high_loss"}; the kinds are '
       "low_loss and high_loss. The share holds for the others.")
_field("buildings.seed", "integer", "both", 0, "Draw of the buildings", "Another number gives other buildings high-loss walls, and other differences from room to room.", min=0, expert=True)
_field("buildings.storey_m", "number", "both", 3.0, "Height of a storey", "The floors of all buildings lie this far apart; 3 m in 3GPP TR 38.901.", unit="m", min=2.2, max=8, good=[2.8, 4.5], expert=True)
_field("buildings.spread", "bool", "both", True, "Differences from room to room", "The loss differs from place to place by 4.4 dB (low loss) or 6.5 dB (high loss), as in 3GPP TR 38.901, and is "
       "alike within 7 m.", expert=True)

# ------------------------------------------------------------------------------------------------ the guard, and what a still run stores
_GUARD = {"batch": ("integer", 1, 64, "Users per launch", "Users per launch to begin with; fewer need less GPU memory."),
          "max_paths": ("integer", 1000, 100_000_000, "Candidates per launch, at most", "A launch that finds more is repeated for half of the users at a time.")}
for _name, _value in asdict(GuardConfig()).items():
    _kind, _low, _high, _label, _what = _GUARD[_name]
    _field(f"guard.{_name}", _kind, "both", _value, _label, _what, min=_low, max=_high, expert=True)
for _pass, _value in (("pass1", None), ("pass2", 2000), ("pass3", None)):
    _finds = _PASSES[_pass][0]
    _field(f"vertex_top.{_pass}", "integer", "static", _value, f"{_finds.capitalize()} stored with their points", f"The strongest {_finds} of a link that keep their points, for viewing; "
           "left out, all.", min=0, expert=True)
_field("pack.pass2", "choice", "static", "compact", "Storage of diffuse paths", "Compact takes a third of the space.", choices=["compact", None], words=["compact", "as they were traced"], expert=True)
_field("diffraction_sampling_probability", "number", "both", 0.5, "Rays that go around an edge", "Of the rays that meet an edge, the share that goes on from it as a diffracted wave; "
       "the others are reflected. Sionna's own value is 0.2.", min=0, max=1, good=[0.5, 0.5], risky_below=0.35, expert=True,
       risk="Links in the shadow then miss up to twice as much of their power, and no time is saved.")

BY_PATH = {f["path"]: f for f in FIELDS}
OPEN = ("world",)                                 # an object whose content is the user's own, where the world is not a generated one
SETTINGS = ("scene", "system", "window", "guard", "vertex_top", "pack")
OF_NO_EFFECT = ("note", "checkpoint_s", "progress_s", "server_alias")           # fields that do not decide the result
NULL_COUNTS = ("pack.pass2", "vertex_top.pass2")          # here null says something (not packed; all paths), elsewhere it means left out


# ------------------------------------------------------------------------------------------------ reading a job by the table
def default(path: str):
    """The default of a field."""
    return BY_PATH[path]["default"]


def given(job: dict, path: str):
    """The value of a field in a job, or what applies when it is left out. A path that names an object ("scene") gives it as
    written; without one, {} for SETTINGS and None for what the job then does not have ("pass3", "foliage")."""
    if path not in BY_PATH:
        return job.get(path, {} if path in SETTINGS else None)
    at, keys = job, path.split(".")
    for key in keys[:-1]:
        at = at.get(key) if isinstance(at, dict) else None
    if isinstance(at, dict) and keys[-1] in at and (at[keys[-1]] is not None or path in NULL_COUNTS):
        return at[keys[-1]]
    return default(path)


def defaults(prefix: str, scope: str = "both") -> dict:
    """The defaults of a new job below a prefix ("pass1", "system.panel") as an object; "" gives the plain fields of a scope."""
    if prefix:
        n = len(prefix) + 1
        return {f["path"][n:]: f["default"] for f in FIELDS if f["path"].startswith(prefix + ".") and "." not in f["path"][n:] and f["default"] is not None}
    return {f["path"]: f["default"] for f in FIELDS if "." not in f["path"] and f["for"] == scope and f["default"] is not None}


_WRITTEN = {"text": (str, 'a text, written "..."'), "list": (list, "a list, written [...]"), "object": (dict, "an object, written {...}")}


def about(text: str, *paths: str) -> str:
    """A message about these fields: a sentence for the reader of the page, and their paths for the reader of the job file."""
    return f"{text} [{', '.join(paths)}]"


def label(path: str) -> str:
    """The name of a field in plain words."""
    return BY_PATH[path]["label"]


def shown(field: dict, value) -> str:
    """A value as a person writes it: 3.5 GHz, 256 million rays, on."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, (int, float)):
        return json.dumps(value, ensure_ascii=False)
    unit = field["unit"]
    if unit == "Hz":
        size, unit = next((size, name) for size, name in ((1e9, "GHz"), (1e3, "kHz"), (1, "Hz")) if value >= size / 10 or size == 1)
    else:
        size, unit = (1e6, f"million {unit}") if value >= 1e6 else (1, unit)
    return f"{value / size:.12g} {unit}".strip()


def in_words(field: dict) -> list[str]:
    """The choices of a field as a job file writes them, each with its meaning."""
    numbers = [shown(field, c) if isinstance(c, float) else None for c in field["choices"]]
    return [(f"{c:g}" if isinstance(c, float) else json.dumps(c)) + (f" ({w})" if w else "") for c, w in zip(field["choices"], field["words"] or numbers)]


def either(words: list) -> str:
    """"5", "5 or 10", "5, 10 or 20"."""
    words = [str(w) for w in words]
    return ", ".join(words[:-1]) + (" or " if len(words) > 1 else "") + words[-1]


def mistakes(job: dict, scope: str) -> list[str]:
    """Fields of a job ("static" or "tracked") that are unknown, of the wrong kind or outside their limits."""
    known = {f["path"] for f in FIELDS if f["for"] in ("both", scope)}
    objects = {p.rsplit(".", k)[0] for p in known for k in range(1, p.count(".") + 1)}
    bad = []

    def look(at: dict, prefix: str):
        siblings = {p[len(prefix):].split(".")[0] for p in known if p.startswith(prefix)} | (set(OPEN) if not prefix else set())
        for key, value in at.items():
            path = prefix + key
            if path in objects:
                if isinstance(value, dict):
                    if path != "world" or value.get("kind") == "generated":
                        look(value, path + ".")
                elif value is not None:
                    bad.append(about(f"{path} holds settings of its own: write it as an object, {{...}}.", path))
            elif path in known:
                why = _refused(BY_PATH[path], value)
                bad.extend([about(why, path)] if why else [])
            elif path not in OPEN:
                near = difflib.get_close_matches(key, sorted(siblings), 1, 0.7)
                bad.append(about(f"A job has no field {key}{' here' if prefix else ''}" + (f"; did you mean {near[0]}?" if near else "; `sim fields --all` lists them."), path))
    look(job, "")
    return bad


def _refused(field: dict, value) -> str | None:
    """Why a value cannot stand in a field and what can, None if it can stand there. null means: as if left out."""
    name, kind = field["label"], field["kind"]
    if value is None:
        return None
    if kind == "choice":
        return None if value in field["choices"] else f"{name}: {shown(field, value)} is not one of the choices. Take {either(in_words(field))}."
    if kind == "bool":
        return None if isinstance(value, bool) else f"{name}: {shown(field, value)} is neither on nor off. Write true or false."
    if kind in _WRITTEN:
        form, how = _WRITTEN[kind]
        return None if isinstance(value, form) else f"{name}: {shown(field, value)} is not {how}."
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or kind == "integer" and value != int(value):
        return f"{name}: {value if isinstance(value, float) else shown(field, value)} is not a {'whole ' if kind == 'integer' else ''}number. Enter one {_span(field)}."
    low, high = field["min"], field["max"]
    if low is not None and value < low or high is not None and value > high:
        return f"{name}: {shown(field, value)} is too {'small' if low is not None and value < low else 'large'}. Enter a value {_span(field)}."
    return None


def _span(field: dict) -> str:
    low, high = (None if v is None else shown(field, v) for v in (field["min"], field["max"]))
    return "of any size" if low is high is None else f"up to {high}" if low is None else f"of {low} or more" if high is None else f"from {low} to {high}"


def risks(job: dict, scope: str, apart_from: tuple = ()) -> list[str]:
    """What a job without mistakes should be careful with: one message per risky value. apart_from: fields that do not matter in this job."""
    out = []
    for f in FIELDS:
        off = f["path"].startswith("pass") and not job.get(f["path"].split(".")[0])                # a pass the job does not make
        if f["for"] not in ("both", scope) or off or f["path"] in apart_from or f["risky_below"] is None and f["risky_above"] is None:
            continue
        v = given(job, f["path"])
        if v is None or not (f["risky_below"] is not None and v < f["risky_below"] or f["risky_above"] is not None and v > f["risky_above"]):
            continue
        good = "" if f["good"] is None else f" Recommended: {_range(f)}."
        out.append(about(f"{f['label']}: {shown(f, v)}. {f['risk']}{good}", f["path"]))
    return out


def _range(field: dict) -> str:
    low, high = (shown(field, v) for v in field["good"])
    number, _, unit = low.partition(" ")
    return low if low == high else f"{number} to {high}" if high.endswith(unit) else f"{low} to {high}"
