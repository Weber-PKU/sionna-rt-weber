# Project folder

A project is one run with everything needed to look at it, check it and export from it. It can be copied to any computer. What else you need there depends on what you want to do:

| To … | you need, besides the project |
|---|---|
| read paths, channels and curves, or export them for any antennas | Python with NumPy, and PyTorch for the layout `dataset` |
| look at it in the [RT viewer](https://github.com/Weber-PKU/rt_viewer) | the viewer |
| plan and write exports in the viewer | the viewer and a copy of this repository |
| solve paths again: `check` with a GPU, all diffuse paths of a moving run (`"diffuse": "full"`) | this package installed and a GPU |

The [site](site.md) is not needed for any of this: the run keeps its own copy of the scene and of the moving bodies.

| Path | Content | Written |
|---|---|---|
| `README.md` | what the project is, and how to use it | at each packing |
| `runs/<site>/<name>/` | the run ([Run folder](run_format.md)) | once |
| `job.json` | the job that made it | at each packing |
| `CHECK.md` | the acceptance check of the run | at each packing |
| `PROVENANCE.json` | engine, commit, host, scene, antennas, and size and SHA-256 of every file of the run, the programs and the pages | at each packing |
| `exports/<name>/` | [exports](export.md) | by exports |
| `rtlib/` | the reader | at each packing |
| `docs/` | the pages about these files | at each packing |
| `code/` | the engine at hand when the project was first packed, and its commit in `CODE_VERSION`. `PROVENANCE.json` says under `code` whether it is the one that made the run | once |
| `visual/` | the finely modelled scene for the viewer, if the site has one | at each packing |
| `.rtviewer` | the manifest by which the viewer knows the folder | at each packing |
| `STATUS`, `pipeline.json`, `pipeline.log`, `DOCTOR.md` | the record of an [unattended run](server.md), if there was one | by the pipeline |

Nothing else belongs in the folder. The project, its job and its run have the same name.

A project holds one run for good. Packing refuses another run, even one of the same name, and a job that did not make this one. It prepares everything new beside the old and swaps it in at the end, so whatever goes wrong leaves the project as it was.

```python
from sionna.rt.sim import pack_project

pack_project("projects/my_run", run="my_run")
```

From the shell:

```bash
# make a project, or pack it again after a new check
python -m sionna.rt.sim pack projects/my_run --run my_run
# is it complete and unchanged?
python -m sionna.rt.sim check projects/my_run
```

Whoever gets the project works with it in Python, from the project folder and without installing anything of ours:

```python
from rtlib import Run
from rtlib.export import export_run

run = Run.open("runs/<site>/<name>")
export_run(run.folder, {"links": [0], "device": "numpy"}, "exports/first")
```

## A project from somebody else

`rtlib/` and `code/` are programs. Use them only if you trust the project's source, as with any program. The command `check` is safe before that: it compares the files of the run, the programs and the pages with the sizes and SHA-256 in `PROVENANCE.json`, and runs nothing from the project. It finds damage and later changes. It cannot tell who made the project, since whoever changes a file can also write a new `PROVENANCE.json`.

## A project for the public

The records of a run name the computer that made it and the folders it lay in. This makes a copy without them:

```bash
python -m sionna.rt.sim pack projects/my_run --public public/my_run
```

The copy also leaves out `STATUS`, `pipeline.json`, `pipeline.log`, `DOCTOR.md` and the logs of exports. Then the names and texts of all its files are searched for names of computers and users, places of files, e-mail and network addresses. If anything is found, the command says where, and there is no copy. The search does not look into pictures, `.npy` and `.pt` files, and it cannot know what else you want to keep private. Read the note of the job and the names of the stations yourself.
