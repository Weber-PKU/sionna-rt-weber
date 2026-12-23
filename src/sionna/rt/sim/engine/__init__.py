"""The engine: launches rays, keeps the chains they find, solves them at every instant, and runs a job.

The pieces, each usable without the ones below it:

    launch.py       rays from a station to its users; nothing is lost silently
    chains.py       what a path is, whatever the instant; the pool of all chains found
    objects.py      names of scene objects that outlive a process
    stage.py        the scene of a job as it stands at a given time
    passes.py       the three ways a job looks for paths
    solve.py        known chains solved at an instant
    diffuse.py      the same for diffuse reflections, whose scatterers a launch fixes

    still.py        a run of one instant        } what a run does, as a list of steps
    moving.py       a run over a window of time }
    run.py          the loop around the steps: summaries, checkpoints, pauses
    checkpoint.py   what an unfinished run needs to go on
    progress.py     how far a run is, for people and programs
    records.py      the index files of a run folder; monitor.py and preview.py: two more of its files
    memory.py       what the graphics card has free, and what to say when that is not enough

Importing the package needs no Mitsuba; using a piece does.
"""
_WHERE = {"Launcher": "launch", "ChainPool": "chains", "Stage": "stage", "solve_chains": "solve", "solve_diffuse": "diffuse",
          "run_job": "run"}


def __getattr__(name: str):
    if name not in _WHERE:
        raise AttributeError(name)
    from importlib import import_module
    return getattr(import_module(f".{_WHERE[name]}", __name__), name)
