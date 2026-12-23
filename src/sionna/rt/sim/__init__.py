"""Radio channels in still and moving scenes: from a job to stored paths, and from those to channels.

    Simulation            check, try and run a job (api.py)
    Job                   what to simulate, with every setting (data/jobspec.py)
    Run                   read a result: links, paths, channels, curves (data/run.py)
    ArraySpec             an antenna panel for the channels
    check_run             is a finished run whole and right (data/check.py)
    compare_runs          how far two runs agree
    export_run            channels and paths of a run as files (data/export.py)
    pack_project          a finished run as a folder that opens anywhere
    engine, data, world, propagation, supervise      the parts underneath

The same from a shell: python -m sionna.rt.sim --help. The manual is doc/source/simulation. A name is loaded when
it is first used, which keeps the import of sionna.rt as quick as it was.
"""
from importlib import import_module as _import

_WHERE = {"Simulation": "api", "Paused": "api", "Job": "data.jobspec", "JobError": "data.jobspec", "Run": "data.run", "Paths": "data.run",
          "ArraySpec": "data.devices", "check_run": "data.check", "compare_runs": "data.compare", "export_run": "data.export",
          "pack_project": "data.project"}
__all__ = sorted(_WHERE)


def __getattr__(name: str):
    if name in _WHERE:
        return getattr(_import(f".{_WHERE[name]}", __name__), name)
    if name in ("api", "data", "engine", "propagation", "supervise", "world"):
        return _import(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_WHERE])
