"""Runs on disk: the job that makes one, the reader, channels from paths, exports, checks and projects.

This folder also works on its own: a packed project carries a copy as rtlib/. It needs NumPy; torch makes channels faster.
    from rtlib import Run
    Run.open("runs/<site>/<name>").channel(link=0)

    Results      run.py (Run, Paths), channel.py, synth.py, metrics.py, curves.py, compare.py
    Jobs         jobspec.py (Job), fields.py (every field), tracing.py, estimate.py, options.py
    After a run  check.py, export.py, exportspec.py, exportlock.py, project.py, resolve.py, solved.py
    Files        rawpaths.py and pathpack.py (still scenes), trackrun.py and trackstore.py (moving scenes), users.py, files.py
    Antennas     devices.py (regular arrays), antenna.py (lists of elements), presets.py
    Common       clock.py (time steps), site.py (where the site is)
"""
from .devices import ArraySpec
from .jobspec import Job, JobError
from .run import Paths, Run

__all__ = ["ArraySpec", "Job", "JobError", "Paths", "Run"]
