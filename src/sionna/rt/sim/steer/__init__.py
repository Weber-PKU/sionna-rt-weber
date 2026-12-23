"""Steering a run: start it with nobody watching, pause it, go on, stop it, and see how all of them are.

    start("jobs/static/my_run.json", cards=[0])     asks the doctor, starts the pipeline, and returns at once
    pause(project), resume(project, cards=[1]), stop(project)
    status("~/rt_projects")                         every project there: state, share done, time left, cards, warnings
    cards("~/rt_projects")                          the graphics cards, and which of these runs work on them

    actions.py        the four that change something; each answers {ok, did, project, says, doctor}
    pipeline.py       the process that sees one project through: run, check, pack, and the doctor's last word
    status.py         the two that only look

The command line, Python and the viewer all steer through here, on Linux and on Windows. None of this loads Sionna or uses a card;
the processes that the pipeline starts do.
"""
from .actions import pause, resume, start, stop
from .status import cards, status

__all__ = ["cards", "pause", "resume", "start", "status", "stop"]
