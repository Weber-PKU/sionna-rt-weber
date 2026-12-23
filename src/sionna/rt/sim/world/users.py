"""Where the device of a user sits on each class of carrier. How its antenna is turned is in data/users.py."""
from __future__ import annotations

# Metres forward, left and up from the ground below the carrier's centre.
MOUNTS = {
    "pedestrian": (0.3, 0.0, 1.3),                # in the hand, in front of the chest
    "standing": (0.3, 0.0, 1.3),
    "cyclist": (0.42, 0.0, 1.12),                 # on the handlebar
    # In front of the passenger on the right, for cars whose asset names no place. At 1.3 m, just below the roof, the roof would hide most of what arrives: 4 dB of
    # the power of the direct links in the median and over 20 dB in the worst tenth, against 0.2 and 2 dB at 1.0 m.
    "car": (0.35, -0.37, 1.0),
}


def mount_of(kind: str, given=None, own=None) -> list[float]:
    """Where the device of a user on a carrier of this class sits. given: a place for all classes [x, y, z], or {class: place};
    a class it does not name takes the usual one. That is own, the place that the carrier's asset names (each car has its own), or the one
    of MOUNTS."""
    if isinstance(given, dict):
        unknown = set(given) - set(MOUNTS)
        if unknown:
            raise ValueError(f"ue_mount_m names {', '.join(sorted(unknown))}; the classes are {', '.join(MOUNTS)}")
        given = given.get(kind)
    return list(given if given is not None else own if own is not None else MOUNTS[kind])
