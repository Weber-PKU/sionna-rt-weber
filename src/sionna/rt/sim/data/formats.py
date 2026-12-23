"""The names of the file formats: one for a run of a still scene, one for a run of a moving scene, and those of its parts. A change of
what a file means gets a new number here, and only what is named here is read."""

STILL = "sionna.rt.sim/still/1"            # run.json of a still scene
MOVING = "sionna.rt.sim/moving/1"          # run.json of a moving scene
PATHS = "sionna.rt.sim/paths/1"            # paths/<station>/<ms>.npz: the solutions of one block of time
CHAINS = "sionna.rt.sim/chains/1"          # chains/<station>_pass<n>.npz: every chain that was found
PREVIEW = "sionna.rt.sim/preview/1"        # preview/<station>/<ms>.npz: the strongest paths with their points
EXPORT = "sionna.rt.sim/export/1"          # export.json


def expect(found, wanted: str, what: str):
    """Refuse a file of another format in one sentence."""
    if found != wanted:
        raise ValueError(f"{what} has the format {found!r}; this version reads {wanted!r} only")
