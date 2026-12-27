"""The radio scene of a run: which file it is, and loading it.

A job names its scene in one of two ways.
    {version, detail, clutter, rt_dir}  the export modeling/<site>/<version>/<rt_dir>/<detail>/ of the site, with or without its
                                        street clutter. The materials in the file are placeholders. Every surface gets its entry
                                        of the material library, so a change of material needs no new export.
    {file}                              a scene that comes with Sionna, by its name, or any XML file. The surfaces keep the
                                        materials of the file, and no site is needed.
"""
from __future__ import annotations

from pathlib import Path

from ..data import fields
from ..data.site import site_id, site_root, site_scene

DEFAULTS = {"detail": "simple", "clutter": True, "rt_dir": "rt"}          # of the fields of a scene that may be left out


def version_folder(spec: dict, site: str | None = None, root=None) -> Path:
    """modeling/<site>/<version>/ of the scene `spec`: the exports for the ray tracer, and visual/ for the realistic view."""
    root = site_root() if root is None else Path(root)
    return root / f"modeling/{site or site_id()}/{spec['version']}"


def variant_folder(spec: dict, site: str | None = None, root=None) -> Path:
    """modeling/<site>/<version>/<rt_dir>/ of the scene `spec`: an export with its levels of detail, and crowns.json."""
    return version_folder(spec, site, root) / {**DEFAULTS, **spec}["rt_dir"]


def scene_file(spec: dict, site: str | None = None, root=None) -> Path:
    """The XML file of the scene `spec` of a site (default: the current one)."""
    site = site_id() if site is None else site
    spec = {**DEFAULTS, **spec}
    plain = version_folder(spec, site, root) / f"rt/{site}.xml"            # exports that know no detail levels
    if plain.exists():
        return plain
    return variant_folder(spec, site, root) / spec["detail"] / f"{site}{'' if spec['clutter'] else '_noclutter'}.xml"


def load_scene_of(job, xml=None):
    """(Sionna scene, {object name: library entry}) of a job (sim.data.jobspec.Job). xml: this file in the place of its scene."""
    spec = job["scene"]
    where = {} if spec.get("file") else {"site": job.site(), "root": job.root}
    return load_scene(spec, library_version=job["library_version"], frequency_hz=job["system.carrier_hz"], xml=xml, **where)


def load_scene(spec: dict | None = None, *, library_version: int = fields.default("library_version"),
               frequency_hz: float = fields.default("system.carrier_hz"), scattering: bool = True, xml=None,
               site: str | None = None, root=None):
    """(Sionna scene, {object name: library entry}). spec: the scene of a job, default the site's current one; xml: load
    this file in its place, for example the copy that a run keeps. The entries are empty where surfaces keep the materials of
    their file. scattering False: surfaces only reflect."""
    import sionna.rt as rt

    from ..propagation.materials import bind_materials, load_library
    spec = spec or site_scene()
    own_materials = bool(spec.get("file"))
    file = xml or (_named_scene(rt, spec["file"]) if own_materials else scene_file(spec, site, root))
    scene = rt.load_scene(str(file), merge_shapes=True)
    entry_of = {} if own_materials else bind_materials(scene, load_library(library_version), scattering=scattering, carrier_hz=frequency_hz)
    if entry_of:                                          # the file's stand-ins for ours are materials of the standard, which Sionna refuses beyond their range
        scene.remove([name for name, material in scene.radio_materials.items() if not material.is_used])
    scene.frequency = frequency_hz
    return scene, entry_of


def _named_scene(rt, name: str) -> str:
    """The file of a scene that comes with Sionna, or `name` itself if it is a file."""
    built_in = getattr(rt.scene, name, None) if name.isidentifier() else None
    if not isinstance(built_in, str) and not Path(name).exists():
        raise FileNotFoundError(f"{name} is neither a scene of Sionna nor a file")
    return built_in if isinstance(built_in, str) else name
