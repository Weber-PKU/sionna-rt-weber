"""Write radio_materials/roles_v<k>.json from the material library, for the Blender exporter (no PyYAML there).

Usage: python -s $RTFLOW/tools/write_roles.py [version=1]
"""
import json
import sys
from pathlib import Path

import yaml

MATERIALS = Path(__file__).resolve().parents[1] / "radio_materials"     # rtflow/radio_materials
k = int(sys.argv[1]) if len(sys.argv) > 1 else 1
lib = yaml.safe_load((MATERIALS / f"library_v{k}.yaml").read_text(encoding="utf-8"))
r2e = {}
for entry, e in lib["entries"].items():
    for role in e["roles"]:
        assert role not in r2e, f"role {role} in {r2e.get(role)} and {entry}"
        r2e[role] = entry
for lvl in lib["detail_levels"].values():
    assert set(lvl["exclude_roles"]) <= set(r2e), set(lvl["exclude_roles"]) - set(r2e)
out = {"library_version": k, "role_to_entry": r2e, "detail_levels": lib["detail_levels"],
       "weld_entries": lib["weld_entries"], "clutter_entries": lib["clutter_entries"],
       "xml_placeholder_itu": lib["xml_placeholder_itu"]}
(MATERIALS / f"roles_v{k}.json").write_text(json.dumps(out, indent=1))
print(f"{len(r2e)} roles -> {len(lib['entries'])} entries; written roles_v{k}.json")
