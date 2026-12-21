#!/usr/bin/env bash
# Copy a packed tracked-world project from a server and verify its blocks (docs/TRACK_PIPELINE.md, step "fetch").
# Usage (Git Bash or a shell, from the site folder): <rtflow>/scripts/fetch_project.sh <host> <remote project dir>
# Destination: $RT_PROJECTS/<name>/, default ../rt_projects/<name>/ next to the site folder.
set -euo pipefail
host=$1; remote=$2
name=$(basename "$remote")
dest_root=${RT_PROJECTS:-$(cd .. && pwd)/rt_projects}
mkdir -p "$dest_root"
st=$(ssh "$host" "cat '$remote/STATUS'")
case "$st" in DONE*) ;; *) echo "remote STATUS is '$st', not DONE"; exit 1;; esac
ssh "$host" "tar -C '$(dirname "$remote")' -cf - '$name'" | tar -C "$dest_root" -xf -
cd "$dest_root/$name"
if [ -z "${PYTHON:-}" ]; then for c in C:/Users/Weber/.conda/envs/eiwmac/python.exe python3 python; do command -v "$c" > /dev/null 2>&1 && { PYTHON=$c; break; }; done; fi
"$PYTHON" - <<'EOF'
import hashlib, json, pathlib, sys
p = pathlib.Path(".")
run = next(p.glob("runs/*/*/run.json")).parent
info = json.loads((run / "run.json").read_text())
bad = []
for key, rec in info["blocks"].items():
    f = run / "paths" / f"{key}.npz"
    h = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    if h != rec["sha256"]:
        bad.append(key)
print(f"{len(info['blocks'])} blocks, {len(bad)} mismatched" + (f": {bad[:5]}" if bad else ""))
sys.exit(1 if bad else 0)
EOF
echo "fetched to $dest_root/$name"
