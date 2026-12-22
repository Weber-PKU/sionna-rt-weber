#!/usr/bin/env bash
# Copy a packed project (docs/PROJECT.md) from a server and check it: layout, and every run file's SHA-256.
# Usage (Git Bash or a shell, from the site folder): <rtflow>/scripts/fetch_project.sh <host> <remote project dir>
# Destination: $RT_PROJECTS/<name>/, default ../rt_projects/<name>/ next to the site folder.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
host=$1; remote=$2
name=$(basename "$remote")
dest_root=${RT_PROJECTS:-$(cd .. && pwd)/rt_projects}
mkdir -p "$dest_root"
st=$(ssh "$host" "cat '$remote/STATUS'")
case "$st" in DONE*) ;; *) echo "remote STATUS is '$st', not DONE"; exit 1;; esac
ssh "$host" "tar -C '$(dirname "$remote")' -cf - '$name'" | tar -C "$dest_root" -xf -
cd "$dest_root/$name"
# the reader check needs a Python with numpy: $PYTHON, or the first one found that has it
if [ -z "${PYTHON:-}" ]; then
  for c in python3 python "$HOME"/.conda/envs/*/python.exe "$HOME"/.conda/envs/*/bin/python; do
    "$c" -c "import numpy" > /dev/null 2>&1 && { PYTHON=$c; break; }
  done
fi
[ -n "${PYTHON:-}" ] || { echo "copied, not checked: no Python with numpy found; set PYTHON and run tools/check_project.py"; exit 1; }
"$PYTHON" -s "$here/../tools/check_project.py" .
echo "fetched to $dest_root/$name"
