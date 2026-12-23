#!/usr/bin/env bash
# Bring a finished project here from a server and ask the doctor about the copy, which compares every file with its checksum.
# Usage, from the site folder: <repository>/scripts/fetch_project.sh <host> <project folder on the server>
# It goes to $RT_PROJECTS/<name>/, by default ../rt_projects/<name>/ beside the site folder. The exit code is the doctor's.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
host=$1; asked=$2; below=
case "$asked" in "~/"*) below=${asked#"~/"};; "$HOME"/*) below=${asked#"$HOME"/};; esac     # a ~ that this shell has replaced already
# First the path as it was given, then the same below the home of the server
found=$(ssh "$host" "$(printf 'bash -s -- %q %q' "$asked" "$below")" <<'LOOK'
for d in "$1" "${2:+$HOME/$2}"; do
  [ -n "$d" ] && [ -f "$d/STATUS" ] && { cd "$d"; pwd; cat STATUS; exit; }
done
exit 0
LOOK
)
[ -n "$found" ] || { echo "there is no project $asked on $host"; exit 1; }
remote=${found%%$'\n'*}; state=${found#*$'\n'}; name=$(basename "$remote")
case "$state" in DONE*) ;; *) echo "the project is not finished: $state"; exit 1;; esac
root=${RT_PROJECTS:-$(cd .. && { pwd -W 2> /dev/null || pwd; })/rt_projects}; mkdir -p "$root"
ssh "$host" "$(printf 'tar -C %q -cf - %q' "$(dirname "$remote")" "$name")" | tar -C "$root" -xf -
echo "fetched to $root/$name"
bash "$repo/scripts/sim" doctor "$root/$name"
