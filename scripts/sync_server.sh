#!/usr/bin/env bash
# Copy the engine and a site to a server. Run it from the site folder. What is under git is copied as committed, a site that is not
# under git as it lies there, without runs/ and exports/.
#   <repository>/scripts/sync_server.sh <host> [scene_version=the one of .rtsite]
# - engine: src/, scripts/, the manual and the physics tests    ->  <host>:~/sionna-rt-weber/, with its commit in CODE_VERSION
# - site:   the site folder                                    ->  <host>:~/<"name" in .rtsite, else "site">/, with its commit in SITE_VERSION
#           and the radio meshes of the scene, which git does not hold: modeling/<site>/<version>/rt and rt_*
# REMOTE=<folder> puts both below another folder than ~, for example to use a new engine while a run is at work with the old one.
# Exit code 3: another engine is there and a program uses it; nothing was copied.
set -euo pipefail
host=$1; base=${REMOTE:-.}
case $base in "~"|"$HOME") base=.;; "~/"*) base=${base#"~/"};; "$HOME"/*) base=${base#"$HOME"/};; esac      # below the home of the server; this shell may have read the ~ already
repo=$(cd "$(dirname "$0")/.." && pwd)
[ -f .rtsite ] || { echo "run it from the site folder (.rtsite)"; exit 2; }
field() { bash "$repo/scripts/sim" python -c "import json; s=json.load(open('.rtsite', encoding='utf-8')); print($1)"; }
site=$(field "s['site']"); name=$(field "s.get('name', s['site'])")
version=${2:-$(field "(s.get('scene') or {}).get('version', '')")}
[ -n "$version" ] || { echo "name the scene version: sync_server.sh <host> <version>, or \"scene\" in .rtsite"; exit 2; }
unpack='tar --warning=no-timestamp -x -C'
quoted() { printf %q "$1"; }                                     # a name as the shell of the server has to read it, whatever is in it
engine=$base/sionna-rt-weber; to=$(quoted "$engine"); new=$(quoted "$engine.new"); place=$(quoted "$base/$name"); commit=$(git -C "$repo" rev-parse --short HEAD)
# A run works from this folder, so it is left alone if it is the same engine, and never exchanged under a program that uses it
there=$(ssh "$host" "bash -s -- $to" <<'LOOK'
cd "$1" 2>/dev/null || { echo "none no"; exit; }
at=$(pwd -P); here=$(pwd); used=no
for p in /proc/[0-9]*; do
  words=$( { tr '\0' ' ' < "$p/cmdline"; } 2>/dev/null) || continue
  case $words in *"$at/src/"*|*"$at/scripts/"*|*"$here/src/"*|*"$here/scripts/"*) used=yes; break;; esac
done
echo "$(cat CODE_VERSION 2>/dev/null || echo unknown) $used"
LOOK
)
if [ "${there% *}" = "$commit" ]; then
  did="kept engine $commit, which was there already, in"
elif [ "${there#* }" = yes ]; then
  echo "a run is at work with engine ${there% *} in $host:$engine: wait until it is done, or put this engine elsewhere with REMOTE=<folder>"; exit 3
else
  did="synced engine $commit to"
  git -C "$repo" archive HEAD src scripts doc/source/simulation test/sim/physics | ssh "$host" "rm -rf $new && mkdir -p $new && $unpack $new && echo $commit > $new/CODE_VERSION && rm -rf $to && mv $new $to"
fi
if [ "$(git rev-parse --show-toplevel 2>/dev/null)" ] && [ -z "$(git rev-parse --show-prefix)" ]; then
  state=$(git rev-parse --short HEAD); pick() { git archive HEAD; }
else                                                             # a site that was downloaded, not cloned
  state=none; pick() { tar --exclude=./runs --exclude=./exports -cf - .; }
fi
pick | ssh "$host" "mkdir -p $place && $unpack $place && echo $state > $place/SITE_VERSION"
for d in modeling/"$site"/"$version"/rt modeling/"$site"/"$version"/rt_*; do
  [ -d "$d" ] || continue
  tar -cf - "$d" | ssh "$host" "rm -rf $place/$(quoted "$d") && $unpack $place"
done
[ "$state" != none ] || state="(not under git)"
echo "$did $host:$engine; synced site $name $state (scene $version) to $host:$base/$name"
