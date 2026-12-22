#!/usr/bin/env bash
# Copy the committed tools and a site to a server. Run from the site folder (one holding .rtsite).
#   <rtflow>/scripts/sync_server.sh <host> [scene_version=the one of .rtsite]
# - tools: git HEAD of this sionna-rt-weber checkout, folder rtflow/  ->  <host>:~/rtflow  (with CODE_VERSION)
# - site:  git HEAD of the site folder                                ->  <host>:~/<site name from .rtsite>
#   plus the generated scene exports of one version (not in git): modeling/<site>/<version>/rt and rt_*.
set -euo pipefail
host=$1
code=$(cd "$(dirname "$0")/.." && pwd)
[ -f .rtsite ] || { echo "run from the site folder (.rtsite)"; exit 2; }
PY=${PYTHON:-python}
site=$($PY -c "import json; print(json.load(open('.rtsite'))['site'])")
name=$($PY -c "import json; print(json.load(open('.rtsite')).get('name', 'site'))")
ver=${2:-$($PY -c "import json; print((json.load(open('.rtsite')).get('scene') or {}).get('version', ''))")}
[ -n "$ver" ] || { echo "name the scene version: sync_server.sh <host> <version>, or \"scene\" in .rtsite"; exit 2; }
cv=$(git -C "$code" rev-parse --short HEAD)
git -C "$code/.." archive --format=tar HEAD rtflow | ssh "$host" 'rm -rf ~/rtflow.new && mkdir -p ~/rtflow.new && tar --warning=no-timestamp -x -C ~/rtflow.new && rm -rf ~/rtflow && mv ~/rtflow.new/rtflow ~/rtflow && rmdir ~/rtflow.new'
ssh "$host" "echo $cv > ~/rtflow/CODE_VERSION"
git archive --format=tar HEAD | ssh "$host" "mkdir -p ~/$name && tar --warning=no-timestamp -x -C ~/$name"
for d in modeling/$site/$ver/rt modeling/$site/$ver/rt_*; do       # the export and its variants
  [ -d "$d" ] || continue
  ssh "$host" "rm -rf ~/$name/$d && mkdir -p ~/$name/modeling/$site/$ver"
  scp -q -r "$d" "$host:~/$name/modeling/$site/$ver/"
done
ssh "$host" "cd ~/$name && echo $(git rev-parse --short HEAD) > SITE_VERSION"
echo "synced tools $cv to $host:~/rtflow and site $name $(git rev-parse --short HEAD) (scene $ver) to $host:~/$name"
