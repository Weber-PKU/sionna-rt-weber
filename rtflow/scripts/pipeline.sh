#!/usr/bin/env bash
# Unattended tracked-world pipeline on a server (docs/TRACK_PIPELINE.md): run with automatic resume, check, pack.
# Usage, from the site folder (one holding .rtsite, e.g. ~/campus_rt), with the tools in ~/rtflow:
#   setsid nohup bash ~/rtflow/scripts/pipeline.sh <job.json> <projects_root> [gpu=1] [tries=6] \
#     > /dev/null 2>&1 < /dev/null &
# Writes <projects_root>/<name>/: runs/<site>/<name>/ (the run), pipeline.log, STATUS (one line: state and time),
# and after packing the project files (.rtviewer, rtlib/, docs/, CHECK.md, ...). STATUS ends as DONE or FAILED.
set -u
job=$1; root=$2; gpu=${3:-1}; tries=${4:-6}
code=$(cd "$(dirname "$0")/.." && pwd)                 # rtflow/: the tools
site_dir=${RT_SITE_ROOT:-$PWD}                          # the site: scene, worlds, job files
[ -f "$site_dir/.rtsite" ] || { echo "run from a site folder (.rtsite) or set RT_SITE_ROOT"; exit 2; }
cd "$site_dir"; export RT_SITE_ROOT=$(pwd)
PY=${PY:-$HOME/venvs/sionna_weber3/bin/python}
name=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$job")
site=$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('site','campus_pku'))" "$job")
proj=$root/$name; run=$proj/runs/$site/$name
mkdir -p "$run"
log=$proj/pipeline.log
status() { echo "$1 $(date '+%Y-%m-%d %H:%M:%S %Z')" > "$proj/STATUS"; echo "== $1 $(date)" >> "$log"; }
export CUDA_VISIBLE_DEVICES=$gpu
cp "$job" "$proj/job.json"
status "RUNNING"
ok=0
for k in $(seq 1 "$tries"); do
  echo "== attempt $k $(date)" >> "$log"
  $PY -s "$code/tools/track_run.py" "$job" "$run" >> "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -q '"complete": true' "$run/run.json"; then ok=1; break; fi
  echo "== attempt $k ended rc=$rc; disk: $(df -h "$run" | tail -1)" >> "$log"
  status "RETRYING after rc=$rc (attempt $k of $tries)"
  sleep 60
done
if [ $ok -ne 1 ]; then status "FAILED run did not complete after $tries attempts (see pipeline.log)"; exit 1; fi
status "CHECKING"
$PY -s "$code/tools/track_check.py" "$run" >> "$log" 2>&1
crc=$?
status "PACKING (check rc=$crc)"
$PY -s "$code/tools/pack_project.py" "$proj" "$job" >> "$log" 2>&1 || { status "FAILED packing (see pipeline.log)"; exit 1; }
if [ $crc -eq 0 ]; then status "DONE check pass"; else status "DONE check FAIL (rc=$crc; see CHECK.md)"; fi
