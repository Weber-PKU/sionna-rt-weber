#!/usr/bin/env bash
# Unattended pipeline on a server: check the job, run it, check the run, pack it into a standard project (docs/PROJECT.md)
# and check the project. A job with a "world" is a tracked run (docs/TRACK_PIPELINE.md; a crash resumes at the last block),
# any other job a static one (docs/STATIC_PIPELINE.md).
# Usage, from the site folder (one holding .rtsite), with the tools in ~/rtflow:
#   setsid nohup bash ~/rtflow/scripts/pipeline.sh <job.json> <projects_root> [gpu=0] [tries=6] \
#     > /dev/null 2>&1 < /dev/null &
# Writes <projects_root>/<name>/: runs/<site>/<name>/ (the run), pipeline.log, STATUS (one line: state and time),
# and after packing the project files (.rtviewer, rtlib/, docs/, CHECK.md, ...). STATUS ends as DONE or FAILED.
# A job with a mistake ends at once as FAILED, before the GPU is used; only a run that broke is tried again.
set -u
job=$1; root=$2; gpu=${3:-0}; tries=${4:-6}
code=$(cd "$(dirname "$0")/.." && pwd)                 # rtflow/: the tools
site_dir=${RT_SITE_ROOT:-$PWD}                          # the site: scene, worlds, job files
[ -f "$site_dir/.rtsite" ] || { echo "run from a site folder (.rtsite) or set RT_SITE_ROOT"; exit 2; }
cd "$site_dir"; export RT_SITE_ROOT=$(pwd)
PY=${PY:-$HOME/venvs/sionna_weber3/bin/python}
[ -x "$PY" ] || { echo "no Python at $PY: set PY to the Python that has sionna-rt weber.3"; exit 2; }
field() { "$PY" -c "import json,sys; j=json.load(open(sys.argv[1])); s=json.load(open('.rtsite')); print({'name': j['name'], 'site': j.get('site') or s['site'], 'kind': 'tracked' if 'world' in j else 'static'}[sys.argv[2]])" "$job" "$1"; }
name=$(field name) && site=$(field site) && kind=$(field kind) || { echo "cannot read the job $job"; exit 2; }
if [ $kind = tracked ]; then make=track_run.py; check=track_check.py; else make=stage3_run.py; check=check_run.py; fi
proj=$root/$name; run=$proj/runs/$site/$name
mkdir -p "$run"
log=$proj/pipeline.log
status() { echo "$1 $(date '+%Y-%m-%d %H:%M:%S %Z')" > "$proj/STATUS"; echo "== $1 $(date)" >> "$log"; }
export CUDA_VISIBLE_DEVICES=$gpu
if ! $PY -s "$code/tools/job.py" check "$job" >> "$log" 2>&1; then
  tail -20 "$log"; status "FAILED the job has mistakes (see pipeline.log)"; exit 1
fi
cp "$job" "$proj/job.json"
status "RUNNING"
ok=0
for k in $(seq 1 "$tries"); do
  echo "== attempt $k $(date)" >> "$log"
  $PY -s "$code/tools/$make" "$job" "$run" >> "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -q '"complete": true' "$run/run.json"; then ok=1; break; fi
  echo "== attempt $k ended rc=$rc; disk: $(df -h "$run" | tail -1)" >> "$log"
  status "RETRYING after rc=$rc (attempt $k of $tries)"
  [ "$k" -lt "$tries" ] && sleep 60
done
if [ $ok -ne 1 ]; then status "FAILED run did not complete after $tries attempts (see pipeline.log)"; exit 1; fi
status "CHECKING"
$PY -s "$code/tools/$check" "$run" >> "$log" 2>&1
crc=$?
status "PACKING (check rc=$crc)"
$PY -s "$code/tools/pack_project.py" "$proj" "$job" >> "$log" 2>&1 || { status "FAILED packing (see pipeline.log)"; exit 1; }
if [ $crc -ne 0 ]; then status "DONE check FAIL (rc=$crc; see CHECK.md)"; exit 0; fi
if $PY -s "$code/tools/check_project.py" "$proj" --quick >> "$log" 2>&1; then status "DONE check pass"
else status "DONE check FAIL (the project is not standard; see pipeline.log)"; fi
