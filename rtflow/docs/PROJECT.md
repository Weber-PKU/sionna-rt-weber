# The standard project (layout 1)

A project is one ray-tracing run with everything needed to look at it, check it and export from it. There are two kinds:

- **tracked**: a moving world in which every path is stored each millisecond;
- **static**: users at fixed positions, one snapshot.

Both have the same layout. `tools/pack_project.py` writes it and `tools/check_project.py` checks it; the RT viewer opens it. A project needs no site folder: it can be moved or copied to another computer.

## Layout

| Path | Content | Written |
|---|---|---|
| `.rtviewer` | the manifest the viewer reads: name, kind, where the run is | each packing |
| `README.md` | what the project is, in ten lines | each packing |
| `CHECK.md` | the acceptance check of the run | each packing |
| `PROVENANCE.json` | what made the run (engine, code, host, job, scene, antennas), where it was made, and the size and SHA-256 of every run file | each packing |
| `job.json` | the job that made the run | once |
| `runs/<site>/<name>/` | the run; its files are described in `docs/RUN_FORMAT*.md` | never changed after the check |
| `code/` | the tools that made the run, with `CODE_VERSION` (the commit) | once |
| `rtlib/` | the reader. It reads every earlier run of its format, so it follows rtflow; the library the run was *made* with is the commit in `code/CODE_VERSION` | each packing |
| `docs/` | the documents above | each packing |
| `exports/<time>_<name>/` | exports, each with an `export.json` ([EXPORT_FORMAT.md](EXPORT_FORMAT.md)) | by exports |
| `STATUS`, `pipeline.log` | the unattended pipeline's record (absent when a run was packed by hand) | by the pipeline |

Nothing else belongs in the folder. The project, its folder, its job and its run have the same name.

## Use

```bash
python -s $RTFLOW/tools/pack_project.py <project> [<job.json>]     # pack, or bring an earlier project to this layout
python -s $RTFLOW/tools/check_project.py <project> [--quick]        # exit code 0: standard and unchanged
```

`scripts/pipeline.sh` does run, check and pack on a server, for both kinds; `scripts/fetch_project.sh` copies a project back and checks it.
