# Exports of tracked projects (`rtflow.export/2`)

`tools/track_export.py` is the only export of tracked runs. The RT viewer's Export view writes the request and runs this tool, here or as commands for a server. The request and its defaults are described at the top of [`rtlib/exportspec.py`](../rtlib/exportspec.py).

An export is a folder `exports/<time>_<name>/`:

| File | Content |
|---|---|
| `export.json` | the request; what it was resolved to (links, ticks, antennas, frequency grid, port order, filters); `axes` and `shape` of the channel; `status` (`running`, `done`, `stopped`, `error`); files; timing; warnings; versions |
| `H_link<id>.npy` | layout `links`: complex64 [tick, frequency, user port, station port], one file per link |
| `<split>.pt`, `<split>_meta.json` | layout `dataset`: H complex64 [episode, tick, user, RBG, station port], or with a user-port axis before the last (`user_ports: "both"`); `speed_kmh`, `user_speed_kmh`, `scenario`, `scenarios` |
| `paths_link<id>_<tick>.npz` | path tables, in parts named by their first tick: arrays `p<n>_<field>` with one row per path and tick, n the pass (1 line of sight, reflections, diffraction; 2 diffuse; 3 transmission); fields `tick`, `chain`, `a` [2, ports], `tau`, `fd`, `k_t`, `k_r`, `types`, `objects` |

**Stopping and going on.** Every 20 s the files are flushed and `state.json` notes how far they are complete. Run the same command on the same folder to go on after a stop or a crash; the result is identical to that of an uninterrupted export. A folder holding another request is refused, and so is one that another process is writing (`export.lock`, held only while a process lives).

**Time and size beforehand.** `--test` does a small piece of the export and writes only `test.json`: start-up time, time per link and tick, bytes of path tables per link and tick, and one channel.

**Time step.** Any multiple of the run's own step (`solve_ms`: 1 ms, or finer in newer runs). Below 1 ms, `tick` in the path tables is a fraction of a millisecond.

**Diffuse pass.**
- `none` leaves it out.
- `preview` uses the strongest diffuse paths the run keeps every 100 ms. They hold only for the station polarization and orientation they were solved for, and the tool refuses others.
- `full` re-solves the pass from the scatterers at every tick, for the antenna asked for (any polarization and orientation). A diffuse channel for ±45° ports cannot be mixed from V and H: on `pilot_8s` that is wrong by −6 dB.

**Filters** apply to every pass, and to channels and tables alike.

**Dataset layout.** An episode is one station over `episode_ms`, with the chosen users of that station. A user with two ports is by default combined to one layer with its strongest receive direction per RBG and tick, as in our scheduling data. H is the physical path gain: no transmit power, noise or other-cell interference is folded in, and no scheduling limits are written.
