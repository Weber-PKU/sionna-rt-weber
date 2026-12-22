# Exports of tracked projects (`rtflow.export/1`)

`tools/track_export.py` is the only export of tracked runs. The RT viewer's Export panel writes the request and runs this tool, here or as commands for a server. The request and its defaults are described at the top of [`rtlib/exportspec.py`](../rtlib/exportspec.py).

An export is a folder `exports/<time>_<name>/`:

| File | Content |
|---|---|
| `export.json` | the request; what it was resolved to (links, ticks, antennas, frequency grid, port order, filters); `status` (`running`, `done`, `error`, `cancelled`); files; warnings; versions |
| `H_link<id>.npy` | layout `links`: complex64 [tick, frequency, port], one file per link |
| `<split>.pt`, `<split>_meta.json` | layout `dataset`: H complex64 [episode, tick, user, RBG, station port], `speed_kmh`, `user_speed_kmh`, `scenario`, `scenarios`; the files `eiwmac/data.py` of eiw_mac reads |
| `paths_link<id>_<tick>.npz` | path tables, in parts named by their first tick: arrays `p<n>_<field>` with one row per path and tick, n the pass (1 line of sight, reflections, diffraction; 2 diffuse; 3 transmission); fields `tick`, `chain`, `a` [2, ports], `tau`, `fd`, `k_t`, `k_r`, `types`, `objects` |

**Diffuse pass.**
- `none` leaves it out.
- `preview` uses the strongest diffuse paths the run keeps every 100 ms. They hold only for the station polarization and orientation they were solved for, and the tool refuses others.
- `full` re-solves the pass from the scatterers at every tick, for the antenna asked for (any polarization and orientation). A diffuse channel for ±45° ports cannot be mixed from V and H: on `pilot_8s` that is wrong by −6 dB.

**Filters** apply to every pass, and to channels and tables alike.

**Dataset layout.** An episode is one station over `episode_ms`, with the chosen users of that station. A user with two ports is combined to one layer with its strongest receive direction per RBG and tick, as in eiw_mac's v39 data. H is the physical path gain: no transmit power, noise or other-cell interference is folded in, unlike v39, and no scheduling limits are written.
