# Exports

An export turns a run into files for other programs: channels for any antennas and frequencies, tables of paths, or a training dataset. A request says what you want, and every field of it may be left out:

```python
from sionna.rt.sim import export_run

request = {"links": [0, 5], "t0_ms": 0, "t1_ms": 1000, "step_ms": 1, "freq": "prb",
           "settings": {"bs": {"num_rows": 8}, "ue": {"polarization": "V"}}}
export_run("my_run", request, "my_export")
```

From the shell, put the request into a JSON file: `python -m sionna.rt.sim export my_run request.json my_export`.

| Field | Meaning | Default |
|---|---|---|
| `links` | link ids, or `"all"` | all |
| `t0_ms`, `t1_ms` | time range, both ends included | the whole run |
| `step_ms` | time step, a multiple of the run's own | 1, or the run's if longer |
| `channels` | write channels | true |
| `paths` | write tables of paths | false |
| `freq` | `"rbg"` or `"prb"`: at the centres of resource block groups or of resource blocks | `"rbg"` |
| `diffuse` | `"none"`, `"preview"` or `"full"`, see below | `"none"` |
| `filters` | `classes` (`los`, `specular`, `diffraction`, `diffuse`), `depths` (numbers of interactions), `materials_off`: use only these paths | all paths |
| `settings.bs` | `num_rows`, `num_cols`, `vertical_spacing`, `horizontal_spacing`, `pattern`, `polarization`, `orientation_deg` of the station | as in the run |
| `settings.ue` | `pattern`, `polarization`, `orientation_deg` of the user | as in the run |
| `settings.freq` | `num_prb`, `scs_khz`, `rbg_size` | as in the run |
| `settings.tau_ref` | `"absolute"`, or `"los"`: delays count from the straight distance | `"absolute"` |
| `layout` | `"links"` or `"dataset"` | `"links"` |
| `episode_ms` | dataset: length of an episode | 1000 |
| `split` | dataset: name of the file | `"test"` |
| `user_ports` | dataset: `"combined"` or `"both"` | `"combined"` |
| `station_gain` | also write how strongly every chosen user receives each station of the run, see below | true for `dataset`, else false |
| `device` | `"cuda"`, `"cpu"` or `"numpy"` | `"cuda"`, else the CPU |

The folder of the export then holds:

- `export.json`: The request, what it was resolved to (links, times, antennas, frequencies, order of the ports), `axes` and `shape` of the channel, `status` (`running`, `done`, `error`), files, warnings and versions.
- `H_link<id>.npy`: Layout `links`: complex64 [tick, frequency, user port, station port]. Ports count the slants of the antenna first, then the elements of the panel column by column from the top left.
- `<split>.pt`, `<split>_meta.json`: Layout `dataset`: `H` complex64 [episode, tick, user, RBG, station port] for PyTorch. An episode is one station during `episode_ms` with all its chosen users. A user with two ports is combined to one layer along its strongest receive direction; `"both"` keeps an axis for the ports instead. `H` is the physical path gain. Transmit power, noise and interference are not included.
- `paths_link<id>_<tick>.npz`: Tables of paths in parts named by their first time: arrays `p<pass>_<column>` with one row per path and time, and the columns `tick`, `chain`, `a` [2, ports], `tau`, `fd`, `k_t`, `k_r`, `types`, `objects`.

**Interference.** `station_gain` holds the mean of |H|² over frequencies, user ports and station ports, for every station of the run, also when only the serving links are exported. Multiplied by the transmit power of a station, it is what one antenna of the user receives while that station serves others at full load. The interference of a user is the sum over all stations but the serving one. Power and noise are left to you:

```python
gain = np.load("my_export/station_gain.npy")               # [tick, user, station]; NaN where the run has no such link
order = json.load(open("my_export/export.json"))["station_gain"]
serving = order["stations"].index("J")
interference = 10 ** ((33 - 30) / 10) * (np.nansum(gain, -1) - gain[..., serving])      # W, all stations at 33 dBm
```

In a dataset it is the entry `station_gain` of `<split>.pt`, [episode, user, station], on average over the episode. The links that are not exported have to be computed for it, so exporting only the serving links of four stations takes up to four times as long as without it. It uses the antennas, `filters` and `diffuse` of the request.

**Diffuse paths.** `none` leaves them out. A still run holds all of its diffuse paths, and `preview` and `full` both use them. A moving run holds the strongest every `preview_ms`, which is what `preview` uses, and `full` solves all of them again at every time on a GPU. Stored diffuse paths hold for the polarisation and orientation the station was traced with, and other antennas are refused. Mixing a channel for 45 degree elements from V and H would be wrong by -6 dB.

**Stopping and going on.** About every 20 s the files are flushed and `state.json` notes how far they are complete. Start the same export again after a stop or a crash and it goes on from there, with the same files at the end. A folder that holds another request is refused, and so is one that another process is writing.

**Time and size beforehand.** `--test` does a small piece and writes `test.json`: seconds to start, seconds per link and time, bytes of path tables per link and time, and one channel to look at.
