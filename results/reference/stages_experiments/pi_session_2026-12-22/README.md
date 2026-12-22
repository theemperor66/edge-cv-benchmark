# Pi session, 22 December 2026

Raspberry Pi 5 (8 GB), Debian 13, kernel 6.18.65, governor `performance`; Renkforce case fan and Raspberry Pi power supply, 5 A (as in January and June); JT-TC66C read over Bluetooth on the host. Host script `scripts/revision/pi_session.py`,
worker `pi_worker_fixed.py` (corrected window timing), analysis `pi_session_analysis.py`, supervisor `pi_supervisor.py`.

| File | Content |
|---|---|
| `steps.jsonl` | one line per window: condition, start/end (Pi clock), inferences, single latencies, firmware flags, temperatures, records |
| `power.csv` | continuous power log (host clock; offset in `steps.jsonl`) |
| `pi_state.csv` | 1 Hz: time, SoC temperature, sysfs clock, `vcgencmd get_throttled`, real ARM clock |
| `analysis.json`, `env_comparison.json` | derived values used in the thesis |
| `blasdiag.log` | thread-contention diagnosis (COCO photos in original aspect ratio: compare only within the file) |
| `pi_sqlite_scaling*.csv`, `pi_clip_latency_*.csv` | search latency by database size; CLIP ViT-B/32 encoder latency |
| `pi_freeze_*.txt` | package versions of both environments (`cf` = conda-forge, `cv`/`pypi` = PyPI wheel) |
| `aborted_first_start/` | first two windows with 60 s length, before the design change |

Validity rule (fixed before data collection): a window with an active firmware flag (undervoltage, frequency cap, throttling, 80 C soft limit) does not count and is
repeated up to twice; every attempt stays in the file. Design changes, each based on flags only and documented in `pi_session.py`: 60 s to 40 s windows, 12 s windows
for hot conditions (`threads12`, `detr_short`, `yolo26`). Blocks that need root (`speedup18`, `longrun18`, `governor`) were not run.
Blocks: `speedup`, `threads` (stopped after two rounds, replaced by `threads12`), `indexing`, `longrun`, `repeats` (conda-forge default), `repeats_blas1`
(one OpenBLAS thread), `repeats_pypi`, `detr_short`, `yolo26`.
