# CPU governor control run (18 January 2026)

One paired run per governor (YOLOv8s INT8, 640x480, about 60 s per phase) with CPU frequency, temperature and power logs.

| Governor | FPS without / with indexing | Change | Energy per inference | CPU frequency under load |
|---|---|---|---|---|
| `ondemand` | 4.503 / 4.496 | -0.15 % | +5.7 % | 2400 MHz, sigma 0 |
| `performance` (2.4 GHz) | 4.423 / 4.404 | -0.43 % | +2.6 % | 2400 MHz, sigma 0 |

The run was set up to test whether frequency scaling (DVFS) explains the +1.3 to +2.8 % throughput measured the day
before (`../indexing_overhead_pi.csv`). It does not support that hypothesis: the gain appears under neither governor, and
the CPU ran at its maximum frequency in both load phases. The mean of 2235 MHz (sigma 347 MHz) over the whole `ondemand`
log comes only from the idle-baseline phase. The cause of the earlier positive difference is open; the detection-only
phase always ran first. See thesis Sec. 5.3.2 and `experiments/revision/stage3_overhead_stats.py`.

Files: `indexing_*.csv` (results), `power_log_*.csv` (external meter), `*_cpu_metrics_*.json` (frequency, temperature),
`baseline_*.json` (idle power). Suffix `182823` / `182813` = `ondemand`, `183144` / `183135` = `performance`.
