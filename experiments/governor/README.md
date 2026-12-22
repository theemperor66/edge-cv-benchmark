# CPU governor / DVFS control

A control experiment for an apparent negative indexing overhead (+1.3 to +2.8 %
throughput with indexing). It tests whether CPU frequency scaling (DVFS) under the
default `ondemand` governor explains the effect. It does not: neither governor
reproduces the gain, and the frequency log shows 2400 MHz under load in both runs.
The cause is a timing error: a monitoring thread extends the detection-only window by up
to 0.5 s (`experiments/revision/stage3_monitor_bias.py`, thesis Sec. 5.3.2).

The experiment runs on the Raspberry Pi 5. It drives the Stage-3 indexing
benchmark twice -- once under the default governor and once pinned to
`performance` -- while logging CPU frequency, then compares the two.

| Script | Role |
|--------|------|
| `set_cpu_governor.py` | Set and verify the CPU governor (requires sudo) |
| `monitor_cpu_metrics.py` | Log CPU frequency, temperature, and governor during a run |
| `test_cpu_governor_hypothesis.py` | Driver: runs the benchmark under fixed vs. dynamic frequency |
| `analyze_cpu_governor_test.py` | Analyse the paired result and produce the comparison figure |

Run the paired test on the Pi (results go to `results/governor/`):

```
python experiments/governor/test_cpu_governor_hypothesis.py \
    --benchmark-script experiments/stage3_indexing/benchmark_sqlite_vec.py \
    --model yolov8s --variant int8
python experiments/governor/analyze_cpu_governor_test.py --test-dir results/governor
```

Setting the governor requires `sudo`; see `set_cpu_governor.py`.
