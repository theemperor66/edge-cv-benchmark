#!/usr/bin/env python3
"""
Aggregate a multi-rep Orin FPS+power CSV into mean +/- 95% CI per (model, precision),
and show the Pi LiteRT baseline alongside. Reports the INCREMENTAL compute power/energy
(VDD_IN_active - VDD_IN_idle), which matches the thesis P_compute / E_inf convention and
largely cancels the module-vs-wall measurement-boundary offset. 95% CI via t-distribution.

  orin_aggregate.py [orin_fps_power_n5.csv] [results_yolo_int8_pi_litert.csv]
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ORIN = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results/orin_fps_power_n5.csv")
PI = sys.argv[2] if len(sys.argv) > 2 else str(REPO / "results_yolo_int8_pi_litert.csv")
ARCHS = ["yolov8s", "yolo26n", "yolo26s", "yolo12s"]
PRECS = ["fp32", "fp16", "int8"]
COLS = ("fps", "mean_ms", "p_active_vdd_in_w", "p_compute_vdd_in_w",
        "energy_per_inf_total_j", "energy_per_inf_compute_j")
TCRIT = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def load(p):
    p = Path(p).expanduser()
    return list(csv.DictReader(open(p))) if p.exists() else []


def stats(xs):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(xs) / n
    if n < 2:
        return m, 0.0, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, sd, TCRIT.get(n - 1, 1.96) * sd / math.sqrt(n)


def main():
    g = defaultdict(lambda: defaultdict(list))
    for r in load(ORIN):
        k = (r["model"], r["precision"])
        for c in COLS:
            try:
                g[k][c].append(float(r[c]))
            except (KeyError, ValueError):
                pass
    pim = {}
    for r in load(PI):
        if r.get("variant") == "int8" and not r["model"].endswith(("_ptq", "_qat")):
            pim.setdefault(r["model"], r)

    n = max((len(v["fps"]) for v in g.values()), default=0)
    print(f"\nOrin: {ORIN}  (n={n} reps/config)")
    print(f"Pi  : {PI}\n")
    print(f"{'model':9s} {'platform/prec':18s} {'FPS (±95%CI)':>18s} {'lat ms':>7s} "
          f"{'P_comp W (±CI)':>17s} {'E_comp J (±CI)':>16s}")
    print("-" * 88)
    for a in ARCHS:
        pr = pim.get(a)
        if pr:
            print(f"{a:9s} {'RPi5 INT8/LiteRT':18s} {float(pr['inference_rate']):8.2f}{'':10s} "
                  f"{float(pr['mean_latency_ms']):7.0f} {float(pr['p_compute_w']):7.2f}{'':10s} "
                  f"{float(pr['energy_per_inference_j']):6.3f}")
        for p in PRECS:
            gg = g.get((a, p))
            if not gg:
                print(f"{a:9s} {'Orin ' + p.upper():18s} {'(missing)':>18s}")
                continue
            fm, _, fci = stats(gg["fps"])
            lm, _, _ = stats(gg["mean_ms"])
            pcm, _, pcci = stats(gg["p_compute_vdd_in_w"])
            ecm, _, ecci = stats(gg["energy_per_inf_compute_j"])
            print(f"{a:9s} {'Orin ' + p.upper() + '/TRT':18s} {fm:8.2f} ± {fci:5.2f}{'':3s} "
                  f"{lm:7.1f} {pcm:6.2f} ± {pcci:5.2f}{'':2s} {ecm:6.3f} ± {ecci:5.3f}")
        print()
    print(f"n={n}, 95% CI via t-distribution. P_comp/E_comp = incremental over idle "
          f"(Orin: VDD_IN active-idle; Pi: TC66C total-idle).")


if __name__ == "__main__":
    main()
