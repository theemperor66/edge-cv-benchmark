#!/usr/bin/env python3
"""
Summarize the Orin end-to-end FPS+power results and compare to the Raspberry-Pi LiteRT
baseline. Prints a table; pass paths as argv or use defaults.

  orin_summarize.py [orin_fps_power.csv] [results_yolo_int8_pi_litert.csv]
"""
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # repository root
ORIN = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results/orin_fps_power.csv")
PI = sys.argv[2] if len(sys.argv) > 2 else str(REPO / "results_yolo_int8_pi_litert.csv")
ARCHS = ["yolov8s", "yolo26n", "yolo26s", "yolo12s"]


def load(p):
    p = Path(p).expanduser()
    return list(csv.DictReader(open(p))) if p.exists() else []


def fnum(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


def main():
    orin = load(ORIN)
    pi = load(PI)
    o = {(r["model"], r["precision"]): r for r in orin}
    # Pi: take the base int8 row per arch (ptq/qat are accuracy variants, ~same speed/power)
    pim = {}
    for r in pi:
        m, v = r.get("model", ""), r.get("variant", "")
        if v == "int8" and not m.endswith(("_ptq", "_qat")):
            pim.setdefault(m, r)

    print(f"\nOrin results: {ORIN}")
    print(f"Pi baseline : {PI}\n")
    hdr = f"{'model':9s} {'platform/prec':16s} {'FPS':>8s} {'lat ms':>7s} {'power W':>8s} {'J/inf':>7s} {'vs Pi FPS':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for a in ARCHS:
        pr = pim.get(a)
        pi_fps = fnum(pr["inference_rate"]) if pr else None
        if pr:
            print(f"{a:9s} {'Pi INT8 LiteRT':16s} {pi_fps:8.2f} {fnum(pr['mean_latency_ms']):7.1f} "
                  f"{fnum(pr['p_total_w']):8.2f} {fnum(pr['energy_per_inference_j']):7.3f} {'1.0x':>9s}")
        else:
            print(f"{a:9s} {'Pi INT8 LiteRT':16s} {'(no row)':>8s}")
        for prec in ("fp32", "fp16", "int8"):
            r = o.get((a, prec))
            if not r:
                print(f"{a:9s} {'Orin ' + prec.upper():16s} {'-- not built/run':>8s}")
                continue
            fps = fnum(r["fps"])
            sp = f"{fps / pi_fps:.1f}x" if pi_fps else "--"
            print(f"{a:9s} {'Orin ' + prec.upper():16s} {fps:8.2f} {fnum(r['mean_ms']):7.1f} "
                  f"{fnum(r['p_active_vdd_in_w']):8.2f} {fnum(r['energy_per_inf_total_j']):7.3f} {sp:>9s}")
        print()
    print("Notes: Orin power = tegrastats VDD_IN (total module); Pi power = TC66C wall input.")
    print("       FPS is end-to-end (preprocess+infer+NMS) on both platforms.")


if __name__ == "__main__":
    main()
