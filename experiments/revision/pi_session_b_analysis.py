#!/usr/bin/env python3
"""Analysis of the second Pi session of 22 December 2026 (blocks newint8, phase1, proto). Raw: stages_experiments/pi_session_2026-12-22b/{steps.jsonl,power.csv,pi_state.csv} -> analysis_b.json
Validity is recomputed for ALL windows with one rule: ok, no undervoltage/cap/throttling, mean real clock >= 2388 MHz, right thread count, last SoC reading before START <= 60 C.
Unit of analysis = window: median latency (p95 from the pooled samples), total and incremental energy per inference; mean and 95 % t-interval over the windows."""
import csv, json, math, os, statistics as st, collections
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results", "reference")); D = os.environ.get("SESSION", f"{R}/stages_experiments/pi_session_2026-12-22b"); T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
S = [json.loads(l) for l in open(f"{D}/steps.jsonl")]; P = sorted((float(r["t_host"]), float(r["power_w"])) for r in csv.DictReader(open(f"{D}/power.csv"))); X = []
for l in open(f"{D}/pi_state.csv"):
    q = l.strip().split(",")
    if len(q) == 5:
        try: X.append((float(q[0]), int(q[1]) / 1000, int(q[3], 16), int(q[4]) / 1e6))
        except ValueError: pass
def power(t0, t1, off, lag=0.35, cut=1.0):                       # Pi clock -> host clock; first second cut (meter lag about 0.35 s)
    v = [w for t, w in P if t0 - off + lag + cut <= t <= t1 - off + lag]; return (st.mean(v), len(v)) if len(v) >= 3 else (None, len(v))
idle = collections.defaultdict(dict)
for s in S:
    if s["kind"] == "idle": idle[s["block"]][(s.get("round"), s.get("cond"))] = power(s["t0"], s["t1"], s["clock_offset_s"], cut=0)[0]
base = {b: st.mean(v for v in q.values() if v) for b, q in idle.items()}
def ci(v):
    if not v: return None
    m = st.mean(v); h = T95.get(len(v) - 1, 2.3) * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else None; return dict(mean=m, n=len(v), half95=h, cv_pct=100 * st.stdev(v) / m if len(v) > 1 else None)
W = []
for s in S:
    if s["kind"] != "gated" or not s.get("ok"): W += [dict(block=s["block"], model=s.get("model"), round=s.get("round"), valid=False, why=["failed: " + str(s.get("error"))[:80]])] if s["kind"] == "gated" else []; continue
    x = [q for q in X if s["t0"] <= q[0] <= s["t1"]]; g = [q[1] for q in X if s["t0"] - 5 <= q[0] < s["t0"]]
    why = [n for n, b in (("no state", not x), ("hard flag", any(q[2] & 7 for q in x)), ("clock", bool(x) and st.mean(q[3] for q in x) < 2388), ("threads", s.get("threads_used") != s.get("threads")), ("start temperature", not g or g[-1] > 60)) if b]
    pw, npw = power(s["t0"], s["t1"], s["clock_offset_s"]); per = s["window_s"] / s["n"]; b = base.get(s["block"])
    W.append(dict(block=s["block"], model=s["model"], cond=s.get("cond"), round=s["round"] if s.get("round") is not None else 0, attempt=s["attempt"], valid=not why, why=why, soft=any(q[2] & 8 for q in x), n=s["n"], median_ms=st.median(s["samples_ms"]), mean_ms=1000 * per, samples=s["samples_ms"], det=s.get("detections_per_image"),
                  p_total=pw, e_total=pw * per if pw else None, e_inc=(pw - b) * per if pw and b else None, start=g[-1] if g else None, tmax=max((q[1] for q in x), default=None)))
out = dict(rule=__doc__.split("\n")[1], idle_w=base, windows=dict(all=len(W), valid=sum(w["valid"] for w in W), soft_limit_only=sum(bool(w["valid"] and w["soft"]) for w in W)), invalid=[{k: w.get(k) for k in ("block", "model", "round", "why")} for w in W if not w["valid"]], models={})
for b in ("newint8", "phase1", "mmfp", "y26v"):  # block y26 is invalid: Ultralytics 8.3.250 does not know the YOLO26 head (about 1 instead of 4.4 detections per image)
    q = out["models"][b] = {}
    for m, c in dict.fromkeys((w["model"], w.get("cond")) for w in W if w["block"] == b):
        v = {}
        for w in W:
            if w["block"] == b and (w["model"], w.get("cond")) == (m, c) and w["valid"] and w["round"] not in v: v[w["round"]] = w
        thr = not v                                        # no unthrottled window at all: use the throttled ones and say so (rule added 13:35, before the first phase1 window)
        if thr: v = {w['round']: w for w in W if w['block'] == b and (w['model'], w.get('cond')) == (m, c) and w['why'] and set(w['why']) <= {'hard flag', 'clock'}}
        v = list(v.values()); pool = sorted(x for w in v for x in w["samples"])
        q[m + (f":{c}" if c else "")] = dict(throttled=thr and bool(v), n_windows=len(v), n_inferences=len(pool), median_ms=ci([w["median_ms"] for w in v]), mean_ms=ci([w["mean_ms"] for w in v]), p95_ms=pool[min(len(pool) - 1, math.ceil(.95 * len(pool)) - 1)] if len(pool) >= 20 else None, max_ms=pool[-1] if pool else None, fps=ci([1000 / w["mean_ms"] for w in v]),
            e_total=ci([w["e_total"] for w in v if w["e_total"]]), e_inc=ci([w["e_inc"] for w in v if w["e_inc"]]), p_total=ci([w["p_total"] for w in v if w["p_total"]]), det=st.mean(w["det"] for w in v) if v and v[0]["det"] is not None else None, by_round={w["round"]: w["median_ms"] for w in v}, e_by_round={w["round"]: w["e_inc"] for w in v})
def ratio(b, a, c, k="by_round"):
    q = out["models"][b]; r = [math.log(q[a][k][i] / q[c][k][i]) for i in q.get(a, {}).get(k, {}) if i in q.get(c, {}).get(k, {}) and q[a][k][i] and q[c][k][i]]
    if not r: return None
    m = st.mean(r); h = T95[len(r) - 1] * st.stdev(r) / math.sqrt(len(r)) if len(r) > 1 else 0; return dict(ratio=math.exp(m), lo=math.exp(m - h), hi=math.exp(m + h), n=len(r))
out["ratios"] = {f"{m}:{a}/{c}:{n}": ratio("newint8", f"new_{m}_{a}", f"new_{m}_{c}", k) for m in ("yolov8n", "yolov8s", "yolo12n", "yolo12s", "yolo26s") for a, c in (("fp32", "dyn"), ("fp32", "static"), ("dyn", "static")) for n, k in (("latency", "by_round"), ("energy", "e_by_round"))}
G = collections.defaultdict(list)
for s in S:
    if s["kind"] == "proto" and s.get("ok"):
        r = s["result"]; pw, _ = power(s["t0"], s["t1"], s["clock_offset_s"]); G[f"{s['mode']}@{s['prefill']}"].append(dict(round=s["round"], fps=r["fps"], frames=r["frames"], stored=r["records_stored"], expected=r["records_expected"], wrong=r["class_queries_wrong"], err=r["writer_error"], q=r["query_total_ms"], qdb=r["query_db_ms"], queries=r["queries"], rejected=r["rejected"], depth=r["queue_depth"], wait=r["queue_wait_ms"], batch=r["writer_batch_ms"], sync=r["sync_write_ms"], hard=s.get("hard_flag"), mhz=s.get("arm_mhz_mean"), p_total=pw))
out["proto"] = {k: dict(fps=ci([x["fps"] for x in v if not x["hard"]]), runs=v) for k, v in G.items()}
json.dump(out, open(f"{D}/analysis_b.json", "w"), indent=1)
if __name__ == "__main__":
    f = lambda c, n=1: "-" if not c else f"{c['mean']:.{n}f}" + (f" ±{c['half95']:.{n}f}" if c["half95"] is not None else "")
    print("idle", {k: round(v, 3) for k, v in base.items()}, out["windows"], "invalid", out["invalid"][:6])
    for b, q in out["models"].items():
        for m, v in q.items(): print(b, f"{m:28}", "win", v["n_windows"], "inf", v["n_inferences"], "| median ms", f(v["median_ms"]), "| fps", f(v["fps"], 2), "| E_inc", f(v["e_inc"], 3), "| E_tot", f(v["e_total"], 3), "| det", None if v["det"] is None else round(v["det"], 2))
    for k, v in out["ratios"].items():
        if v: print(k, f"{v['ratio']:.2f} [{v['lo']:.2f}; {v['hi']:.2f}]", v["n"])
    for k, v in out["proto"].items(): print(k, f(v["fps"], 3), [(x["stored"] == x["expected"], x["wrong"], x["queries"], x["q"] and round(x["q"]["p95"], 1)) for x in v["runs"]])
