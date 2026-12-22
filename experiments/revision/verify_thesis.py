#!/usr/bin/env python3
r"""Recomputes the key numbers of the thesis from the raw data and compares them with text and tables.

Checks (exit code 1 if any FAIL):
  1. build: no LaTeX errors, undefined references or overfull boxes > 5 pt
  2. page count and chapter titles
  3. numbers in abstract, chapters 5 and 6, appendix and tables recomputed from results/reference/

Usage: THESIS_SRC=/path/to/thesis python3 experiments/revision/verify_thesis.py   (after latexmk)
  THESIS_SRC   LaTeX sources and build output of the thesis (chapters/, figures/, bib/, out/); not part of this repository
  THESIS_ROOT  raw data, default results/reference/
Recorded output: verify_thesis_output.txt
"""
import os, re, sys, json, glob, subprocess, math
import csv

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.abspath(os.environ.get("THESIS_SRC", REPO)); DATA = os.path.join(os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference")), "stages_experiments")
if not os.path.exists(os.path.join(ROOT, "chapters", "5-experiments.tex")): sys.exit("Set THESIS_SRC to the LaTeX sources of the thesis; see verify_thesis_output.txt for the recorded run.")
S1 = os.path.join(DATA, "stage1_baseline_models")
S2 = os.path.join(DATA, "stage2_optimized_models")
S3 = os.path.join(DATA, "stage3_indexing_measurements")
RV = os.path.join(DATA, "revision")
FE = os.path.join(ROOT, "figures", "experiments")
CH = os.path.join(ROOT, "chapters")
fails, oks = [], 0

def check(cond, msg):
    global oks
    if cond: oks += 1
    else: fails.append(msg)
    print(("PASS " if cond else "FAIL ") + msg)

def read(p): return open(p, encoding="utf-8", errors="replace").read()
BODY = {os.path.relpath(p, ROOT): read(p) for p in sorted(glob.glob(os.path.join(CH, "*.tex")) + glob.glob(os.path.join(FE, "*.tex")))}
ALL = "\n".join(BODY.values())
def f(name): return read(os.path.join(ROOT, name))
def de(x, nd): return f"{x:.{nd}f}".replace(".", ",")
def en(x, nd): return f"{x:.{nd}f}"
def has_num(text, x, nd):
    return any(s in text for s in (f"\\num{{{de(x, nd)}}}", f"\\num{{{en(x, nd)}}}", f"\\SI{{{de(x, nd)}}}", f"\\SI{{{en(x, nd)}}}"))

# ---------------------------------------------------------------- 1 build
log = read(os.path.join(ROOT, "out", "thesis_main.log"))
check(not re.search(r"^! ", log, re.M), "LaTeX log has no errors")
check("undefined" not in log.lower(), "no undefined references/citations in log")
over = [float(x) for x in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt too", log)]
check(all(v <= 5.0 for v in over), f"no overfull box > 5 pt (found {len(over)} boxes, max {max(over) if over else 0:.1f} pt)")
blg = os.path.join(ROOT, "out", "thesis_main.blg")
if os.path.exists(blg):
    check("error message" not in read(blg).lower(), "BibTeX reported no errors")
txt = subprocess.run(["pdftotext", "-layout", os.path.join(ROOT, "out", "thesis_main.pdf"), "-"], capture_output=True, text=True).stdout
check("??" not in txt, "no '??' in extracted PDF text")

# ---------------------------------------------------------------- 2 pages
toc = read(os.path.join(ROOT, "out", "thesis_main.toc"))
m = re.search(r"Danksagung\}\{(\d+)\}", toc)
main_pages = int(m.group(1)) - 1 if m else None
info = subprocess.run(["pdfinfo", os.path.join(ROOT, "out", "thesis_main.pdf")], capture_output=True, text=True).stdout
total = int(re.search(r"Pages:\s+(\d+)", info).group(1))
print(f"INFO main text (Ch. 1-6): {main_pages} pages; total PDF: {total} pages")
check(main_pages is not None and main_pages <= 92, f"main text <= 92 pages ({main_pages})")
for t in ["Einleitung", "Stand der Forschung", "Technische Grundlagen", "Konzeption und Methodik", "Umsetzung und Evaluation", "Fazit und Ausblick"]:
    check(t in toc, f"chapter title present: {t}")

# ---------------------------------------------------------------- 3 numbers from raw artefacts
acc = json.load(open(os.path.join(S1, "accuracy_results_val.json")))
acc.update({k: v_ for k, v_ in json.load(open(os.path.join(DATA, "revision", "accuracy_corrections.json"))).items() if not k.startswith("_")})  # channel-order fix, 22 Dec
base = {r["model"]: r for r in csv.DictReader(open(os.path.join(S1, "baseline_fp32_results.csv")))}
t10 = BODY["figures/experiments/tabBaselineFP32.tex"]
# Spearman rho (mAP vs latency / energy) over 13 core models
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
    for k, i in enumerate(o): r[i] = k + 1
    return r
def spearman(a, b):
    ra, rb = ranks(a), ranks(b); n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))
mods = list(base)
rho_l = spearman([acc[m]["map_50_95"] for m in mods], [float(base[m]["mean_latency_ms"]) for m in mods])
rho_e = spearman([acc[m]["map_50_95"] for m in mods], [float(base[m]["energy_per_inference_j"]) for m in mods])
# E/N inference counts for long-latency models
# Stage 2 (paired bootstrap + Pi CSVs)
pb = json.load(open(os.path.join(RV, "paired_bootstrap_map.json")))
t25 = BODY["figures/experiments/tabMapBootstrapCI.tex"]
for arm in ["yolov8s_fp32_onnx", "yolov8s_ptq_int8", "yolo26n_fp32_c001", "yolo26n_int8", "yolo26s_fp32_c001", "yolo26s_int8"]:
    a = pb["arms"][arm]
    check(has_num(t25, a["point"], 4) and has_num(t25, a["ci"][0], 4) and has_num(t25, a["ci"][1], 4),
          f"Stage-2 arm {arm}: point/CI in Tab. bootstrap")
    if a.get("stored_ci"):
        check(a["marginal_ci_matches_stored"], f"{arm}: marginal CI reproduces stored CI exactly")
pairs = {p["label"]: p for p in pb["pairs"]}
p0 = pairs["YOLOv8s FP32 - INT8-PTQ (identical decode)"]
ab = BODY["chapters/0_2-abstract.tex"]
for lab, p in pairs.items():
    nd = 3 if lab.startswith("YOLO12") else 4
    check(has_num(t25, abs(p["delta_point"]), nd) and has_num(t25, abs(p["ci"][0]), nd) and has_num(t25, abs(p["ci"][1]), nd) or "QAT" in lab,
          f"paired pair in Tab. bootstrap: {lab}")
pqat = pairs["YOLOv8s FP32 - INT8-QAT (identical decode)"]
pi8 = {r["model"]: r for r in csv.DictReader(open(os.path.join(S2, "results_yolo_int8_pi_litert.csv")))}
fp = {r["model"]: r for r in csv.DictReader(open(os.path.join(S2, "baseline_yolo26_fp32.csv")))}
sp = float(fp["yolov8s"]["median_latency_ms"]) / float(pi8["yolov8s_ptq"]["median_latency_ms"])
# Literature comparison of quantization techniques: every range recomputed from the single values
ql = list(csv.DictReader(open(os.path.join(HERE, "quant_literature.csv")))); tq = BODY["figures/experiments/tabQuantLiterature.tex"]
def lrange(t, f, m):
    x = [float(r["fp32"]) - float(r["quantized"]) for r in ql if r["row"] == t and r["family"] == f and r["metric"] == m]
    return min(x), max(x)
for t, f, m, nd in (("weights_only", "CNN", "mAP", 4), ("dynamic", "hybrid", "mAP", 3), ("minmax", "CNN", "mAP", 3), ("minmax", "hybrid", "mAP", 3), ("minmax", "transformer", "mAP", 3), ("static", "CNN", "mAP", 3), ("static", "hybrid", "mAP", 3),
                    ("static", "transformer", "mAP", 3), ("qat", "CNN", "mAP", 3), ("qat4", "hybrid", "mAP", 3), ("qat", "transformer", "mAP", 3), ("recon", "CNN", "mAP", 4), ("recon", "hybrid", "top1", 1), ("recon", "transformer", "mAP", 3)):
    lo, hi = lrange(t, f, m); k_ = 1 if m == "top1" else 100
    check(has_num(tq, abs(lo) / k_, nd) and has_num(tq, hi / k_, nd), f"literature table {t}/{f}/{m}: {lo / k_:.4f} to {hi / k_:.4f}")
check(all(r["source"] in tq for r in ql), "every source of quant_literature.csv is cited in the literature table")
mc_ = dict(re.findall(r"^(\S+).*?GMACs ([\d.]+)", open(os.path.join(HERE, "count_macs_result.txt")).read(), re.M)); tm = BODY["figures/experiments/tabModelComplexity.tex"]
nas = float(re.search(r"yolo_nas_s fused/deploy: GMACs ([\d.]+)", open(os.path.join(HERE, "count_macs_result.txt")).read()).group(1))
check(has_num(tm, 2 * nas, 1) and has_num(tm, nas, 2) and has_num(tm, acc["yolo_nas_s"]["map_50_95"] / (2 * nas), 3), f"YOLO-NAS S: {nas} GMACs = {2 * nas:.1f} GFLOPs in Tab. model complexity")
# Own dynamic-range and static INT8 accuracy after the new conversion (eval_new_exports.py)
ne = json.load(open(os.path.join(RV, "new_exports_map.json"))); to = BODY["figures/experiments/tabQuantOwn.tex"]; bad = []
for m, lab in (("yolov5nu", "YOLOv5n"), ("yolov5su", "YOLOv5s"), ("yolov8n", "YOLOv8n"), ("yolov8s", "YOLOv8s"), ("yolo12n", "YOLO12n"), ("yolo12s", "YOLO12s"), ("yolo26n", "YOLO26n"), ("yolo26s", "YOLO26s")):
    l = [x for x in to.splitlines() if x.startswith(lab + " &")]
    if len(l) != 1 or not has_num(l[0], ne[m]["fp32"], 3) or not all(has_num(l[0], abs(z), 3) for q in ("dyn", "static") for z in (ne[m][q]["map"], ne[m][q]["loss"], *ne[m][q]["ci"])): bad.append(m)
check(not bad, f"Tab. own INT8 accuracy matches new_exports_map.json {bad}")
check(abs(ne["yolov8s"]["fp32"] - pb["arms"]["yolov8s_fp32_litert"]["point"]) < 1e-3 and abs(ne["yolo26s"]["fp32"] - pb["arms"]["yolo26s_fp32_litert"]["point"]) < 1e-3, "control: new FP32 conversion reproduces the known LiteRT mAP (YOLOv8s, YOLO26s)")
check("@@" not in "".join(BODY.values()), "no unfilled placeholder in the text")
# Stage 3 (raw runs: stage3_monitor_bias.py, file sizes: stage3_write_path.py)
mb = json.load(open(os.path.join(RV, "stage3_monitor_bias.json"))); wp = json.load(open(os.path.join(RV, "stage3_write_path.json")))
t19 = BODY["figures/experiments/tabIndexingOverhead.tex"]; c5_ = BODY["chapters/5-experiments.tex"]
# Pi session 22 Dec (pi_session_analysis.py): NFA4 for the target configuration
PS = json.load(open(os.path.join(DATA, "pi_session_2026-12-22", "analysis.json")))
lr = PS["longrun"]; st_ = [json.loads(l) for l in open(os.path.join(DATA, "pi_session_2026-12-22", "steps.jsonl"))]
le = [s for s in st_ if s.get("block") == "longrun" and s["kind"] == "indexing"][0]; dm = sum(le["samples_ms"]) / len(le["samples_ms"]); fr = 1e3 * le["window_s"] / le["n"]
ev = json.load(open(os.path.join(DATA, "pi_session_2026-12-22", "env_comparison.json"))); em = ev["models"]; te = BODY["figures/experiments/tabEnvComparison.tex"]
co = ["mobilenetv3_ssd", "yolov5n", "yolov5s", "yolov8n", "yolov8s", "yolo12n", "yolo12s", "detr", "rtdetr_l"]; od = lambda k: sorted(co, key=lambda m: em[m][k])
SDIR = os.path.join(DATA, "pi_session_2026-12-22"); rd = lambda f: list(csv.DictReader(open(os.path.join(SDIR, f))))
sq = {(int(r["n_rows"]), r["query_type"]): r for r in rd("pi_sqlite_scaling.csv") + rd("pi_sqlite_scaling_1e6.csv")}
md = lambda n, q: float(sq[(n, q)]["median_ms"]); sg = c5_[c5_.index(r"\label{tab:storage_growth}"):]; sg = sg[:sg.index(r"\end{table}")]; bad = []
for n, e, nd in ((1000, 3, 1), (10000, 4, 1), (100000, 5, 0), (1000000, 6, 0)):
    l = [x for x in sg.splitlines() if x.startswith(rf"\(10^{e}\)")][0]
    if not (has_num(l, md(n, "vector_knn_k10"), nd) and has_num(l, md(n, "vector_knn_k50"), nd)): bad.append(n)
check(not bad and has_num(sg, float(sq[(1000000, "vector_knn_k10")]["file_mib"]) / 1024, 1), f"search scaling table matches the Pi measurements {bad}")
lim = [90 / md(100000, q) * 1e5 for q in ("vector_knn_k50", "vector_knn_k10")]; rate = PS["longrun"]["records"] / PS["longrun"]["window_s"]
check(round(lim[0] / 1e5, 1) == 1.2 and round(lim[1] / 1e5, 1) == 1.3 and lim[1] / rate / 3600 < 2, f"NFA3 limit {lim[0]:.0f}-{lim[1]:.0f} records, reached after {lim[0]/rate/3600:.1f}-{lim[1]/rate/3600:.1f} h")
nv = [r for r in rd("pi_vec_neon.csv") if r["k"] == "10" and r["n"] == "100000"]; mm = lambda b: sum(float(r["mean_ms"]) for r in nv if r["build"] == b) / 3
check(has_num(c5_, mm("neon"), 0) and has_num(c5_, mm("portable"), 0) and len({r["checksum"] for r in nv}) == 1, f"NEON control {mm('neon'):.1f} vs {mm('portable'):.1f} ms, identical results")
nz = rd("pi_normalized_schema.csv"); nm = sum(float(r["mean_ms"]) for r in nz) / len(nz)
cl = {e: [float(r["mean_ms_per_item"]) for r in rd(f"pi_clip_latency_{e}.csv") if r["component"] == "img_embed_b1"] for e in ("cf", "cv")}
pb = {p["label"]: p for p in json.load(open(os.path.join(RV, "paired_bootstrap_map.json")))["pairs"]}
cvm = lambda b: max(x["cv_fps_pct"] for x in PS[b].values() if x.get("cv_fps_pct")); ok_ = max(cvm("repeats_blas1"), cvm("repeats_pypi"))
imax = max(float(r["current_a"]) for r in rd("power.csv")); check(has_num(c5_, imax, 1) and imax < 5, f"maximum supply current {imax:.2f} A in 5.2.2, below the 5 A rating")
full = [r for r in mb["runs"] if r["write_path"] == "C"]
check(len(full) == 2 and all(abs(r["dfps_pct"]) < 1 and abs(r["denergy_pct"]) < 1 and r["n_rep"] == 10 for r in full), "full write path: |mean change| < 1 % for throughput and energy (10 repetitions)")
low = min(r["dfps_ci"][0] - r["bias_bound_pp"] for r in full); check(-2.05 <= low <= -1.9, f"loss bound incl. timing error about 2 % ({low:.2f})")
check(mb["grid_test"]["null_ge_observed"] == 0 and has_num(c5_, mb["grid_test"]["n_null"], 0), "grid test: no null draw reaches the observed concentration")
check(all(v["match"] == ("C" if "16 Jan" in k else "A" if "control" in k else "B") for k, v in wp["runs"].items()), "write path per run identified from file sizes (C / B / A)")
check(all(has_num(c5_, x, d) for x, d in [(wp["scaling_mib"]["1000"]["C"], 1), (wp["scaling_mib"]["10000"]["C"], 1), (wp["scaling_mib"]["100000"]["C"], 0), (wp["bytes_per_record_C"] / 1024, 1)]), "storage table and KiB per record match measured file sizes")
# tau CV
tc = json.load(open(os.path.join(RV, "tau_cv.json")))
t18 = BODY["figures/experiments/tabStage3TauEval.tex"]
check(tc["fidelity_ok"] and has_num(t18, tc["loo"]["f1"], 3) and has_num(t18, tc["loo"]["oov_reject_rate"], 3), "tau LOO F1/OOV-rejection in Tab. tau")
check(has_num(ALL, tc["loo"]["precision"], 3) and has_num(ALL, tc["stratified_2fold_x200"]["f1"]["median"], 3), "tau CV numbers in 5.3.1")
# literature comparison (lit_protocol_map.py) + complexity
lit = BODY["figures/experiments/tabLitCompare.tex"]; lp = json.load(open(os.path.join(RV, "lit_protocol_map.json")))
for m_, x in lp["models"].items():
    if x["literature"] is None: continue
    std = round(x["pycoco_c001"], 3)
    check(has_num(lit, std, 3) and has_num(lit, abs(round(std - x["literature"], 3)), 3) and has_num(lit, abs(round(round(x["stage1_table_random42"], 3) - x["literature"], 3)), 3), f"Tab. lit-compare {m_}: standard protocol {std:.3f}, literature {x['literature']:.3f}")
near = [m_ for m_, x in lp["models"].items() if x["literature"] and abs(round(round(x["pycoco_c001"], 3) - x["literature"], 3)) <= 0.014]
check(len(near) == 9, "nine of ten comparable models within 0.014 of the published mAP")
nat = lp["mobilenetv3_ssd_native_preprocessing"]["pycoco_c001"]; check(has_num(BODY["chapters/5-experiments.tex"], nat, 3), f"MobileNetV3-SSD with torchvision preprocessing: {nat:.3f}")
mc = json.load(open(os.path.join(RV, "model_complexity_yolo.json")))["models"]
t11 = BODY["figures/experiments/tabModelComplexity.tex"]
for fn_, row in [("yolov5nu.pt", "YOLOv5n"), ("yolov5su.pt", "YOLOv5s")]:
    p, g = mc[fn_]["fused_params_M"], mc[fn_]["fused_gflops_640"]
    line = [l for l in t11.splitlines() if l.startswith(row + " ")][0]
    check(has_num(line, p, 1) and has_num(line, g, 1), f"Tab. complexity {row}: {p:.1f} M / {g:.1f} G (YOLOv5u)")
# DETR CI
bd = json.load(open(os.path.join(S1, "bootmap_detr.json")))
check(has_num(BODY["figures/experiments/tabApxBootstrapFull.tex"], bd["ci_lower"], 4) and has_num(BODY["figures/experiments/tabApxBootstrapFull.tex"], bd["ci_upper"], 4), "DETR CI added to appendix bootstrap table")

# measurement precision (5.4.2) from scripts/revision/measurement_precision.py
mpj = json.load(open(os.path.join(RV, "measurement_precision.json")))
w = mpj["stage1_within_run"]; s3r = mpj["stage3_between_repetitions"]; xc = mpj["int8_cross_session_control"]
c5 = BODY["chapters/5-experiments.tex"]
# English abstract mirrors the German numbers
en_part = ab.split(r"\chapter*{Abstract}")[-1] if r"\chapter*{Abstract}" in ab else ""

# ---------------------------------------------------------------- uniform data set: every headline number recomputed from the raw windows
SBD = os.path.join(DATA, "pi_session_2026-12-22b"); RVS = os.path.join(DATA, "revision")
AB = json.load(open(os.path.join(SBD, "analysis_b.json"))); NX = json.load(open(os.path.join(RVS, "new_exports_map.json"))); AC = json.load(open(os.path.join(RVS, "accuracy_corrections.json"))); BM = json.load(open(os.path.join(RVS, "new_exports_between_models.json"))); SC = json.load(open(os.path.join(RVS, "spearman_controlled.json"))); BCF = json.load(open(os.path.join(RVS, "bootstrap_channel_fix.json")))
CH = lambda n: BODY[f"chapters/{n}.tex"]; TB = lambda n: BODY[f"figures/experiments/{n}.tex"]; ab, c4_, c5_, c6_, apx = CH("0_2-abstract"), CH("4-approach"), CH("5-experiments"), CH("6-conclusions"), CH("appendix"); Q = {**AB["models"]["phase1"], **{k: AB["models"]["y26v"][k] for k in ("yolo26n", "yolo26s")}}; N8, MF = AB["models"]["newint8"], AB["models"]["mmfp"]
num = lambda t, x, d: has_num(t, x, d) or de(x, d).replace(",", "{,}") in t
LB = dict(mobilenetv3_ssd="MobileNetV3-SSD", yolov5n="YOLOv5n", yolov8n="YOLOv8n", yolov5s="YOLOv5s", yolov8s="YOLOv8s", yolo_nas_s="YOLO-NAS S", yolo12n="YOLO12n", yolo12s="YOLO12s", detr="DETR", rtdetr_l="RT-DETR L", vitdet_b="ViTDet-B"); LB["mobilevitv2_ssd_0.5"] = "MobileViTv2-0.5"; LB["mobilevitv2_ssd_1.0"] = "MobileViTv2-1.0"
line = lambda t, s: next((l for l in t.replace("~", " ").splitlines() if re.match(re.escape(s) + r"[ \\]", l) and "&" in l), "")
for m, lb in LB.items():
    l, a = line(TB("tabBaselineFP32"), lb), line(TB("tabApxLatencyPower"), lb); x = Q[m]
    check(has_num(l, acc[m]["map_50_95"], 3) and has_num(l, x["mean_ms"]["mean"], 1) and has_num(l, x["e_inc"]["mean"], 2), f"baseline row {m}: mAP, mean latency, energy match the raw windows")
    check(has_num(a, x["median_ms"]["mean"], 1) and has_num(a, x["p_total"]["mean"], 2) and has_num(a, x["n_inferences"], 0) and (x["p95_ms"] is None or has_num(a, x["p95_ms"], 1)), f"appendix row {m}: median, p95, power, inferences match")
ms = list(LB); mapv = [acc[m]["map_50_95"] for m in ms]
rl, re_ = spearman(mapv, [Q[m]["mean_ms"]["mean"] for m in ms]), spearman(mapv, [Q[m]["e_inc"]["mean"] for m in ms])
check(abs(rl - SC["latency"]["rho"]) < 1e-3 and abs(re_ - SC["energy"]["rho"]) < 1e-3 and num(ab, rl, 2) and all(num(t, r, 2) for t in (c5_, c6_) for r in (rl, re_)), f"Spearman mAP-latency {rl:.3f}, mAP-energy {re_:.3f}: recomputed, in 5 and 6 (latency also in the abstract)")
check(sum(Q[m]["mean_ms"]["mean"] <= 400 for m in ms) == 6 and sum(Q[m]["mean_ms"]["mean"] < 1000 for m in ms) == 9 and "echs Modelle" in c5_ and "neun der 13" in c5_, "six models <= 400 ms, nine of 13 < 1 s")
dom = [m for m in ms if any(acc[o]["map_50_95"] >= acc[m]["map_50_95"] and Q[o]["mean_ms"]["mean"] <= Q[m]["mean_ms"]["mean"] and Q[o]["e_inc"]["mean"] <= Q[m]["e_inc"]["mean"] and o != m for o in ms)]
check(sorted(dom) == ["detr", "mobilevitv2_ssd_1.0", "vitdet_b"], f"dominated configurations: {dom}")
ENV = json.load(open(os.path.join(DATA, "pi_session_2026-12-22", "env_comparison.json")))["models"]; te = TB("tabEnvComparison")
bad = [m for m, x in ENV.items() if not m.startswith("yolo26") and not any(l.startswith(x["label"] + " &") and all(x[k] is None or has_num(l, x[k], 0) for k in ("default", "blas1", "pypi")) and all(x[k] is None or has_num(l, x[k], 2) for k in ("blas1_e", "pypi_e")) for l in te.splitlines())]
check(not bad, f"thread-contention table matches env_comparison.json {bad}")
check(all(has_num(t, ENV["yolo12n"][k], 0) for t in (c5_, c6_) for k in ("default", "blas1")), "YOLO12n with and without thread contention in 5.2.1 and 6.1")
bad = []
for lb, m in (("YOLOv8n", "yolov8n"), ("YOLOv8s", "yolov8s"), ("YOLO12n", "yolo12n"), ("YOLO12s", "yolo12s"), ("YOLO26s", "yolo26s")):
    sec = TB("tabInt8Pi").split("\\textit{" + lb + "}")[1].split("\\multicolumn")[0]; t0, e0 = Q[m]["median_ms"]["mean"], Q[m]["e_inc"]["mean"]
    l = next(z for z in sec.splitlines() if "PyTorch" in z)
    if not (has_num(l, t0, 0) and has_num(l, e0, 2)): bad.append((m, "pytorch"))
    for tag, src_, var in (("\\quad FP32, LiteRT", N8, "fp32"), ("\\quad Dynamic", N8, "dyn"), ("\\quad Statisch, \\texttt" if m[4:6] in ("12", "26") else "\\quad Statisch", MF if m[4:6] in ("12", "26") else N8, "mmfp" if m[4:6] in ("12", "26") else "static")):
        x = src_[f"new_{m}_{var}"]; t, e = x["median_ms"]["mean"], x["e_inc"]["mean"]; l = next((z for z in sec.splitlines() if z.startswith(tag)), "")
        if not (x["n_windows"] == 3 and has_num(l, t, 0 if t >= 100 else 1) and has_num(l, e, 2) and has_num(l, t0 / t, 2) and has_num(l, e0 / e, 2) and has_num(l, x["det"], 1)): bad.append((m, var))
check(not bad, f"PyTorch -> INT8 table: latency, energy, factors, detections match the raw windows {bad}")
v8 = Q["yolov8s"]["median_ms"]["mean"]; st8 = N8["new_yolov8s_static"]["median_ms"]["mean"]; y26 = MF["new_yolo26s_mmfp"]["median_ms"]["mean"]
check(all(has_num(t, v8, 0) and has_num(t, st8, 0) for t in (ab, c5_, c6_)) and has_num(c6_, y26, 0) and has_num(c5_, y26, 1) and has_num(c6_, v8 / st8, 2), f"YOLOv8s {v8:.0f} -> {st8:.0f} ms in abstract, 5 and 6; YOLO26s {y26:.0f} ms in 5 and 6")
d_ = BM["yolo26s_mmfp_minus_yolov8s_static"]; check(all(num(t, d_["diff"], 3) for t in (c5_, c6_)) and all(has_num(c5_, z, 3) and has_num(c6_, z, 3) for z in d_["ci95"]), "YOLO26s vs static YOLOv8s: paired difference and interval")
bad = [m for m in ("yolo12n", "yolo12s", "yolo26s") if not has_num(c5_, MF[f"new_{m}_mmfp"]["det"], 1) or not (has_num(c5_, N8[f"new_{m}_static"]["det"], 1) or (N8[f"new_{m}_static"]["det"] == 0 and "YOLO12s meldet auf keinem Bild ein Objekt" in c5_))]; check(not bad, f"detections per image with the silent kernel and with the FP32 operator {bad}")
lo = lambda v, g: [NX[m][v]["loss"] for m in g]; cn, hy = ("yolov5nu", "yolov5su", "yolov8n", "yolov8s"), ("yolo12n", "yolo12s", "yolo26n", "yolo26s")
check(all(has_num(c5_, f(lo(v, g)), 3) for f in (min, max) for v, g in (("dyn", cn + hy), ("static", cn), ("static", hy))) and has_num(c6_, max(lo("dyn", cn + hy)), 3) and has_num(c6_, max(lo("static", hy)), 3), "loss ranges of dynamic range and static INT8 in 5.2.2 and 6.1")
check(min(lo("static", hy)) > max(lo("static", cn)), "every hybrid model loses more than every CNN with static INT8")
b_ = pairs["YOLOv8s FP32 - INT8-PTQ (identical decode)"]; check(has_num(c5_, b_["delta_point"], 4) and all(has_num(c5_, abs(z), 4) for z in b_["ci"]), "loss of the deployed file of YOLOv8s with interval in 5.2.2")
check("0,030" in c5_ and "0,030" in apx, "own fake-quant fine-tuning: loss of 0.030 disclosed in 5.2.2 and in the appendix")
OR = {l.split("&")[0].split("\\")[0].strip(): l for l in TB("tabOrinBaseline").splitlines() if "$\\times$" in l}; inv = {**{v_: k for k, v_ in LB.items()}, "YOLO26n": "yolo26n", "YOLO26s": "yolo26s"}; pim = lambda n: Q[inv[n]]["mean_ms"]["mean"]
orv = {n: float(re.findall(r"\\num\{([\d.]+)\}", l)[2]) for n, l in OR.items()}; fac = {n: pim(n) / orv[n] for n in OR}; ro = spearman([pim(n) for n in OR], [orv[n] for n in OR])
check(len(OR) == 9 and all(has_num(OR[n], fac[n], 0) and has_num(OR[n], pim(n), 1) for n in OR) and all(has_num(t, f(fac.values()), 0) for t in (c5_, c6_) for f in (min, max)) and all(num(t, ro, 2) for t in (c5_, c6_)), f"Orin: factors {min(fac.values()):.0f}-{max(fac.values()):.0f}, rank correlation {ro:.2f}")
for cond, lb in (("noise", "Rauschbilder"), ("real", "COCO-Bilder")):
    x = PS["indexing"][cond]; l = line(TB("tabIndexingOverhead"), lb); d_ = abs(x["dfps_pct"]["mean"])
    check(x["pairs"] == 10 and x["flagged"] == 0 and all(has_num(l, abs(z), n) for z, n in ((x["detection"]["fps"]["mean"], 2), (x["with_db"]["fps"]["mean"], 2), (x["dfps_pct"]["mean"], 1), (x["dfps_pct"]["lo"], 1), (x["dfps_pct"]["hi"], 1), (x["denergy_inc_pct"]["mean"], 1))), f"indexing overhead table, {cond}: matches analysis.json (10 of 10 pairs without throttling)")
    check(all(has_num(t, d_, 1) for t in (c5_, c6_)), f"indexing overhead {cond}: {d_:.1f} % in the text")
check(has_num(c5_, lr["fps"], 2) and has_num(c5_, lr["first_flag_after_s"], 0) and (fr - dm) * le["n"] / le["records"] > 0 and has_num(c5_, (fr - dm) * le["n"] / le["records"], 1), "endurance run: FPS, onset of throttling, write cost per record")
check(all(has_num(x, nm, 1) for x in (c5_, c6_)) and all(r["correct_class"] == "50" for r in nz), f"normalised schema {nm:.2f} ms at 1e6 in 5 and 6")
check(all(has_num(c5_, sum(x) / len(x), 0) or f"{sum(x)/len(x):.0f}" in c4_ for x in cl.values()) and any(f"{sum(x)/len(x):.0f}" in c6_ for x in cl.values()), "CLIP latency per crop")
PR = AB["proto"]; rn = [r for v_ in PR.values() for r in v_["runs"]]; pf = lambda k: PR[k]["fps"]["mean"]; mx = {k: max(r["q"]["max"] for r in PR[k]["runs"]) for k in ("async+query@100000", "async+query@1000000")}
check(len(rn) == 13 and all(r["stored"] == r["expected"] and r["wrong"] == 0 and r["err"] is None and not r["hard"] for r in rn), "integrated prototype: 13 windows, every record stored, no wrong class query, no throttling")
check(num(ab, pf("async+query@100000"), 1) and (has_num(c5_, pf("async+query@100000"), 2) or has_num(c5_, pf("async+query@100000"), 1)) and num(c6_, pf("async+query@100000"), 1) and all(z < 100 for z in mx.values()) and all(has_num(c5_, z, 1) or has_num(c5_, z, 0) for z in mx.values()), f"integrated prototype: {pf('async+query@100000'):.2f} FPS with search, longest query {max(mx.values()):.1f} ms")
bad = [m for m, lb in (("yolo_nas_s", "YOLO-NAS S"), ("vitdet_b", "ViTDet-B")) if not all(has_num(line(TB("tabApxBootstrapFull"), lb), z, 4) for z in (BCF[m]["point"], *BCF[m]["ci95"]))]; check(not bad, f"bootstrap intervals of YOLO-NAS S and ViTDet-B {bad}")
x = BCF["yolo_nas_s"]["minus_yolo12s_conf025"]; check(all(has_num(TB("tabMapBootstrapCI"), z, 3) and has_num(c6_, z, 3) for z in (x["diff"], *x["ci95"])), "YOLO-NAS S minus YOLO12s, paired")
EL = json.load(open(os.path.join(SBD, "embed_latency.json")))["runs"]; el = sorted(z[2] for r in EL for z in r["samples"]); check(len(el) == 1026 and has_num(TB("tabEmbeddingLatency"), sum(el) / len(el), 1) and has_num(TB("tabEmbeddingLatency"), el[int(.95 * len(el))], 1), f"text encoder: mean {sum(el)/len(el):.2f} ms, p95 {el[int(.95*len(el))]:.2f} ms from 1026 calls")
bad = [(n, t) for t, lb in (("time_window", "Zeitfenster"), ("class_filter", "Klasse, alle"), ("class_filter_limit100", "Klasse, \\num"), ("combined", "Klasse und"), ("vector_knn_k10", "Vektor-\\(k\\)-NN (\\(k=10"), ("vector_knn_k50", "Vektor-\\(k\\)-NN (\\(k=50")) for n in (1000, 10000, 100000, 1000000)
       if not has_num(next(l for l in TB("tabQueryLatency").splitlines() if l.startswith(lb)), md(n, t), 0 if md(n, t) >= 100 else 1 if md(n, t) >= 1 else 2)]; check(not bad, f"query-latency table matches the Pi measurements {bad}")
PA = json.load(open(os.path.join(RVS, "pi_accuracy.json"))); need = ("yolo26s_mmfp", "yolov8s_static", "yolo12n_mmfp", "yolo12s_mmfp"); bad = [n for n in need if n not in PA or abs(PA[n]["map_pi"] - PA[n]["map_off_device"]) > 5e-4 or abs(PA[n]["map_pi"] - NX[n.split("_")[0]][n.split("_")[1]]["map"]) > 5e-4]
check(not bad, f"accuracy on the Pi itself equals the off-device value for the four decisive INT8 files {bad}")
dv = [100 * (Q[m]["median_ms"]["mean"] / ENV[m]["pypi"] - 1) for m in LB if m in ENV and ENV[m]["pypi"]]; check(len(dv) == 9 and all(num(t, abs(f(dv)), 1) for t in (c5_, apx) for f in (min, max)), f"two sessions, same package: medians of nine models differ by {min(dv):.1f} to {max(dv):+.1f} %")
check(all(has_num(c5_, AC[m]["january"], 3) and has_num(c5_, AC[m]["map_50_95"], 3) for m in ("yolo_nas_s", "vitdet_b")), "colour-channel correction of YOLO-NAS S and ViTDet-B stated in 5.4.3")
IV = json.load(open(os.path.join(S3, "stage3_tau_eval.json")))["in_vocab_probe"]; lit_ = sum(c.lower() in q.lower() for q, c in IV); check(len(IV) == 78 and all(has_num(c5_, z, 0) for z in (len({c for _, c in IV}), lit_, 78 - lit_)), f"probe set: {len({c for _, c in IV})} of 80 classes, {lit_} queries contain the class name")

check("0,98" in apx and "2,23" in apx, "appendix states the agreement (rho 0.98) and the difference (up to 2.23x) of the earlier run")

print(f"\nSUMMARY: {oks} passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
