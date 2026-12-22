#!/usr/bin/env python3
"""Writes figures/experiments/figCpuGovernorComparison.tex from the raw logs of the governor control run (18 Jan 2026).
Panel (a): core-mean CPU frequency, 1-s bins; panel (b): temperature, 3-s bins; shaded: measurement phases = first/last
power-log sample per phase. No smoothing beyond the bin mean. Deterministic; no new measurement."""
import os, json
import numpy as np, pandas as pd
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
G = os.path.join(T, "stages_experiments", "stage3_indexing_measurements", "cpu_governor_test")
OUT = os.path.join(T, "figures", "experiments", "figCpuGovernorComparison.tex")
def load(cpu, pw):
    d = pd.DataFrame(json.load(open(os.path.join(G, cpu)))["samples"]); d["ts"] = pd.to_datetime(d.timestamp)
    d["f"] = d.cpu_frequencies_mhz.apply(lambda x: float(np.mean(list(x.values()))))
    p = pd.read_csv(os.path.join(G, pw)); p["t"] = (pd.to_datetime(p.timestamp) - d.ts.iloc[0]).dt.total_seconds()
    d["t"] = (d.ts - d.ts.iloc[0]).dt.total_seconds()
    return d, {k: (g.t.min(), g.t.max()) for k, g in p.groupby("phase")}
O, phO = load("default_governor_cpu_metrics_20260118_182813.json", "power_log_20260118_182823.csv")
P, phP = load("performance_governor_cpu_metrics_20260118_183135.json", "power_log_20260118_183144.csv")
def binned(d, col, w, nd):
    g = d.groupby((d.t // w).astype(int))[col].mean()
    return " ".join(f"({(k + .5) * w:.1f},{v:.{nd}f})" for k, v in g.items())
def shade(lo, hi):
    out = []
    for ph, colr in [("baseline", "black!45"), ("index_det_only", "cnnblue"), ("index_det_idx", "hyborange")]:
        a, b = phO[ph]
        out.append(f"\\fill[{colr}, opacity=0.13] (axis cs:{a:.1f},{lo}) rectangle (axis cs:{b:.1f},{hi});")
    return "\n".join(out)
load_mask = lambda d, ph: ((d.t >= ph["index_det_only"][0]) & (d.t <= ph["index_det_only"][1])) | ((d.t >= ph["index_det_idx"][0]) & (d.t <= ph["index_det_idx"][1]))
for nm, d, ph in [("ondemand", O, phO), ("performance", P, phP)]:
    m = load_mask(d, ph); print(nm, "load phases: n=%d f=%.0f sd=%.1f T=%.1f max=%.2f" % (m.sum(), d.f[m].mean(), d.f[m].std(), d.temperature_c[m].mean(), d.temperature_c.max()))
tex = r"""% ERZEUGT durch scripts/revision/fig_governor_timeseries.py aus den Rohprotokollen in
% stages_experiments/stage3_indexing_measurements/cpu_governor_test/ -- nicht von Hand aendern.
\begin{figure}[tb]
\centering
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=1 by 2, vertical sep=0.55cm, x descriptions at=edge bottom},
    width=0.92\linewidth, xmin=0, xmax=200,
    tick align=outside, tick pos=left, grid=major, grid style={gray!18},
    label style={font=\footnotesize}, tick label style={font=\scriptsize},
    xlabel={Zeit seit Protokollstart (s)},
]
\nextgroupplot[height=4.3cm, ylabel={Frequenz (MHz)}, ymin=1300, ymax=2900, ytick={1500,2000,2400}, scaled y ticks=false,
    y tick label style={/pgf/number format/.cd,fixed,1000 sep={\,}}]
@SHF@
\node[font=\scriptsize, anchor=north] at (axis cs:24,2880) {Idle-Baseline};
\node[font=\scriptsize, anchor=north] at (axis cs:86.1,2880) {nur Detektion};
\node[font=\scriptsize, anchor=north] at (axis cs:163.7,2880) {Detektion + Indexierung};
\addplot[transverm, thick, dashed, no marks] coordinates {@FP@};
\addplot[black!80, thick, no marks] coordinates {@FO@};
\nextgroupplot[height=4.3cm, ylabel={Temperatur (\si{\celsius})}, ymin=40, ymax=90,
    legend style={at={(0.985,0.05)},anchor=south east,draw=gray!40,font=\scriptsize,legend columns=2,/tikz/every even column/.append style={column sep=3mm}}]
@SHT@
\addplot[black!80, thick, no marks] coordinates {@TO@};
\addlegendentry{\texttt{ondemand}}
\addplot[transverm, thick, dashed, no marks] coordinates {@TP@};
\addlegendentry{\texttt{performance}}
\end{groupplot}
\end{tikzpicture}
\caption[Governor-Kontrolllauf: Frequenz und Temperatur]{\textbf{Governor-Kontrolllauf: CPU-Frequenz und Temperatur im Zeitverlauf} (YOLOv8s INT8, 640$\times$480; Mittel der vier Kerne). \texttt{ondemand} senkt die Frequenz nur im Leerlauf; in beiden Lastphasen (farbig hinterlegt) laufen alle Kerne unter beiden Governors konstant mit \SI{2400}{\mega\hertz}. Der \texttt{performance}-Lauf folgte unmittelbar auf den \texttt{ondemand}-Lauf und startete daher wärmer (\num{66,7} statt \SI{49,6}{\celsius}); die Phasengrenzen beider Läufe stimmen auf rund eine Sekunde überein.}
\label{fig:cpu_governor_comparison}
\end{figure}
"""
tex = (tex.replace("@SHF@", shade(1300, 2900)).replace("@SHT@", shade(40, 90))
          .replace("@FP@", binned(P, "f", 1, 0)).replace("@FO@", binned(O, "f", 1, 0))
          .replace("@TO@", binned(O, "temperature_c", 3, 1)).replace("@TP@", binned(P, "temperature_c", 3, 1)))
open(OUT, "w", encoding="utf-8").write(tex)
print({k: tuple(round(x, 1) for x in v) for k, v in phO.items()}, {k: tuple(round(x, 1) for x in v) for k, v in phP.items()})
