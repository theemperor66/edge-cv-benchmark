#!/usr/bin/env python3
"""Writes figures/experiments/figIndexingBias.tex: (a) paired throughput change per repetition vs. window length with the band of the
timing error (0..0.5 s / window), (b) window lengths modulo 0.5 s (grid test). Data: raw Stage-3 runs + stage3_monitor_bias.json.
Deterministic; horizontal offsets only separate conditions and carry no information."""
import os, json, sys
import numpy as np, pandas as pd
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
S3 = os.path.join(T, "stages_experiments", "stage3_indexing_measurements")
R = lambda f: pd.read_csv(os.path.join(S3, f))
def d(q): return 100 * (q.inference_rate_det_idx / q.inference_rate_det_only - 1)
C = R("raw_runs/indexing_20260116_234633.csv"); B30 = R("raw_runs/indexing_20260117_113543.csv"); B15n = R("raw_runs/indexing_20260117_114954.csv"); B15s = R("raw_runs/indexing_20260117_123542.csv")
A = pd.concat([R(f) for f in ["raw_runs/indexing_20260118_181859.csv", "raw_runs/indexing_20260118_182414.csv", "cpu_governor_test/indexing_20260118_182823.csv", "cpu_governor_test/indexing_20260118_183144.csv"]])
def pts(x, ys): return " ".join(f"({x},{y:.2f})" for y in ys)
full = [(58.2 + 1.6 * i, d(g)) for i, (_, g) in enumerate(C.groupby("resolution", sort=False))]
blob = [(29.2 + 1.6 * i, d(g)) for i, (_, g) in enumerate(B30.groupby("resolution", sort=False))]
x = 11.6
for q in (B15n, B15s):
    for _, g in q.groupby(["variant", "resolution"], sort=False): blob.append((round(x, 1), d(g))); x += 1.35
meta = [(62.4, d(A))]
s = lambda sets: "\n".join(pts(round(a, 2), y) for a, y in sets)
m = lambda sets: " ".join(f"({round(a,2)},{y.mean():.2f})" for a, y in sets if len(y) >= 4)
J = json.load(open(os.path.join(T, "stages_experiments", "revision", "stage3_monitor_bias.json")))["grid_test"]
mod = lambda v, yy: " ".join(f"({x % 0.5:.3f},{yy})" for x in v)
tex = r"""% ERZEUGT durch scripts/revision/fig_stage3_bias.py aus den Rohdaten der Stufe 3 -- nicht von Hand aendern.
\begin{figure}[tb]
\centering
\begin{subfigure}[t]{0.61\linewidth}
\centering
\begin{tikzpicture}
\begin{axis}[thesisplot, width=\linewidth, height=5.9cm, xmin=8, xmax=66, ymin=-4, ymax=12.5,
    xtick={15,30,60}, xlabel={Nominelle Fensterlänge (s)}, ylabel={\(\Delta\)FPS mit Indexierung (\%)},
    legend style={at={(0.99,0.99)},anchor=north east,draw=none,fill=none,font=\scriptsize,legend cell align=left,row sep=-1pt}]
\addplot[draw=none, fill=gray!28, forget plot, domain=8:66, samples=60] {50/x} \closedcycle;
\addplot[gray!75!black, densely dashed, domain=8:66, samples=60] {50/x};
\addlegendentry{maximaler Zeitfehler (\SI{0,5}{\second}/Fenster)}
\addplot[only marks, mark=*, mark size=1.25pt, cnnblue, opacity=.55] coordinates {@CP@};
\addlegendentry{Zeile + BLOB + Vektortabelle}
\addplot[only marks, mark=square*, mark size=1.15pt, hyborange, opacity=.6] coordinates {@BP@};
\addlegendentry{Zeile + BLOB}
\addplot[only marks, mark=triangle*, mark size=1.7pt, black!65] coordinates {@AP@};
\addlegendentry{nur Metadaten}
\addplot[only marks, mark=-, mark size=4pt, very thick, black, forget plot] coordinates {@M@};
\draw[black!60] (axis cs:8,0) -- (axis cs:66,0);
\end{axis}
\end{tikzpicture}
\subcaption{Gepaarte Änderung je Wiederholung; Strich: Mittel}\label{fig:index_bias_window}
\end{subfigure}\hfill
\begin{subfigure}[t]{0.36\linewidth}
\centering
\begin{tikzpicture}
\begin{axis}[thesisplot, width=0.93\linewidth, height=5.9cm, xmin=-0.02, xmax=0.52, ymin=0.4, ymax=2.6,
    xtick={0,0.25,0.5}, xticklabels={0,{0,25},{0,5}}, ytick={1,2}, yticklabels={{mit\\Indexierung},{nur\\Detektion}}, y tick label style={font=\scriptsize,align=right},
    xlabel={Fensterlänge modulo \SI{0,5}{\second}}]
\addplot[only marks, mark=*, mark size=1.6pt, hyborange, opacity=.65] coordinates {@G1@};
\addplot[only marks, mark=*, mark size=1.6pt, cnnblue, opacity=.65] coordinates {@G0@};
\end{axis}
\end{tikzpicture}
\subcaption{Fensterenden (@N@)}\label{fig:index_bias_grid}
\end{subfigure}
\caption[Ursache des scheinbaren Durchsatzgewinns]{\textbf{Ursache des scheinbaren Durchsatzgewinns durch Indexierung.} (a) Der Gewinn schrumpft mit zunehmender Fensterlänge. Sein Mittelwert übersteigt den maximalen Zeitfehler (grau) in keiner Bedingung um mehr als \num{0,1} Prozentpunkte. Der horizontale Versatz trennt nur die Bedingungen. (b) Die Fenster der reinen Detektion enden im \SI{0,5}{\second}-Raster des Überwachungs-Threads, die Fenster mit Indexierung nicht; gezeigt sind alle Fenster, deren Bildzahl aus der protokollierten Rate eindeutig folgt.}
\label{fig:index_bias}
\end{figure}
"""
for k, v in {"@CP@": s(full), "@BP@": s(blob), "@AP@": s(meta), "@M@": m(full + blob + meta), "@G0@": mod(J["windows_det_only_s"], 2), "@G1@": mod(J["windows_with_indexing_s"], 1), "@N@": "je " + str(J["n_windows"])}.items(): tex = tex.replace(k, v)
open(os.path.join(T, "figures", "experiments", "figIndexingBias.tex"), "w", encoding="utf-8").write(tex)
lo = min(y.mean() for _, y in full + blob + meta); hi = max(y.mean() for _, y in full + blob + meta); print("condition means", round(lo, 2), round(hi, 2)); print("range all reps", round(min(y.min() for _, y in full + blob + meta), 2), round(max(y.max() for _, y in full + blob + meta), 2))
