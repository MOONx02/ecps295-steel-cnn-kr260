#!/usr/bin/env python3
"""Regenerate DSE latency-vs-DSP figure with correct opt_v2 callout."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
csv_path = ROOT / "dse" / "dse" / "dse_results.csv"
rows = list(csv.DictReader(csv_path.open()))
rows_sorted = sorted(rows, key=lambda r: float(r["DSP"]))

xs = [float(r["DSP"]) for r in rows_sorted]
ys = [float(r["latency_ms"]) for r in rows_sorted]

fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=160)
ax.plot(xs, ys, color="black", linewidth=1.6, label="Analytical model", zorder=1)
ax.scatter(xs, ys, s=55, color="#1f4e79", zorder=3, label="Measured (C synthesis)")

ann = {
    "small": dict(text="4×8 / 8×8", xytext=(10, 8)),
    "mid_low": dict(text="8×8 / 8×8", xytext=(10, 8)),
    "v2_c3half": dict(text="8×16 / 16×8", xytext=(-95, 12)),
    "c3_narrow": dict(text="8×16 / 8×16", xytext=(10, -16)),
    "c2_narrow": dict(text="4×16 / 16×16", xytext=(8, 10)),
    "v2_c3double": dict(text="8×16 / 16×32", xytext=(-100, 8)),
}

for r in rows:
    name = r["name"]
    x = float(r["DSP"])
    y = float(r["latency_ms"])
    if name == "v2":
        ax.scatter(
            [x],
            [y],
            s=150,
            facecolors="none",
            edgecolors="#e67e22",
            linewidths=2.6,
            zorder=4,
            label="opt_v2 (chosen)",
        )
        ax.annotate(
            "opt_v2 (chosen)\n8×16 / 16×16",
            xy=(x, y),
            xytext=(x - 210, y + 0.085),
            fontsize=9,
            color="#b03a00",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.5),
            bbox=dict(
                boxstyle="round,pad=0.28", fc="#fff7e6", ec="#e67e22", lw=1.1
            ),
        )
    else:
        a = ann[name]
        ax.annotate(
            a["text"],
            xy=(x, y),
            textcoords="offset points",
            xytext=a["xytext"],
            fontsize=8,
            color="#333",
        )

ax.set_xlabel("DSP48 slices used (K26 has 1,248)")
ax.set_ylabel("Latency per image (ms) @ 100 MHz")
ax.set_title("Design space: conv2 TN×TM / conv3 TN×TM")
ax.set_xlim(100, 800)
ax.set_ylim(0.0, 0.8)
ax.grid(True, alpha=0.25)
ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
fig.tight_layout()

outs = [
    ROOT / "report" / "fig_dse.png",
    ROOT / "dse" / "dse" / "dse_latency_vs_dsp.png",
]
for o in outs:
    o.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(o, dpi=160)
    print("wrote", o)
