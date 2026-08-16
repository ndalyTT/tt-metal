# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Pareto charts for the datatype sweep.

Reads doc/datatype_sweep/sweep_results.json and renders
top1_perf_pareto.png / top5_perf_pareto.png: every evaluated full-model
config as a point (x = accuracy, y = trace-verified teacher-forcing decode
t/s/u), the non-dominated Pareto frontier, the selected config in red, and a
vertical dotted line at the minimum allowed accuracy.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_DIR = Path(__file__).resolve().parents[1]
SWEEP = MODEL_DIR / "doc" / "datatype_sweep"

# dataviz reference palette (light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
BLUE = "#2a78d6"
RED = "#e34948"


def pareto_front(pts):
    """Non-dominated set for maximize(x accuracy, y perf)."""
    front = []
    for p in pts:
        if not any(q["x"] >= p["x"] and q["y"] >= p["y"] and (q["x"] > p["x"] or q["y"] > p["y"]) for q in pts):
            front.append(p)
    return sorted(front, key=lambda p: p["x"])


def render(rows, selected_id, acc_key, bar, out_path, title):
    pts = [
        {"id": r["config_id"], "x": r[acc_key] * 100.0, "y": r["tf_decode_t_s_u"]}
        for r in rows
        if r.get(acc_key) is not None and r.get("tf_decode_t_s_u")
    ]
    front = pareto_front(pts)

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)

    # threshold
    ax.axvline(bar * 100.0, color=INK2, linestyle=(0, (2, 3)), linewidth=1.4, zorder=2)

    # frontier
    if len(front) > 1:
        ax.plot(
            [p["x"] for p in front],
            [p["y"] for p in front],
            color=BLUE,
            linewidth=2,
            alpha=0.55,
            zorder=3,
            solid_capstyle="round",
        )
    # points
    others = [p for p in pts if p["id"] != selected_id]
    ax.scatter(
        [p["x"] for p in others],
        [p["y"] for p in others],
        s=64,
        color=BLUE,
        zorder=4,
        edgecolors=SURFACE,
        linewidths=1.5,
    )
    sel = [p for p in pts if p["id"] == selected_id]
    if sel:
        ax.scatter([sel[0]["x"]], [sel[0]["y"]], s=110, color=RED, zorder=5, edgecolors=SURFACE, linewidths=1.5)

    # direct labels (short ids), alternating offsets to dodge collisions
    seen = {}
    for p in sorted(pts, key=lambda p: (p["x"], p["y"])):
        key = (round(p["x"], 1), round(p["y"], 1))
        n = seen.get(key, 0)
        seen[key] = n + 1
        dy = [10, -14, 22, -26, 34][n % 5]
        ax.annotate(
            p["id"].split("_", 1)[0],
            (p["x"], p["y"]),
            textcoords="offset points",
            xytext=(6, dy),
            fontsize=8,
            color=INK if p["id"] == selected_id else INK2,
            fontweight="bold" if p["id"] == selected_id else "normal",
        )

    xs = [p["x"] for p in pts] + [bar * 100.0]
    ax.set_xlim(min(xs) - 1.5, 100.8)
    ys = [p["y"] for p in pts]
    pad = max((max(ys) - min(ys)) * 0.25, 0.4)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)

    ax.set_xlabel(f"full-model {title} accuracy (%, AIME24 chat 100-token teacher forcing)", color=INK2, fontsize=10)
    ax.set_ylabel("traced teacher-forcing decode (t/s/u)", color=INK2, fontsize=10)
    ax.set_title(
        f"Datatype sweep — {title} vs decode throughput (batch 1, TP=4 Blackhole 1x4)",
        color=INK,
        fontsize=11,
        loc="left",
        pad=12,
    )

    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=8, label="evaluated config"),
        Line2D([], [], color=BLUE, linewidth=2, alpha=0.55, label="Pareto frontier"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=RED,
            markersize=9,
            label=f"selected ({selected_id.split('_', 1)[0]})",
        ),
        Line2D([], [], color=INK2, linestyle=(0, (2, 3)), linewidth=1.4, label=f"min allowed {title} ({bar*100:.0f}%)"),
    ]
    leg = ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8.5)
    for t in leg.get_texts():
        t.set_color(INK2)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    data = json.loads((SWEEP / "sweep_results.json").read_text())
    rows = [r for r in data["results"] if r.get("tf_decode_t_s_u")]
    selected_id = json.loads((SWEEP / "selected_precision_config.json").read_text())["config_id"]
    render(rows, selected_id, "tf_top1", data["acceptance_bar"]["top1"], SWEEP / "top1_perf_pareto.png", "top-1")
    render(rows, selected_id, "tf_top5", data["acceptance_bar"]["top5"], SWEEP / "top5_perf_pareto.png", "top-5")


if __name__ == "__main__":
    main()
