"""Throughput against recall@10 for the eight configurations of the evaluation, with
one client and at full load (c220g5). Each point is one ef_search (beam width for Ginger):
10, 20, 40, 80, 160, 320, 640, 1000; 60 s each over the same 1,000 queries.

  pgvector, HNSW                 g5hp-pgvector-hnsw (earlier pair; full load = 60 clients)
  pgvector, PiPNN                g5b-pgv-pipnn
  pgvectorfast, PiPNN            g5b-pvf-pipnn-nolock
  pgvectorfast, PiPNN, NTQ       g5b-tq4-nolock-rr100
  pgvectorfast, PiPNN, NTQ, lock g5b-tq4-lock-rr100
  ... NTQ, 32 KB pages           g5c-32k-to-nolock-rr100 (third pair, 2026-12-03)
  ... NTQ, 32 KB pages, reordered g5c-32k-ro-nolock-rr100 (third pair, 2026-12-03)
  Ginger                         g5hp-ginger (earlier pair; 1 and 40 threads)
PostgreSQL full load = 90 clients unless noted.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = [  # name, colour, marker, recall, QPS one client, QPS full load
    ("pgvector, HNSW", "#e377c2", "p",
     [0.7494, 0.8437, 0.8987, 0.9343, 0.9624, 0.9806, 0.9877, 0.9902],
     [697, 512, 343, 212, 125, 69, 39, 27], [17150, 12248, 8005, 4842, 2747, 1508, 816, 550]),
    ("pgvector, PiPNN", "#2ca02c", "^",
     [0.7356, 0.8505, 0.9229, 0.9667, 0.9856, 0.995, 0.9979, 0.9991],
     [719, 521, 341, 206, 123, 68, 37, 26], [18358, 12909, 8423, 4970, 2826, 1533, 812, 545]),
    ("pgvectorfast, PiPNN", "#ff7f0e", "s",
     [0.7356, 0.8505, 0.9229, 0.9667, 0.9856, 0.995, 0.9979, 0.9991],
     [2128, 1696, 1245, 820, 508, 296, 166, 114], [28608, 19929, 12270, 7714, 4467, 2457, 1306, 872]),
    ("pgvectorfast, PiPNN, NTQ", "#1f77b4", "o",
     [0.7197, 0.844, 0.919, 0.9635, 0.9849, 0.9941, 0.9973, 0.9983],
     [2809, 2061, 1755, 1215, 810, 509, 303, 209], [69226, 52550, 35932, 22510, 13273, 7698, 4185, 2824]),
    ("pgvectorfast, PiPNN, NTQ, lock", "#9467bd", "v",
     [0.7197, 0.844, 0.919, 0.9635, 0.9849, 0.9941, 0.9973, 0.9983],
     [2720, 2261, 1714, 1207, 795, 506, 303, 206], [50451, 42068, 31684, 20758, 12846, 7447, 4138, 2813]),
    # 32 KB pages, scan lock off; both layouts search one graph (bench/profiles/hn-g5c-32k)
    ("pgvectorfast, PiPNN, NTQ, 32 KB", "#17becf", "X",
     [0.7202, 0.8489, 0.9203, 0.9645, 0.9846, 0.9942, 0.9973, 0.9984],
     [2818, 2311, 1793, 1235, 828, 516, 306, 211], [70044, 53997, 37453, 23938, 14838, 8514, 4630, 3110]),
    ("pgvectorfast, PiPNN, NTQ, 32 KB, reordered", "#8c564b", "P",
     [0.7202, 0.8489, 0.9203, 0.9645, 0.9846, 0.9942, 0.9973, 0.9984],
     [2845, 2410, 1804, 1276, 853, 538, 316, 217], [74835, 58736, 41271, 26444, 16399, 9291, 5053, 3392]),
    ("Ginger", "#d62728", "D",
     [0.7166, 0.849, 0.9232, 0.9636, 0.9856, 0.994, 0.9972, 0.9983],
     [5008, 3440, 2177, 1311, 789, 458, 252, 149], [147169, 99124, 61724, 37021, 21913, 11691, 5894, 4047]),
]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
# y limits chosen so that each panel shows whole decades at its top
for ax, idx, title, ylim in ((axes[0], 4, "(a) One client", (20, 1e4)), (axes[1], 5, "(b) Full load", (300, 1e6))):
    for name, col, mk, rec, *qps in S:
        ax.plot(rec, qps[idx - 4], color=col, marker=mk, markersize=3.2, linewidth=1.0, label=name,
                linestyle="--" if "32 KB" in name else "-")
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_xlim(0.70, 1.0)
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("Queries per second")
    ax.set_title(title, fontsize=8.5)
    ax.grid(True, which="major", color="#dddddd", linewidth=0.5)
    for s in ("right", "top"):
        ax.spines[s].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.2,
           handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=2.0)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.02)
