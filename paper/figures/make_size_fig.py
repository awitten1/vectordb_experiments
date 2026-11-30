"""Index sizes on the Hacker News dataset (27,445,759 rows, 384 dimensions), c220g5.

Measured totals (decimal GB):
  pgvector HNSW, m = 32, ef_construction 64   58.30 GB   index_bytes, label g5hp-pgvector-hnsw
  PiPNN graph, floats                         56.21 GB   6,861,441 pages (server log), index_bytes
  PiPNN graph, NTQ (tq4 + ntq12)              31.68 GB   3,867,358 pages (server log), index_bytes
  Ginger, recommended configuration           18.87 GB   bench/profiles/hn-g5/ginger-build.jsonl
  Table items_hn_pipnn                        44.97 GB   5,489,152 pages (server log)

The breakdown of the two PiPNN indexes follows from the on-disk structs (see
make_layout_fig.py): every row stores 1,536 B of floats, or 192 B of 4-bit codes
plus 385 B of rerank bits; the rest is neighbor lists, heap TIDs, headers, line
pointers and free space. The HNSW index is split only into its floats and the rest;
Ginger is shown as one total.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 27_445_759
GB = 1e9
VEC = N * 1536 / GB            # floats
CODES = N * 192 / GB           # 4-bit codes
RERANK = N * 385 / GB          # 8 extra bits per coordinate (+1 byte)
FLOAT_PIPNN, NTQ_PIPNN, HNSW32, GINGER = 6_861_441 * 8192 / GB, 3_867_358 * 8192 / GB, 58.30, 18.87
TABLE = 5_489_152 * 8192 / GB

C = {"vec": "#1f77b4", "rerank": "#2ca02c", "rest": "#ff7f0e", "ginger": "#9467bd"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})

rows = [  # label, [(value, colour)], total
    ("pgvector HNSW\n(m = 32), floats", [(VEC, C["vec"]), (HNSW32 - VEC, C["rest"])], HNSW32),
    ("PiPNN graph,\nfloats", [(VEC, C["vec"]), (FLOAT_PIPNN - VEC, C["rest"])], FLOAT_PIPNN),
    ("PiPNN graph,\nNTQ", [(CODES, C["vec"]), (RERANK, C["rerank"]), (NTQ_PIPNN - CODES - RERANK, C["rest"])], NTQ_PIPNN),
    ("Ginger", [(GINGER, C["ginger"])], GINGER),
]

fig, ax = plt.subplots(figsize=(3.45, 1.95))
for i, (label, segs, total) in enumerate(rows):
    y = len(rows) - 1 - i
    x = 0.0
    for v, col in segs:
        ax.barh(y, v, left=x, color=col, edgecolor="white", linewidth=0.6, height=0.62)
        x += v
    ax.text(total + 0.8, y, f"{total:.1f} GB", va="center", ha="left")
ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
ax.set_xlim(0, 70)
ax.set_ylim(-0.5, len(rows) - 0.05)
ax.set_xlabel("Index size (GB)")
for s in ("right", "top"):
    ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["vec"], label="Floats or 4-bit codes"),
                   Patch(color=C["rerank"], label="8-bit rerank extensions"),
                   Patch(color=C["rest"], label="Graph, TIDs, headers, free space"),
                   Patch(color=C["ginger"], label="Ginger, all included")],
          loc="upper center", bbox_to_anchor=(0.42, -0.3), ncol=2, frameon=False, fontsize=7,
          handlelength=1.1, columnspacing=0.9)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.02)
print(f"floats {VEC:.2f}  codes {CODES:.2f}  rerank {RERANK:.2f}  float rest {FLOAT_PIPNN - VEC:.2f}  "
      f"ntq rest {NTQ_PIPNN - CODES - RERANK:.2f}  hnsw rest {HNSW32 - VEC:.2f}  table {TABLE:.2f}  "
      f"float {FLOAT_PIPNN:.2f}  ntq {NTQ_PIPNN:.2f}")
