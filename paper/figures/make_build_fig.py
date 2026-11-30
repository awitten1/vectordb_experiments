"""Index build times on the Hacker News dataset (27,445,759 rows, 384 dimensions), c220g5.

  pgvector HNSW, m = 32, ef_construction 64: CREATE INDEX with 39 parallel workers, 5,914 s
      (bench/profiles/g5-final-backup/server/steps/hng5-r1-build-main.log; earlier pair)
  PiPNN graph (current pair; bench/profiles/hn-g5b-tq4/server-steps/hng5b-tq4-r1-build-tq4-summary.log):
      export: read the rows with COPY, 406 s
      graph: Ginger's builder, 40 threads, 997 s (PiPNN construction 879 s, two TurboQuant
             quantization passes of 55 s and 56 s)
      import as floats: CREATE INDEX from the graph file, serial, 345 s
             (bench/profiles/hn-g5b-float/server-steps/hng5b-float-r1-build-summary.log)
      import as NTQ: the same, encoding each row, 1,386 s
  Ginger, recommended configuration: 1,131 s (bench/profiles/hn-g5/ginger-build.jsonl; earlier pair)
Times exclude loading the table.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MIN = 60.0
HNSW, READ, GRAPH, IMP_F, IMP_Q, GINGER = 5914.2, 406, 997, 345.0, 1386.1, 1131.2

COL = {"hnsw": "#8c564b", "read": "#9aa3b2", "graph": "#ff7f0e", "import": "#1f77b4", "ginger": "#9467bd"}
NAME = {"hnsw": "HNSW build (39 workers)", "read": "Export: read rows",
        "graph": "PiPNN graph build (40 threads)", "import": "Import (1 thread)", "ginger": "Ginger build"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})

rows = [("pgvector HNSW\n(m = 32), floats", [("hnsw", HNSW)]),
        ("PiPNN graph,\nfloats", [("read", READ), ("graph", GRAPH), ("import", IMP_F)]),
        ("PiPNN graph,\nNTQ", [("read", READ), ("graph", GRAPH), ("import", IMP_Q)]),
        ("Ginger", [("ginger", GINGER)])]

fig, ax = plt.subplots(figsize=(3.45, 1.95))
for i, (label, segs) in enumerate(rows):
    y = len(rows) - 1 - i
    x = 0.0
    for k, v in segs:
        ax.barh(y, v / MIN, left=x, color=COL[k], edgecolor="white", linewidth=0.6, height=0.62)
        x += v / MIN
    ax.text(x + 1.2, y, f"{x:.0f} min", va="center", ha="left")
ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
ax.set_xlim(0, 112)
ax.set_ylim(-0.5, len(rows) - 0.5)
ax.set_xlabel("Build time (minutes)")
for s in ("right", "top"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color=COL[k], label=NAME[k]) for k in ("hnsw", "read", "graph", "import", "ginger")],
          loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=2, frameon=False, fontsize=7,
          handlelength=1.1, columnspacing=0.9)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.02)
print("float", (READ + GRAPH + IMP_F) / MIN, "ntq", (READ + GRAPH + IMP_Q) / MIN, "hnsw", HNSW / MIN, "ginger", GINGER / MIN)
