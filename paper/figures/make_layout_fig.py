"""Page and tuple layouts of the float and NTQ HNSW indexes (384 dimensions, m = 32,
single-layer graph), drawn to scale from the on-disk structs:

  PostgreSQL page: PageHeaderData 24 B, ItemIdData 4 B per tuple, HnswPageOpaqueData 8 B
  HnswElementTupleData header: type/level/deleted/version 4 B, heaptids[10] 60 B,
      neighbortid 6 B, unused 2 B  (72 B)
  float value (Vector): vl_len_/dim/unused 8 B + 384 x float4  -> element tuple 1,616 B
  NTQ value (HnswTqElementValue): 24 B header + 192 B of 4-bit codes -> element tuple 288 B
  HnswNeighborTupleData, layer 0, m = 32: 4 B + 64 x 6 B -> 392 B (MAXALIGN)
  HnswRerankTupleData: 8 B + HnswTqExtraBytes(384, 8) = 385 B -> 400 B (MAXALIGN)
  An element and its neighbor tuple share a page (hnswbuild.c); rerank tuples fill
  their own pages (RerankTuplesPerPage, hnswtqam.c).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

BLOCK, HDR, LP, SPECIAL = 8192, 24, 4, 8
FLOAT_ELEM, NTQ_ELEM, NEIGH, RERANK = 1616, 288, 392, 400

COL = {"elem": "#1f77b4", "neigh": "#ff7f0e", "rerank": "#2ca02c", "heap": "#d62728",
       "hdr": "#9aa3b2", "lp": "#d4d8de", "free": "#ffffff", "pad": "#e8e8e8"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})


def page(kind):
    """Segments of one 8 KB page, left to right: header, line pointers, free, tuples, special"""
    if kind == "rerank":
        n = (BLOCK - HDR - SPECIAL) // (RERANK + LP)
        tuples = [("rerank", RERANK)] * n
        nlp = n
    else:
        e = FLOAT_ELEM if kind == "float" else NTQ_ELEM
        n = (BLOCK - HDR - SPECIAL) // (e + NEIGH + 2 * LP)
        tuples = []
        for _ in range(n):          # each element, then its neighbor tuple, stored from the end down
            tuples += [("elem", e), ("neigh", NEIGH)]
        tuples.reverse()
        nlp = 2 * n
    free = BLOCK - HDR - SPECIAL - nlp * LP - sum(s for _, s in tuples)
    segs = [("hdr", HDR), ("lp", nlp * LP), ("free", free)] + tuples + [("hdr", SPECIAL)]
    return segs, n, free


def draw(ax, y, segs, h=0.6, x0=0.0, edge="white"):
    x = x0
    for kind, size in segs:
        ax.add_patch(Rectangle((x, y - h / 2), size, h, facecolor=COL[kind],
                               edgecolor="#9aa3b2" if kind == "free" else edge,
                               linewidth=0.5, linestyle="--" if kind == "free" else "-"))
        x += size
    return x


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 3.05), gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.62})

# (a) pages
rows = [("Float index:\ngraph page", "float"), ("NTQ index:\ngraph page", "ntq"), ("NTQ index:\nrerank page", "rerank")]
for i, (label, kind) in enumerate(rows):
    y = len(rows) - 1 - i
    segs, n, free = page(kind)
    draw(ax1, y, segs)
    ax1.text(-140, y, label, ha="right", va="center")
    what = f"{n} rerank tuples" if kind == "rerank" else f"{n} elements"
    ax1.text(BLOCK + 120, y, f"{what}\n{free} B free", ha="left", va="center")
ax1.set_xlim(0, BLOCK)
ax1.set_ylim(-0.6, len(rows) - 0.4)
ax1.set_yticks([])
ax1.set_xticks([0, 2048, 4096, 6144, 8192], ["0", "2 KB", "4 KB", "6 KB", "8 KB"])
for s in ("left", "right", "top"):
    ax1.spines[s].set_visible(False)
ax1.set_title("(a) One 8 KB index page of each kind, to scale", fontsize=8.5, loc="left", x=-0.155)

# (b) tuples, to scale in bytes, with 64-byte cache-line boundaries
tuples = [
    ("Float element\ntuple: 1,616 B", [("hdr", 4), ("heap", 60), ("hdr", 8), ("hdr", 8), ("elem", 1536)]),
    ("NTQ element\ntuple: 288 B", [("hdr", 4), ("heap", 60), ("hdr", 8), ("hdr", 24), ("elem", 192)]),
    ("NTQ rerank\ntuple: 400 B", [("hdr", 8), ("rerank", 385), ("pad", 7)]),
]
XMAX = 1664
for i, (label, segs) in enumerate(tuples):
    y = len(tuples) - 1 - i
    end = draw(ax2, y, segs, edge="black")
    ax2.text(-40, y, label, ha="right", va="center")
for x in range(0, XMAX + 1, 64):
    ax2.axvline(x, color="#bbbbbb", linewidth=0.35, zorder=0)
ax2.text(1616 + 14, 2, "spans 26–27 cache lines", ha="left", va="center", fontsize=7.5)
ax2.text(288 + 14, 1, "spans 5–6 cache lines", ha="left", va="center", fontsize=7.5)
ax2.text(400 + 14, 0, "spans 7–8 cache lines", ha="left", va="center", fontsize=7.5)
ax2.set_xlim(0, XMAX)
ax2.set_ylim(-0.6, len(tuples) - 0.4)
ax2.set_yticks([])
ax2.set_xticks(range(0, XMAX + 1, 256))
ax2.set_xlabel("Bytes (gridlines every 64 B, one cache line)")
for s in ("left", "right", "top"):
    ax2.spines[s].set_visible(False)
ax2.set_title("(b) The tuples a search reads, to scale", fontsize=8.5, loc="left", x=-0.155)

handles = [Patch(facecolor=COL["elem"], label="Vector or codes"),
           Patch(facecolor=COL["neigh"], label="Neighbor tuple (64 slots)"),
           Patch(facecolor=COL["rerank"], label="8-bit rerank extension"),
           Patch(facecolor=COL["heap"], label="Heap TIDs"),
           Patch(facecolor=COL["hdr"], label="Headers"),
           Patch(facecolor=COL["lp"], label="Line pointers"),
           Patch(facecolor="white", edgecolor="#9aa3b2", linestyle="--", label="Free space")]
fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7.2,
           handlelength=1.2, columnspacing=1.1, bbox_to_anchor=(0.5, -0.035))
fig.subplots_adjust(left=0.13, right=0.865, top=0.93, bottom=0.2)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.02)
