"""Throughput against the fraction of index + table held in shared_buffers, for the
two 32 KB NTQ configurations (c220g5, third pair, 2026-12-04; bench/cloudlab/hn_g5c_ooc.sh,
bench/profiles/hn-g5c-ooc, labels g5c-oocp-{to,ro}-{all,x99,x95,x90,x75,x50}).

ef_search 80 (recall@10 0.9645 at every point), rerank limit 100, scan lock off.
shared_buffers = fraction x (index 30.24 GB + table 44.97 GB); 100% is the usual
112 GB pool with everything prewarmed. Direct I/O (debug_io_direct=data,
io_method=sync), so a miss is a read from the SSD. Load from a pool of 1,000,000
synthetic queries; recall from the 1,000 test queries. Each point is the best
QPS over 1, 16, 64, 128 and 256 clients (60 s timed after 30 s untimed).

Linear y axis; 100% on the left, fractions evenly spaced.

  python3 figures/make_ooc_fig.py figures/fig9.pdf
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

FRAC = [50, 75, 90, 95, 99, 100]
S = [  # name, colour (as in fig8), marker, peak QPS per fraction (clients at the peak)
    ("NTQ, 32 KB, table order", "#17becf", "X",
     [324, 1211, 2931, 4340, 7870, 23669]),    # 64, 64, 64, 128, 128, 64
    ("NTQ, 32 KB, reordered", "#8c564b", "P",
     [439, 1569, 3775, 5775, 12423, 25084]),   # 64, 128, 256, 64, 256, 64
]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.45, 2.3))
order = list(range(len(FRAC)))[::-1]  # 100% on the left
x = range(len(FRAC))  # evenly spaced: 99% and 100% would overlap on a linear axis
for name, col, mk, qps in S:
    ax.plot(x, [qps[i] for i in order], color=col, marker=mk, markersize=4, linewidth=1.0, label=name)
# Label placement, clear of both lines: above-right / below-left where the lines
# fall steeply, stacked above both points where they are close and nearly flat.
PLACE = {100: ((0, 5, "center"), (-6, -4, "right")),
         99: ((4, 3, "left"), (-4, -9, "right")), 95: ((4, 3, "left"), (-4, -9, "right")),
         90: ((4, 3, "left"), (-4, -9, "right")),
         75: ((0, 15, "center"), (0, 6, "center")), 50: ((0, 15, "center"), (0, 6, "center"))}
for xi, i in enumerate(order):
    (rx, ry, rha), (tx, ty, tha) = PLACE[FRAC[i]]
    ax.annotate(f"{S[1][3][i]:,}", (xi, S[1][3][i]), textcoords="offset points", xytext=(rx, ry), ha=rha,
                fontsize=6.5, color=S[1][1])
    ax.annotate(f"{S[0][3][i]:,}", (xi, S[0][3][i]), textcoords="offset points", xytext=(tx, ty), ha=tha,
                fontsize=6.5, color=S[0][1])
ax.set_ylim(0, 28500)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xticks(list(x), [f"{FRAC[i]}%" for i in order])
ax.set_xlim(-0.55, len(FRAC) - 0.6)
ax.set_xlabel("Index and table in the buffer pool")
ax.set_ylabel("Queries per second")
ax.grid(True, which="major", color="#dddddd", linewidth=0.5)
for s in ("right", "top"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, fontsize=7, handlelength=1.6)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.02)
