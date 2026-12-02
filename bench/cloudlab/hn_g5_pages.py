"""The "Page layouts" tab of the HN c220g5 page: how pgvector's HNSW index pages
are laid out, and what the 4-bit TurboQuant versions change.

Everything is computed from the on-disk structs (sizes below, with where they
are defined), for the study's settings: 384 dimensions, m = 32, a graph
imported from PiPNN (one layer, so every neighbour tuple has 2m slots). The
counts reproduce the measured index sizes (see table at the end).

  html()  -> the tab's HTML (inline SVG figures and prose)
"""
import math

DIM = 384
M = 32
ROWS = 27_445_759
MEAN_DEGREE = 39.4          # PiPNN graph, measured
CACHE_LINE = 64

# PostgreSQL page anatomy (bufpage.h)
PAGE_HEADER = 24            # SizeOfPageHeaderData
LINE_POINTER = 4            # sizeof(ItemIdData)
SPECIAL = 8                 # MAXALIGN(sizeof(HnswPageOpaqueData)): nextblkno, unused, page_id


def maxalign(n):
    return (n + 7) // 8 * 8


# HnswElementTupleData (src/hnsw.h): type, level, deleted, version (4 B),
# heaptids[HNSW_HEAPTIDS = 10] (6 B each), neighbortid (6 B), unused (2 B)
ELEM_FIELDS = [("type, level, deleted, version (uint8 each)", 4, "hdr"),
               ("heaptids[10]: heap row addresses (ItemPointerData)", 60, "heap"),
               ("neighbortid: address of the neighbour tuple (ItemPointerData)", 6, "hdr"), ("unused (uint16)", 2, "hdr")]
ELEM_HEADER = sum(f[1] for f in ELEM_FIELDS)                        # 72
# Float value: Vector (vector.h): varlena length, dim, unused, then dim float4
FLOAT_VALUE = [("Vector: vl_len_, dim, unused", 8, "vhdr"), (f"Vector.x[{DIM}]: float values", 4 * DIM, "vec")]
# tq4 value: HnswTqElementValue (pgvectorfast_ntq src/hnsw.h; HnswTqCode in pgvector_ntq is the
# same size): varlena length, marker, dim, ||x||², 4-bit scale, re-rank tuple address, unused, codes
TQ_VALUE = [("HnswTqElementValue: vl_len_, marker, dim, sqNorm, scale4, reranktid, unused", 24, "vhdr"),
            (f"HnswTqElementValue.codes[{DIM // 2}]: two 4-bit codes per byte", DIM // 2, "code")]
FLOAT_ELEM = maxalign(ELEM_HEADER + sum(f[1] for f in FLOAT_VALUE))  # 1,616
TQ_ELEM = maxalign(ELEM_HEADER + sum(f[1] for f in TQ_VALUE))        # 288
# HnswNeighborTupleData: type, version, count (4 B), then (level + 2) * m TIDs; level 0 here
NEIGH_SLOTS = 2 * M
NEIGH = maxalign(4 + 6 * NEIGH_SLOTS)                                # 392
# HnswRerankTupleData: type, deleted, unused, scale4k (8 B), then dim * 8 bits + 1 byte
EXTRA_BYTES = (DIM * 8 + 7) // 8 + 1                                 # 385
RERANK = maxalign(8 + EXTRA_BYTES)                                   # 400


def pairs_per_page(block, etup):
    """Element + its neighbour tuple must share a page (hnswbuild.c: combinedSize)"""
    return (block - PAGE_HEADER - SPECIAL) // (etup + NEIGH + 2 * LINE_POINTER)


def rerank_per_page(block):
    """RerankTuplesPerPage (hnswtqam.c)"""
    return (block - PAGE_HEADER - SPECIAL) // (RERANK + LINE_POINTER)


def index_blocks(block, quantized):
    graph = math.ceil(ROWS / pairs_per_page(block, TQ_ELEM if quantized else FLOAT_ELEM))
    rerank = math.ceil(ROWS / rerank_per_page(block)) if quantized else 0
    return 1, rerank, graph


def gib(blocks, block):
    return blocks * block / 2**30


# Colours (matplotlib tab10, as the charts): what kind of bytes each segment is
COL = {"elem": "#1f77b4", "neigh": "#ff7f0e", "rerank": "#2ca02c", "heap": "#d62728",
       "meta": "#7f7f7f", "hdr": "#9aa3b2", "lp": "#c5cad3", "free": "#ffffff"}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rect(x, y, w, h, fill, title, stroke="none", extra=""):
    return (f'<rect x="{x:.2f}" y="{y}" width="{max(w, 0.6):.2f}" height="{h}" fill="{fill}" stroke="{stroke}" '
            f'{extra}><title>{esc(title)}</title></rect>')


def text(x, y, s, anchor="start", size=12, weight=400, fill="currentColor"):
    return (f'<text x="{x:.1f}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}">{esc(s)}</text>')


# ---------------------------------------------------------------- figure 1
def page_bar(x0, y, width, block, kind):
    """One page drawn to scale: header, line pointers, free space, tuples from the end, special"""
    s = width / block
    out = []
    if kind == "rerank":
        n = rerank_per_page(block)
        tuples = [("rerank", RERANK, f"re-rank tuple {i + 1} (HnswRerankTupleData): {RERANK} B, 8 extra bits per dimension")
                  for i in range(n)]
        nlp = n
    else:
        etup = FLOAT_ELEM if kind == "float" else TQ_ELEM
        n = pairs_per_page(block, etup)
        tuples = []
        for i in range(n):   # inserted element, then neighbours; stored from the end of the page down
            tuples.append(("elem", etup, f"element {i + 1} (HnswElementTupleData): {etup:,} B"))
            tuples.append(("neigh", NEIGH, f"neighbour tuple {i + 1} (HnswNeighborTupleData): {NEIGH} B, "
                                           f"{NEIGH_SLOTS} slots"))
        nlp = 2 * n
    used = sum(t[1] for t in tuples)
    free = block - PAGE_HEADER - SPECIAL - nlp * LINE_POINTER - used
    h = 30
    out.append(rect(x0, y, PAGE_HEADER * s, h, COL["hdr"], f"page header (PageHeaderData): {PAGE_HEADER} B"))
    x = x0 + PAGE_HEADER * s
    out.append(rect(x, y, nlp * LINE_POINTER * s, h, COL["lp"], f"line pointers (ItemIdData): {nlp} × 4 B = {nlp * 4} B"))
    x += nlp * LINE_POINTER * s
    out.append(rect(x, y, free * s, h, COL["free"], f"free space: {free} B", stroke="#9aa3b2",
                    extra='stroke-dasharray="3,2" stroke-width="0.8"'))
    x += free * s
    # Tuples grow down from the special space: the first inserted sits last in the page
    for kind_, size, title in reversed(tuples):
        out.append(rect(x, y, size * s, h, COL[kind_], title, stroke="#ffffff", extra='stroke-width="0.8"'))
        x += size * s
    out.append(rect(x, y, SPECIAL * s, h, COL["hdr"], f"special space (HnswPageOpaqueData): {SPECIAL} B: nextblkno, unused, page_id"))
    return "".join(out), n, free


def fig_pages():
    W, x0, bw = 960, 150, 780
    rows = [
        ("8 KB, float", 8192, "float", "pgvector and pgvectorfast"),
        ("8 KB, tq4", 8192, "tq4", "graph page: pgvector_ntq and pgvectorfast_ntq"),
        ("8 KB, tq4", 8192, "rerank", "re-rank page (ntq12)"),
        ("32 KB, tq4", 32768, "tq4", "graph page, drawn at ¼ the scale"),
        ("32 KB, tq4", 32768, "rerank", "re-rank page, drawn at ¼ the scale"),
    ]
    body, y = [], 40
    for label, block, kind, note in rows:
        bar, n, free = page_bar(x0, y, bw, block, kind)
        what = (f"{n} re-rank tuples" if kind == "rerank" else
                f"{n} elements + their neighbour tuples")
        body.append(text(x0 - 12, y + 13, label, "end", 12, 600))
        body.append(text(x0 - 12, y + 27, kind if kind != "rerank" else "re-rank", "end", 11,
                         fill="#5b5f66"))
        body.append(bar)
        body.append(text(x0, y + 46, f"{what} · {free:,} B free · {note}", "start", 11.5, fill="#5b5f66"))
        y += 74
    # legend
    lx, ly = x0, 18
    for kind, name in (("hdr", "page header / special"), ("lp", "line pointers"), ("free", "free space"),
                       ("elem", "element tuple"), ("neigh", "neighbour tuple"), ("rerank", "re-rank tuple")):
        stroke = ' stroke="#9aa3b2" stroke-dasharray="3,2"' if kind == "free" else ""
        body.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="10" fill="{COL[kind]}"{stroke}/>')
        body.append(text(lx + 17, ly, name, "start", 11.5))
        lx += 17 + 7.2 * len(name) + 18
    H = y + 4
    claim = (f"To scale: an 8 KB page holds {pairs_per_page(8192, FLOAT_ELEM)} float elements but "
             f"{pairs_per_page(8192, TQ_ELEM)} tq4 elements, whose re-rank bits sit on separate pages of "
             f"{rerank_per_page(8192)}; a 32 KB page holds {pairs_per_page(32768, TQ_ELEM)} tq4 elements or "
             f"{rerank_per_page(32768)} re-rank tuples.")
    svg = (f'<svg class="dia" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(claim)}">'
           + "".join(body) + "</svg>")
    return svg, claim


# ---------------------------------------------------------------- figure 2
def tuple_bar(x0, y, s, fields, total, label, sub, ctype):
    out = [text(x0 - 12, y + 11, label, "end", 12, 600),
           f'<text x="{x0 - 12}" y="{y + 25}" text-anchor="end" font-size="10.5" style="font-family: var(--mono)" '
           f'fill="currentColor">{esc(ctype)}</text>',
           text(x0 - 12, y + 38, sub, "end", 10.5, fill="#5b5f66")]
    x, h = x0, 30
    colours = {"hdr": COL["hdr"], "heap": COL["heap"], "vhdr": "#aec7e8", "vec": COL["elem"],
               "code": COL["elem"], "nhdr": COL["hdr"], "slot": COL["neigh"], "empty": "#ffe0c2",
               "rhdr": COL["hdr"], "extra": COL["rerank"], "pad": "#eef0f3"}
    for name, size, kind in fields:
        out.append(rect(x, y, size * s, h, colours[kind], f"{name}: {size} B", stroke="#ffffff",
                        extra='stroke-width="0.6"'))
        x += size * s
    pad = total - sum(f[1] for f in fields)
    if pad:
        out.append(rect(x, y, pad * s, h, colours["pad"], f"alignment padding: {pad} B"))
    # cache-line ruler: a tick every 64 bytes along the tuple
    for b in range(0, total + 1, CACHE_LINE):
        out.append(f'<line x1="{x0 + b * s:.1f}" y1="{y + h + 2}" x2="{x0 + b * s:.1f}" y2="{y + h + 7}" '
                   f'stroke="currentColor" stroke-width="0.8"/>')
    out.append(text(x0 + total * s + 8, y + 19, f"{total:,} B · {total / CACHE_LINE:.1f} cache lines", "start", 11.5))
    return "".join(out)


def fig_tuples():
    W, x0 = 960, 290
    s = 0.31   # px per byte, the same for every tuple
    filled = round(MEAN_DEGREE)
    rows = [
        ("float element", "pgvector, pgvectorfast", ELEM_FIELDS + FLOAT_VALUE, FLOAT_ELEM,
         "HnswElementTupleData + Vector"),
        ("tq4 element", "both ntq versions", ELEM_FIELDS + TQ_VALUE, TQ_ELEM,
         "HnswElementTupleData + HnswTqElementValue"),
        ("neighbour tuple", "every version", [("type, version (uint8), count (uint16)", 4, "nhdr"),
                                              (f"indextids: {filled} neighbour addresses (mean; ItemPointerData)",
                                               6 * filled, "slot"),
                                              (f"indextids: {NEIGH_SLOTS - filled} empty slots",
                                               6 * (NEIGH_SLOTS - filled), "empty")],
         NEIGH, "HnswNeighborTupleData"),
        ("re-rank tuple", "both ntq versions (ntq12)", [("type, deleted, unused, scale4k", 8, "rhdr"),
                                                        (f"extra[{EXTRA_BYTES}]: 8 bits per dimension + 1 B",
                                                         EXTRA_BYTES, "extra")], RERANK, "HnswRerankTupleData"),
    ]
    body, y = [], 22
    for label, sub, fields, total, ctype in rows:
        body.append(tuple_bar(x0, y, s, fields, total, label, sub, ctype))
        y += 64
    # callouts on the float element: the header, and inside it the heap addresses
    body.append(text(x0, y + 4, "Ticks mark 64-byte cache lines. Red: the ten heap row addresses each element carries, "
                     "used only to return the final rows.", "start", 11.5, fill="#5b5f66"))
    H = y + 14
    claim = (f"Every element starts with a {ELEM_HEADER}-byte header, 60 bytes of it heap row addresses. "
             f"The value after it is {sum(f[1] for f in FLOAT_VALUE):,} bytes of floats in pgvector and "
             f"{sum(f[1] for f in TQ_VALUE)} bytes of 4-bit codes in the TurboQuant versions, so a neighbour "
             f"visit reads {FLOAT_ELEM / CACHE_LINE:.0f} cache lines or {TQ_ELEM / CACHE_LINE:.1f}.")
    svg = (f'<svg class="dia" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(claim)}">'
           + "".join(body) + "</svg>")
    return svg, claim


# ---------------------------------------------------------------- figure 3
def interleaved_blocks(n_blocks):
    """The first blocks of a pgvector_ntq build: for each element, its re-rank tuple goes on the current
    re-rank page and its pair on the current graph page, each appending a new block when full"""
    seq, g_fill, r_fill = ["M", "G"], 0, None     # metapage, then the first graph page
    per_g, per_r = pairs_per_page(8192, TQ_ELEM), rerank_per_page(8192)
    while len(seq) < n_blocks:
        if r_fill is None or r_fill == per_r:
            seq.append("R")
            r_fill = 0
        r_fill += 1
        if g_fill == per_g:
            seq.append("G")
            g_fill = 0
        g_fill += 1
    return seq[:n_blocks]


def fig_file():
    W, x0, full = 960, 230, 520
    variants = [
        ("pgvector, pgvectorfast", "float, 8 KB pages", 8192, False, "contiguous"),
        ("pgvector_ntq (prototype)", "tq4 + ntq12, 8 KB pages", 8192, True, "interleaved"),
        ("pgvectorfast_ntq", "tq4 + ntq12, 8 KB pages", 8192, True, "reserved"),
        ("pgvectorfast_ntq", "tq4 + ntq12, 32 KB pages", 32768, True, "reserved"),
    ]
    maxgib = gib(sum(index_blocks(8192, False)), 8192)
    s = full / maxgib
    body = ['<defs><pattern id="ilv" width="14" height="30" patternUnits="userSpaceOnUse">'
            f'<rect width="9" height="30" fill="{COL["elem"]}"/><rect x="9" width="5" height="30" '
            f'fill="{COL["rerank"]}"/></pattern></defs>']
    y = 26
    for name, sub, block, q, placement in variants:
        meta, rer, graph = index_blocks(block, q)
        body.append(text(x0 - 12, y + 13, name, "end", 12, 600))
        body.append(text(x0 - 12, y + 27, sub, "end", 11, fill="#5b5f66"))
        x = x0
        body.append(rect(x, y, 3, 30, COL["meta"], "metapage (block 0)"))
        x += 3
        if placement == "interleaved":
            w = gib(rer + graph, block) * s
            body.append(rect(x, y, w, 30, "url(#ilv)",
                             f"{graph:,} graph pages and {rer:,} re-rank pages, interleaved in build order"))
            x += w
        else:
            if rer:
                w = gib(rer, block) * s
                body.append(rect(x, y, w, 30, COL["rerank"], f"{rer:,} re-rank pages, {gib(rer, block):.1f} GiB"))
                body.append(text(x + w / 2, y + 19, f"re-rank {gib(rer, block):.1f}", "middle", 11, 600, "#ffffff"))
                x += w
            w = gib(graph, block) * s
            body.append(rect(x, y, w, 30, COL["elem"], f"{graph:,} graph pages, {gib(graph, block):.1f} GiB"))
            body.append(text(x + w / 2, y + 19, f"graph {gib(graph, block):.1f}", "middle", 11, 600, "#ffffff"))
            x += w
        total = gib(meta + rer + graph, block)
        body.append(text(x + 8, y + 19, f"{total:.1f} GiB · {meta + rer + graph:,} blocks", "start", 11.5))
        y += 52
    # zoom on the interleaving
    seq = interleaved_blocks(30)
    body.append(text(x0 - 12, y + 16, "pgvector_ntq, first 30 blocks", "end", 11.5, 600))
    bx, bw = x0, 19
    for i, b in enumerate(seq):
        fill = {"M": COL["meta"], "G": COL["elem"], "R": COL["rerank"]}[b]
        name = {"M": "metapage", "G": "graph page", "R": "re-rank page"}[b]
        body.append(rect(bx + i * (bw + 2), y + 4, bw, 22, fill, f"block {i}: {name}"))
        body.append(text(bx + i * (bw + 2) + bw / 2, y + 19, b, "middle", 10.5, 600, "#ffffff"))
    y += 34
    H = y + 6
    claim = ("The four versions differ in how big the index is and where its re-rank pages sit: interleaved "
             "with the graph pages in the prototype, reserved ahead of them in pgvectorfast_ntq, which keeps "
             "the graph pages consecutive.")
    svg = (f'<svg class="dia" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(claim)}">'
           + "".join(body) + "</svg>")
    return svg, claim


# ---------------------------------------------------------------- the struct table
STRUCTS = [
    ("page header", "PageHeaderData", "PostgreSQL storage/bufpage.h", f"{PAGE_HEADER} B",
     "pd_lsn (8), pd_checksum (2), pd_flags (2), pd_lower (2), pd_upper (2), pd_special (2), "
     "pd_pagesize_version (2), pd_prune_xid (4); then the line pointers"),
    ("line pointer", "ItemIdData", "PostgreSQL storage/itemid.h", f"{LINE_POINTER} B",
     "lp_off (15 bits), lp_flags (2 bits), lp_len (15 bits): where on the page a tuple starts, and its length"),
    ("tuple address", "ItemPointerData", "PostgreSQL storage/itemptr.h", "6 B",
     "ip_blkid (block, 4), ip_posid (line pointer number, 2)"),
    ("special space", "HnswPageOpaqueData", "src/hnsw.h", f"{SPECIAL} B",
     "nextblkno (4), unused (2; HNSW_PAGE_RERANK marks re-rank pages in the ntq versions), page_id (2)"),
    ("metapage (block 0)", "HnswMetaPageData", "src/hnsw.h", "under 1 page",
     "magicNumber, version, dimensions, m, efConstruction, entryBlkno, entryOffno, entryLevel, insertPage. "
     "pgvectorfast_ntq's version 2 adds quantizer, rerank, tqExtraBits, tqMetric, tqSeed, tqSubspaces, "
     "rerankHead, rerankInsertPage, graphHead and tqRotation[r × r]"),
    ("element tuple", "HnswElementTupleData", "src/hnsw.h", f"{ELEM_HEADER} B + value",
     "type, level, deleted, version (1 each), heaptids[10] (ItemPointerData, 60), neighbortid (ItemPointerData, 6), "
     "unused (2), data (the value)"),
    ("float value", "Vector", "src/vector.h", f"{sum(f[1] for f in FLOAT_VALUE):,} B",
     f"vl_len_ (4), dim (2), unused (2), x[{DIM}] (float, {4 * DIM:,})"),
    ("tq4 value", "HnswTqElementValue", "src/hnsw.h (pgvectorfast_ntq)", f"{sum(f[1] for f in TQ_VALUE)} B",
     f"vl_len_ (4), marker (2), dim (2), sqNorm (4), scale4 (4), reranktid (ItemPointerData, 6), unused (2), "
     f"codes[{DIM // 2}]"),
    ("neighbour tuple", "HnswNeighborTupleData", "src/hnsw.h", f"{NEIGH} B",
     f"type, version (1 each), count (2), indextids[(level + 2) × m] (ItemPointerData, 6 each: {NEIGH_SLOTS} "
     f"on layer 0)"),
    ("re-rank tuple", "HnswRerankTupleData", "src/hnsw.h (ntq versions)", f"{RERANK} B",
     f"type, deleted (1 each), unused (2), scale4k (4), extra[{EXTRA_BYTES}] (8 bits × {DIM} + 1)"),
]
STRUCT_ROWS = "".join(
    f'<tr><th scope="row">{a}</th><td><code>{b}</code></td><td>{c}</td><td>{d}</td><td class="f">{esc(e)}</td></tr>'
    for a, b, c, d, e in STRUCTS)


# ---------------------------------------------------------------- the tab
def html():
    f1, c1 = fig_pages()
    f2, c2 = fig_tuples()
    f3, c3 = fig_file()
    p8f, p8q, p32q = pairs_per_page(8192, FLOAT_ELEM), pairs_per_page(8192, TQ_ELEM), pairs_per_page(32768, TQ_ELEM)
    r8, r32 = rerank_per_page(8192), rerank_per_page(32768)
    b8f, b8q, b32q = (sum(index_blocks(8192, False)), sum(index_blocks(8192, True)),
                      sum(index_blocks(32768, True)))
    check = [
        ("float, 8 KB (PiPNN import)", f"{b8f:,} blocks = {gib(b8f, 8192):.1f} GiB", "52 GB"),
        ("tq4 + ntq12, 8 KB", f"{b8q:,} blocks = {gib(b8q, 8192):.2f} GiB", "29.5 GiB"),
        ("tq4 + ntq12, 32 KB, reordered", f"{b32q:,} blocks = {gib(b32q, 32768):.2f} GiB",
         "922,791 blocks (28.2 GiB)"),
    ]
    rows = "".join(f'<tr><th scope="row">{a}</th><td>{b}</td><td>{c}</td></tr>' for a, b, c in check)
    return f"""
<article class="paper pages">
<header class="paper-head">
  <h2 class="paper-title">What the index pages hold</h2>
  <p class="paper-meta">pgvector's HNSW format and the 4-bit TurboQuant versions, at 384 dimensions, m = 32,
  for the {ROWS:,}-row Hacker News index. Sizes are computed from the on-disk structs; hover a segment for its
  bytes.</p>
</header>

<section>
  <p>An HNSW index is a PostgreSQL relation of fixed-size pages. Block 0 is a metapage: the dimensions, m, and
  the entry point, plus, in the TurboQuant versions, the rotation matrix. Every other page holds
  <em>element tuples</em>, one per row, each followed on the same page by its <em>neighbour tuple</em>, the
  addresses of its graph neighbours. The build appends pages in order, so element <em>i</em>'s position in the
  file follows the order in which the build reads the table. The search walks from element to element, reading a
  neighbour tuple and then the element tuple of every neighbour it has not seen.</p>
  <ul>
    <li><strong>pgvector 0.8.7 and pgvectorfast</strong> use the same pages. pgvectorfast changes how they are read
    (Calico's block-to-frame table and optimistic, lock-free reads), not what they contain.</li>
    <li><strong>pgvector_ntq</strong> (the first prototype) replaces each element's float vector with 4-bit
    TurboQuant codes and puts 8 more bits per dimension (ntq12) in a <em>re-rank tuple</em> on separate pages,
    appended as the build goes. It also offers ntq10 (6 bits, 304-byte tuples) and an exact float copy
    (1,552 bytes).</li>
    <li><strong>pgvectorfast_ntq</strong> (benchmarked here) stores the same tuples, but reserves all re-rank pages
    before the graph pages, so the graph pages stay consecutive as the neighbour-placement code assumes. Its
    metapage is version 2.</li>
  </ul>
</section>

<section>
  <h3>1&nbsp;&nbsp;One page, to scale</h3>
  <figure><div class="tbl">{f1}</div><figcaption>{esc(c1)} Tuples fill the page from the end down, and their
  line pointers from the front up. An element and its neighbour tuple must share a page, which is what leaves
  the free space.</figcaption></figure>
</section>

<section>
  <h3>2&nbsp;&nbsp;Inside the tuples</h3>
  <figure><div class="tbl">{f2}</div><figcaption>{esc(c2)} The neighbour tuple has room for 2m = {NEIGH_SLOTS}
  neighbours. PiPNN's graph fills {MEAN_DEGREE} of them on average, and the rest stay empty. The re-rank tuple
  is read only for the candidates being re-scored at the end of a search, not during the walk.</figcaption></figure>
</section>

<section>
  <h3>3&nbsp;&nbsp;The whole index file</h3>
  <figure><div class="tbl">{f3}</div><figcaption>{esc(c3)} Bar lengths are proportional to size. In the
  prototype, each element's re-rank tuple and graph pair are written to whichever page of each kind is current,
  and a full page is replaced by appending a new block, so the two kinds alternate through the file (zoom: M
  metapage, G graph page, R re-rank page). 32 KB pages hold {p32q} pairs and {r32} re-rank tuples, against
  {p8q} and {r8} at 8 KB. The file barely shrinks, but it has a quarter as many pages: {b32q:,} against
  {b8q:,}. That shrinks Calico's 8-byte-per-page translation table from about
  {b8q * 8 / 1e6:.0f} MB to {b32q * 8 / 1e6:.0f} MB.</figcaption></figure>
  <p>The reordered layout changes no page format. It only changes which elements share a page: with the table
  loaded in the graph's node order, a node's neighbours land on its own 32 KB page 5.9% of the time instead of
  0.1%, and expanding a node touches 34.6 distinct pages instead of 39.4.</p>
</section>

<section>
  <h3>4&nbsp;&nbsp;The structures, by C type</h3>
  <p>Each piece of a page is a C struct written to disk as is. In pgvector and both forks they live in
  <code>src/hnsw.h</code>, except <code>Vector</code> (<code>src/vector.h</code>). The page header, line pointers
  and tuple addresses are PostgreSQL's own. Sizes are for 384 dimensions and m = 32, rounded up to 8 bytes
  (<code>MAXALIGN</code>) as stored.</p>
  <div class="tbl"><table class="ctypes">
    <thead><tr><th scope="col">on disk</th><th scope="col">C type</th><th scope="col">defined in</th>
    <th scope="col">size</th><th scope="col">fields (bytes)</th></tr></thead>
    <tbody>{STRUCT_ROWS}</tbody>
  </table></div>
  <p class="note">The two TurboQuant versions store the same bytes under slightly different names. In
  pgvector_ntq, the element's value is <code>HnswTqCode</code> (<code>pdim</code>, <code>scale</code>,
  <code>norm</code>, <code>code[]</code>), and the re-rank tuple's fields are <code>scale</code> and
  <code>data[]</code>, which can also hold a whole <code>Vector</code> when <code>rerank = 'exact'</code>. The
  4-bit value sits in the element tuple where a <code>Vector</code> would. Its <code>marker</code> (−1) is where
  <code>Vector.dim</code> would be, so no code path can mistake it for floats.</p>
</section>

<section>
  <h3>5&nbsp;&nbsp;Check against the measured indexes</h3>
  <div class="tbl"><table>
    <thead><tr><th scope="col">index</th><th scope="col">computed from the structs</th><th scope="col">measured</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
  <p class="note">The float graph here is the one-layer PiPNN import. An HNSW graph built by pgvector itself also
  has upper layers: about 1 element in m has a neighbour tuple with (level + 2) × m slots, which is why the
  m = 32 HNSW index measured about 54 GB.</p>
</section>
</article>
"""


if __name__ == "__main__":
    for k in ("FLOAT_ELEM", "TQ_ELEM", "NEIGH", "RERANK"):
        print(k, globals()[k])
    print("pairs/page 8K float", pairs_per_page(8192, FLOAT_ELEM), "8K tq4", pairs_per_page(8192, TQ_ELEM),
          "32K tq4", pairs_per_page(32768, TQ_ELEM), "rerank 8K", rerank_per_page(8192), "32K", rerank_per_page(32768))
    for b, q in ((8192, False), (8192, True), (32768, True)):
        blocks = index_blocks(b, q)
        print(b, q, blocks, sum(blocks), f"{gib(sum(blocks), b):.2f} GiB")
    print("".join(interleaved_blocks(30)))
