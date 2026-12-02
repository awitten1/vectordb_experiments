#!/usr/bin/env python3
"""Turn hn_g5b_prof.sh's profiles into one JSON document for the profile page,
plus a Markdown summary.

  python3 bench/cloudlab/hn_g5b_prof_report.py bench/profiles/hn-g5b-prof [--json out.json] [--md out.md]

Per configuration <arm>-c<clients>-ef<ef>:
  qps, recall            the client's result row (label g5bprof-<arm>)
  cpu                    /proc/stat over the wait window (net_diag): cores busy
                         as user, system, softirq, irq; idle
  cats                   server CPU in Postgres processes by category, in cores
                         and in microseconds per query, from the LBR call-graph
                         window (499 Hz, 20 s): every sample's stack is put in
                         one category (rules in categorize())
  other_procs            cores in processes other than postgres (perf, kernel
                         threads, the network softirq in idle context)
  counters               IPC, DRAM read/write GB/s and bytes per query, LLC
                         miss ratio, dTLB walk share, Top-Down level 1 and 2
  waits                  what client backends were doing (10 Hz samples):
                         share on CPU, waiting on each wait event
  lines                  precise (PEBS) cycles and L3-missing loads by source
                         line, for the hottest lines in Postgres processes
  tree                   the call tree (stacks merged, pruned below 0.05% of the
                         configuration's samples) for the flame graph, values in
                         samples
"""
import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WINDOW_S = 20.0
HZ = 499
ARMS = ["tq4off", "tq4on", "pvf", "pvfnopf", "pgv"]

# Kernel entry points: frames from the first of these onward are kernel frames
# (the folded stacks carry no dso; with LBR, user frames come from the branch
# records and kernel frames from the kernel's own unwinder, appended after).
K_ENTRY = re.compile(r"^(entry_SYSCALL|asm_|ret_from_|common_interrupt|sysvec_|__irqentry|irq_|"
                     r"exc_|do_syscall|x64_sys_call|__x64_sys|syscall_|native_|__sysvec|"
                     r"error_entry|apic_timer|smp_)")
K_NET = re.compile(r"tcp_|inet_|sock_|sk_|__sys_sendto|__sys_recvfrom|sendto|recvfrom|net_rx|napi|"
                   r"__netif|netif_|ip_|ipv4|mlx5|skb|__dev_queue|dev_hard|unix_stream|"
                   r"__sys_sendmsg|__sys_recvmsg|sock_poll|ep_poll|do_epoll|ep_send|epoll")
K_SCHED = re.compile(r"schedule|futex|semop|do_semtimedop|__x64_sys_semtimedop|do_nanosleep|"
                     r"select_task_rq|try_to_wake_up|ttwu|pick_next|dequeue_task|enqueue_task|"
                     r"finish_task_switch|context_switch|wake_up_q|do_idle|cpuidle")
K_FAULT = re.compile(r"page_fault|do_user_addr_fault|handle_mm_fault|exc_page_fault")

LOCK = re.compile(r"^(LockPage|UnlockPage|LockAcquireExtended|LockAcquire|LockRelease|LockReleaseAll|"
                  r"LockRelationOid|UnlockRelationId|LockRelationId|ConditionalLockPage)$")
LWLOCK_WAIT = re.compile(r"^(LWLockAcquire|LWLockQueueSelf|LWLockWaitListLock|PGSemaphoreLock|"
                         r"LWLockRelease|LWLockWakeup|PGSemaphoreUnlock|perform_spin_delay|s_lock)$")

# User-space categories, matched from the leaf outward: the innermost frame
# that matches decides (so palloc under the graph walk is the graph walk).
USER_CATS = [
    ("distance", re.compile(r"L2SquaredDistance|l2_squared_distance|vector_l2_squared|l2_distance|"
                            r"InnerProduct|vector_negative_inner|vector_inner|HnswTqCodeDistance|TqNavDot|"
                            r"TqCombine|HnswTqValueDistance|TqDist|Avx512|AvxFma.*Distance|Distance$")),
    ("rerank", re.compile(r"HnswTqRerank|TqRefine|TqGetBits|TqRefineCells|TqRotate|HnswTqMakeValue|"
                          r"TqNorm|HnswTqLoadState|Rerank|CompareCandidatesDesc|list_sort")),
    ("buffers", re.compile(r"ReadBuffer|StartReadBuffer|PinBuffer|UnpinBuffer|ReleaseBuffer|BufTable|"
                           r"LockBuffer|ResourceOwner|BufferGetBlockNumber|BufferIsValid|WaitReadBuffers|"
                           r"BufferGetPage|MarkBufferDirtyHint|ConditionalLockBuffer|IncrBufferRefCount|"
                           r"PrivateRefCount|TrackNewBufferPin|LockBufHdr|UnlockBufHdr|ReadRecentBuffer|"
                           r"PrefetchSharedBuffer|PrefetchBuffer|BufferAlloc|PinBufferForBlock|"
                           r"^Calico|^calico_|pgstat_count_io_op|pgstat_count_backend_io_op")),
    ("graph", re.compile(r"^Hnsw|^hnsw_|tidhash|offsethash|pointerhash|pairingheap|CompareNearer|"
                         r"CompareFurther|CountElement|AddToVisited|InitVisited|visited|hnswgettuple")),
]

CAT_ORDER = ["graph", "distance", "rerank", "buffers", "lock", "query", "knet", "ksched", "kother", "unknown"]
CAT_NAMES = {
    "graph": "Graph walk",
    "distance": "Distance (separate function)",
    "rerank": "tq4 rerank",
    "buffers": "Buffer access",
    "lock": "Lock manager",
    "query": "Statement overhead",
    "knet": "Kernel: network",
    "ksched": "Kernel: sleep & wake",
    "kother": "Kernel: other",
    "unknown": "Unresolved",
}


def categorize(frames: list[str]) -> str:
    """frames: outermost first, comm excluded."""
    k = next((i for i, f in enumerate(frames) if K_ENTRY.match(f)), None)
    user = frames if k is None else frames[:k]
    kern = [] if k is None else frames[k:]
    # Any time spent under the lock manager, user or kernel (the semaphore
    # sleep and wake-ups of a contended LWLock), is the lock's.
    if any(LOCK.match(f) for f in user):
        return "lock"
    if kern:
        ks = ";".join(kern)
        if user and LWLOCK_WAIT.match(user[-1]):
            return "lock"
        if K_NET.search(ks):
            return "knet"
        if K_SCHED.search(ks):
            return "ksched"
        if K_FAULT.search(ks):
            pass
        return "kother"
    for f in reversed(user):
        for name, pat in USER_CATS:
            if pat.search(f):
                return name
    if not user or all(f in ("[unknown]", "") for f in user):
        return "unknown"
    return "query"


FLAT = re.compile(r"^\s+([\d.]+)%\s+(\S+)\s+(\S+)\s+\[(.)\]\s+(.+?)\s*$")


def read_flat(path: Path):
    """Self time by (kind, symbol) for postgres processes from perf_export's
    report.txt (period-weighted shares of all samples)."""
    rows = Counter()
    for line in path.read_text(errors="replace").splitlines():
        m = FLAT.match(line)
        if m and m.group(2) == "postgres":
            rows[(m.group(4), m.group(5))] += float(m.group(1))
    return rows


def leaf_cat(kind: str, sym: str) -> str:
    """A function's category from its name alone (no stack)."""
    if sym == "[unknown]" or sym.startswith("0x"):
        return "unknown"
    if kind == "k":
        return "knet" if K_NET.search(sym) else "ksched" if K_SCHED.search(sym) else "kother"
    if LOCK.match(sym):
        return "lock"
    for name, pat in USER_CATS:
        if pat.search(sym):
            return name
    if LWLOCK_WAIT.match(sym):
        return "buffers"
    return "query"


def resolved(frames) -> bool:
    return any(f not in ("[unknown]", "…") and not f.startswith("0x") for f in frames)


def read_folded(path: Path):
    by_comm = Counter()
    stacks = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            stack, n = line.rsplit(" ", 1)
            n = int(n)
            parts = stack.split(";")
            by_comm[parts[0]] += n
            if parts[0] == "postgres":
                stacks.append((parts[1:], n))
    return by_comm, stacks


ROOT = "PostgresMain"


def stitch(stacks, dominance=0.9):
    """Rejoin stacks that lost their outer frames to their usual callers.

    System-wide LBR call stacks are not kept across a context switch, so a
    backend preempted mid-search resumes with only the calls it makes after:
    its stacks start at, say, HnswSearchLayer instead of PostgresMain. For each
    function, the complete stacks (rooted at PostgresMain) give the path it is
    reached by; a cut stack whose first frame is reached by one path in at
    least `dominance` of the complete samples is put under that path. Returns
    the stacks and the samples moved."""
    paths = defaultdict(Counter)
    for frames, n in stacks:
        if not frames or frames[0] != ROOT:
            continue
        k = next((i for i, f in enumerate(frames) if K_ENTRY.match(f)), len(frames))
        seen = set()
        for i in range(1, k):
            if frames[i] not in seen:  # the outermost call of a recursive function
                seen.add(frames[i])
                paths[frames[i]][tuple(frames[:i])] += n
    canon = {}
    for f, c in paths.items():
        path, m = c.most_common(1)[0]
        if m >= dominance * sum(c.values()):
            canon[f] = list(path)
    out, moved = [], 0
    for frames, n in stacks:
        if frames and frames[0] != ROOT and frames[0] in canon:
            out.append((canon[frames[0]] + frames, n))
            moved += n
        else:
            out.append((frames, n))
    return out, moved


def tree_of(stacks, total, frac=0.0005):
    """Merge stacks into a call tree; children under frac of total fold into the parent."""
    root = {"n": "all", "v": 0, "c": {}}
    for frames, n in stacks:
        k = next((i for i, f in enumerate(frames) if K_ENTRY.match(f)), None)
        if k is not None and len(frames) - k > 4:
            # Kernel chains run 20-30 frames deep: keep the entry, the two
            # innermost frames and a marker between (the categories above
            # come from the full stack)
            frames = frames[:k + 1] + ["…"] + frames[-2:]
        root["v"] += n
        node = root
        kern = False
        for f in frames:
            kern = kern or bool(K_ENTRY.match(f))
            ch = node["c"].get(f)
            if ch is None:
                ch = node["c"][f] = {"n": f, "v": 0, "c": {}, "t": frame_cat(f, kern)}
            ch["v"] += n
            node = ch
    lim = total * frac

    def prune(node):
        kids = [prune(c) for c in node["c"].values() if c["v"] >= lim]
        kids.sort(key=lambda c: -c["v"])
        out = {"n": node["n"], "v": node["v"]}
        if node.get("t"):
            out["t"] = node["t"]
        if kids:
            out["c"] = kids
        return out
    return prune(root)


def frame_cat(f: str, kern: bool) -> str:
    """One frame's own category, for colouring the flame graph."""
    if kern:
        return "knet" if K_NET.search(f) else "ksched" if K_SCHED.search(f) else "kother"
    if LOCK.match(f):
        return "lock"
    for name, pat in USER_CATS:
        if pat.search(f):
            return name
    if LWLOCK_WAIT.match(f):
        return "buffers"
    return "unknown" if f == "[unknown]" else "query"


def num(s: str) -> float:
    return float(s.replace(",", ""))


def counters(prof: Path, name: str):
    out = {}
    st = prof / f"{name}.stat.txt"
    if st.exists():
        s = st.read_text()
        g = lambda ev: (lambda m: num(m.group(1)) if m else None)(re.search(r"([\d,]+)\s+" + re.escape(ev) + r"\b", s))
        cyc, ins = g("cycles"), g("instructions")
        out["ipc"] = ins / cyc if cyc and ins else None
        out["llc_miss"] = (g("LLC-load-misses") or 0) / (g("LLC-loads") or 1)
        out["dram_rd_gbs"] = sum(num(x) for x in re.findall(r"([\d,.]+) MiB\s+uncore_imc_\d+/cas_count_read/", s)) * 2**20 / 1e9 / WINDOW_S
        out["dram_wr_gbs"] = sum(num(x) for x in re.findall(r"([\d,.]+) MiB\s+uncore_imc_\d+/cas_count_write/", s)) * 2**20 / 1e9 / WINDOW_S
        out["ctx_per_s"] = (g("context-switches") or 0) / WINDOW_S
    td = prof / f"{name}.topdown.txt"
    if td.exists():
        t = td.read_text()
        for k in ["retiring", "frontend_bound", "bad_speculation", "backend_bound", "memory_bound", "core_bound",
                  "fetch_latency", "fetch_bandwidth", "branch_mispredicts", "machine_clears", "light_operations",
                  "heavy_operations"]:
            m = re.search(r"([\d.]+) %\s+tma_" + k + r"\b", t)
            out["td_" + k] = float(m.group(1)) / 100 if m else None
    tl = prof / f"{name}.tlb.txt"
    if tl.exists():
        t = tl.read_text()
        g = lambda ev: (lambda m: num(m.group(1)) if m else None)(re.search(r"([\d,]+)\s+" + re.escape(ev) + r"\b", t))
        dur, ref = g("dtlb_load_misses.walk_duration") or g("dtlb_load_misses.walk_active"), g("ref-cycles")
        out["walk_share"] = dur / ref if dur and ref else None
    return out


def proc_stat(prof: Path, name: str):
    a, b = prof / f"{name}.stat0", prof / f"{name}.stat1"
    if not (a.exists() and b.exists()):
        return None
    def cpu(p):
        for line in p.read_text().splitlines():
            f = line.split()
            if f and f[0] == "cpu":
                return list(map(int, f[1:9]))
    x = [j - i for i, j in zip(cpu(a), cpu(b))]
    tot = sum(x)
    ncpu = sum(1 for line in a.read_text().splitlines() if re.match(r"cpu\d+ ", line))
    c = lambda v: v / tot * ncpu
    return {"ncpu": ncpu, "user": c(x[0] + x[1]), "system": c(x[2]), "irq": c(x[5]), "softirq": c(x[6]),
            "iowait": c(x[4]), "idle": c(x[3]), "steal": c(x[7])}


def waits(prof: Path, name: str):
    p = prof / f"{name}.waits.txt"
    if not p.exists():
        return None
    cnt = Counter()
    for line in p.read_text().splitlines():
        f = line.split(" ", 1)
        if len(f) == 2:
            cnt[f[1].strip()] += 1
    tot = sum(cnt.values()) or 1
    return {"samples": tot, "share": {k: v / tot for k, v in cnt.most_common()}}


REPO = Path(__file__).resolve().parents[2]
# The source trees the profiled binaries were built from (the nodes build the
# same commits: pgvectorfast_ntq b2fabd1, pgvector 0.8.7, Postgres's tree)
SRC_ROOTS = {"vectorfast.so": REPO / "pgvectorfast_ntq", "vector.so": REPO / "pgvector",
             "postgres": REPO / "postgres" / "source"}
_files: dict = {}


def source_text(dso: str, srcline: str) -> str | None:
    """The text of file:line, found by base name under the dso's source tree."""
    m = re.match(r"(.+):(\d+)$", srcline)
    root = SRC_ROOTS.get(dso)
    if not m or root is None or not root.exists():
        return None
    base, ln = Path(m.group(1)).name, int(m.group(2))
    key = (dso, base)
    if key not in _files:
        hits = sorted(root.rglob(base))
        _files[key] = hits[0].read_text(errors="replace").splitlines() if hits else None
    lines = _files[key]
    return lines[ln - 1].strip() if lines and 0 < ln <= len(lines) else None


SEC = re.compile(r"^# Samples: .* of event '([^']+)'")
LINE = re.compile(r"^\s+([\d.]+)%\s+(\d+)\s+(\S+)\s+\[(.)\]\s+(.+?)\s{2,}(\S+)\s*$")
SYMROW = re.compile(r"^\s+([\d.]+)%\s+(\d+)\s+(\S+)\s+\[(.)\]\s+(.+?)\s*$")


def precise(prof: Path, name: str, top=40):
    out = {}
    p = prof / f"{name}.precise.lines.txt"
    if p.exists():
        ev = None
        for line in p.read_text().splitlines():
            m = SEC.match(line)
            if m:
                ev = "l3miss" if "l3_miss" in m.group(1) else "cycles"
                out.setdefault(ev, [])
                continue
            m = LINE.match(line)
            if m and ev:
                out[ev].append({"pct": float(m.group(1)) / 100, "n": int(m.group(2)), "dso": Path(m.group(3)).name,
                                "sym": m.group(5), "line": m.group(6)})
        for ev in out:
            out[ev] = out[ev][:top]
            for r in out[ev]:
                r["code"] = source_text(r["dso"], r["line"])
    syms = {}
    p = prof / f"{name}.precise.syms.txt"
    if p.exists():
        ev = None
        for line in p.read_text().splitlines():
            m = SEC.match(line)
            if m:
                ev = "l3miss" if "l3_miss" in m.group(1) else "cycles"
                syms.setdefault(ev, [])
                continue
            m = SYMROW.match(line)
            if m and ev:
                syms[ev].append({"pct": float(m.group(1)) / 100, "dso": Path(m.group(3)).name, "sym": m.group(5)})
        for ev in syms:
            syms[ev] = syms[ev][:25]
    return {"lines": out, "syms": syms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof")
    ap.add_argument("--json")
    ap.add_argument("--md")
    ap.add_argument("--no-tree", action="store_true")
    a = ap.parse_args()
    prof = Path(a.prof)
    res = {}
    rp = prof / "client-results.jsonl"
    if rp.exists():
        for line in rp.read_text().splitlines():
            r = json.loads(line)
            arm = r["label"].split("-", 1)[1]
            res[(arm, r["clients"], r["search_value"])] = r  # latest wins
    configs = []
    for fd in sorted(prof.glob("*.perf.export/folded.gz")):
        name = fd.parent.name.removesuffix(".perf.export")
        m = re.match(r"(\w+)-c(\d+)-ef(\d+)$", name)
        if not m:
            continue
        arm, c, ef = m.group(1), int(m.group(2)), int(m.group(3))
        r = res.get((arm, c, ef), {})
        qps = r.get("qps")
        by_comm, stacks = read_folded(fd)
        pg = by_comm.get("postgres", 0)
        # Categories: the flat profile's self time per leaf function (complete),
        # split as that leaf's resolved stacks split (LBR returns no usable
        # stack for some samples, more of them at high ef); leaves with no
        # resolved stack go by name.
        by_leaf = defaultdict(Counter)
        res_n = 0
        for frames, n in stacks:
            if resolved(frames):
                by_leaf[frames[-1]][categorize(frames)] += n
                res_n += n
        flat = read_flat(prof / f"{name}.flat.txt")
        flat_tot = sum(flat.values()) or 1
        share = Counter()
        for (kind, sym), v in flat.items():
            d = by_leaf.get(sym)
            if d:
                t = sum(d.values())
                for k2, n2 in d.items():
                    share[k2] += v / flat_tot * n2 / t
            else:
                share[leaf_cat(kind, sym)] += v / flat_tot
        cat = Counter({k: share[k] * pg for k in CAT_ORDER})
        cores = lambda n: n / HZ / WINDOW_S
        usq = (lambda n: n / HZ / (qps * WINDOW_S) * 1e6) if qps else (lambda n: None)
        cfg = {
            "name": name, "arm": arm, "clients": c, "ef": ef, "qps": qps, "recall": r.get("recall"),
            "p50_ms": r.get("p50_ms") or r.get("latency_p50_ms"), "pg_samples": pg,
            "pg_cores": cores(pg), "pg_us_per_q": usq(pg),
            "other_procs": {k: cores(v) for k, v in by_comm.most_common(8) if k != "postgres"},
            "cats": {k: {"cores": cores(cat[k]), "us": usq(cat[k]), "share": cat[k] / pg if pg else 0} for k in CAT_ORDER},
            "stack_coverage": res_n / pg if pg else 0,
            "cpu": proc_stat(prof, name), "counters": counters(prof, name), "waits": waits(prof, name),
            "precise": precise(prof, name),
        }
        cn = cfg["counters"]
        if qps and cn.get("dram_rd_gbs") is not None:
            cn["dram_rd_kb_per_q"] = cn["dram_rd_gbs"] * 1e9 / qps / 1e3
        if not a.no_tree:
            rs, moved = stitch([(f, n) for f, n in stacks if resolved(f)])
            cfg["rejoined"] = moved / pg if pg else 0
            cfg["tree"] = tree_of(rs, sum(n for _, n in rs))
        configs.append(cfg)
    order = {k: i for i, k in enumerate(ARMS)}
    configs.sort(key=lambda d: (order.get(d["arm"], 9), d["clients"], d["ef"]))
    doc = {"window_s": WINDOW_S, "hz": HZ, "cat_order": CAT_ORDER, "cat_names": CAT_NAMES, "configs": configs}
    if a.json:
        Path(a.json).write_text(json.dumps(doc, separators=(",", ":")))
    lines = ["config | QPS | busy cores (/proc/stat) | pg cores | pg us/q | " + " | ".join(CAT_NAMES[k] for k in CAT_ORDER),
             "|".join(["---"] * (5 + len(CAT_ORDER)))]
    for d in configs:
        busy = (d["cpu"]["ncpu"] - d["cpu"]["idle"]) if d["cpu"] else None
        lines.append(f"{d['name']} | {d['qps'] or 0:.0f} | {busy or 0:.1f} | {d['pg_cores']:.1f} | {d['pg_us_per_q'] or 0:.0f} | " +
                     " | ".join(f"{(d['cats'][k]['us'] or 0):.0f} ({d['cats'][k]['share'] * 100:.0f}%)" for k in CAT_ORDER))
    lines.append("")
    lines.append("config | IPC | DRAM rd GB/s | DRAM KB/q | walk % | retiring | frontend | bad spec | mem bound | core bound | top waits")
    lines.append("|".join(["---"] * 11))
    for d in configs:
        cn, w = d["counters"], d["waits"] or {"share": {}}
        f = lambda v, p=False: "?" if v is None else (f"{v * 100:.0f}%" if p else f"{v:.2f}")
        tw = ", ".join(f"{k} {v * 100:.0f}%" for k, v in list(w["share"].items())[:4])
        lines.append(f"{d['name']} | {f(cn.get('ipc'))} | {f(cn.get('dram_rd_gbs'))} | {f(cn.get('dram_rd_kb_per_q'))} | "
                     f"{f(cn.get('walk_share'), True)} | {f(cn.get('td_retiring'), True)} | {f(cn.get('td_frontend_bound'), True)} | "
                     f"{f(cn.get('td_bad_speculation'), True)} | {f(cn.get('td_memory_bound'), True)} | {f(cn.get('td_core_bound'), True)} | {tw}")
    md = "\n".join(lines)
    if a.md:
        Path(a.md).write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
