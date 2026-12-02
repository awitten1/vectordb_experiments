#!/usr/bin/env bash
# The index not fitting in memory: each arm with shared_buffers at 100% (all
# resident, as every earlier run), then 50%, 25% and 12.5% of its index, on the
# same c220g5 pair and PiPNN graph. Direct I/O (debug_io_direct = data), so
# shared_buffers is the only cache and every miss is an 8 KB read from the SSD
# (Intel DC S3500, SATA); io_method = sync, so each backend issues its own reads
# (the default worker method would funnel them through 3 I/O workers).
#
#   arms (ARMS; run 1 measured tq4's 100% first, then the budgets below 100%
#   were redone after a fix, float first to save an index swap, so the default
#   order is now pvf pgv tq4):
#     tq4  pgvectorfast_ntq b2fabd1, tq4 + ntq12 index (30 GB), rerank_limit 100,
#          hnsw.scan_lock off
#     pvf  the same library on the float index (52 GB), scan lock off
#     pgv  stock pgvector 0.8.7 on the float index
#   The tq4 and float indexes cannot share the table (two HNSW indexes on the
#   same column leave the planner a choice), so tq4 replaces float
#   (PIPNN_DROP names it; ~23 min) and float replaces tq4 for pvf (~6 min). The
#   halfvec index stays; nothing queries or prewarms it.
#
#   load: a pool of 1M queries (make_query_pool.py: base rows moved off their
#   point by a held-out query's typical nearest-neighbour distance), each
#   client cycling its own slice from a random place (before that fix every
#   run restarted each slice at 0 and, at a few queries per second, replayed
#   the same queries: those results are labelled -replay and set aside); 1,000 held-out queries would only need their
#   own footprint to fit. Recall comes from one untimed pass over the 1,000
#   held-out queries after each window, and must not change with memory.
#
#   0. fio: 8 KB random reads, direct, 1/8/40/90 synchronous jobs (the ceiling)
#   per arm:
#   1. index swap (tq4, pvf)
#   2. 100% server (112 GB, nothing prewarmed): footprint, the distinct pages
#      that 1K, 10K, 100K and 1M pool queries touch (evict, one pass, count)
#   3. per budget: restart with shared_buffers = budget, huge pages; prewarm
#      (100% only) or 4 x 60 s of pool queries (others; the log shows the hit
#      ratio settling); ef 40/80/320 at 90 then 1 clients, 30 s warm-up and 60 s
#      window per point (60 s warm-up since the fix), recording buffer reads/hits for index and heap,
#      residency and pg_stat_io read latency; iostat for the session; a perf
#      profile at 90 clients, ef 80
#   4. recall gate: every budget equals 100% at every ef (tolerance 0)
#
#   caffeinate -i bench/cloudlab/hn_g5b_mem.sh
# Steps are detached and resumable (lib.sh); bump RUN to redo them. Don't edit
# while it runs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=bench/cloudlab/nodes-wisc.sh
. "$HERE/nodes-wisc.sh"
export ENV_FILE=bench/cloudlab/hn.env
export SMOKE=0
# shellcheck source=bench/cloudlab/lib.sh
. "$HERE/lib.sh"
# shellcheck source=bench/cloudlab/hp_lib.sh
. "$HERE/hp_lib.sh"

RUN="${RUN:-1}"
ARMS="${ARMS:-pvf pgv tq4}"
PCTS="${PCTS:-100 50 25 12.5}"
EFS=40,80,320
T="hng5b-mem-r$RUN"
DS=hackernews_minilm_384
JSONL="bench/results/$DS.jsonl"
PD=hn-g5b-mem-prof
OUT="bench/profiles/$PD"
CG_FILE="$STEPS/hng5b-prof-r1-callgraph"
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
POOL="bench/data/${DS}_loadpool_1000000.npy"
# shellcheck disable=SC2016  # expanded on the node
FLOAT_IDX='${PIPNN_TABLE}_hnsw_m${PIPNN_M}_ef_construction64'
TQ_IDX="${FLOAT_IDX}_tq4_ntq12"
# Index sizes from the earlier imports (same graph, same table, so the same
# layout); the check step asserts them before a budget is derived from them.
TQ_BLOCKS=3867358
FLOAT_BLOCKS=6861441
FULL_MB=114688   # 112 GB, QUERY_SB: table and index resident
# shellcheck disable=SC2016  # expanded on the node
PIP_ARGS='--index hnsw --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64'
COMMON="--set track_io_timing=on --query-pool $POOL"
PG_OPTS="-c huge_pages=on -c debug_io_direct=data -c io_method=sync"
NOPG='if pgrep -x postgres >/dev/null; then echo "error: a Postgres is running"; exit 1; fi'
WINDOW=60
PT_WARM=60

arm_conf() {  # sets SERVE ARGS IDX BLOCKS BUILD for arm $1
  case "$1" in
    tq4) SERVE="SERVE_ARM=fast FAST_SO=$NTQ_SO"; IDX="$TQ_IDX"; BLOCKS=$TQ_BLOCKS
         ARGS="$PIP_ARGS --quantizer tq4 --rerank ntq12 --set hnsw.scan_lock=off --set hnsw.rerank_limit=100"
         BUILD="FAST_SO=$NTQ_SO PIPNN_QUANTIZER=tq4 PIPNN_DROP=\"$FLOAT_IDX\"" ;;
    pvf) SERVE="SERVE_ARM=fast FAST_SO=$NTQ_SO"; IDX="$FLOAT_IDX"; BLOCKS=$FLOAT_BLOCKS
         ARGS="$PIP_ARGS --set hnsw.scan_lock=off"
         BUILD="FAST_SO=$NTQ_SO PIPNN_DROP=\"$TQ_IDX\"" ;;
    pgv) SERVE="SERVE_ARM=stock"; IDX="$FLOAT_IDX"; BLOCKS=$FLOAT_BLOCKS
         ARGS="$PIP_ARGS"; BUILD="" ;;
    *) echo "error: unknown arm $1" >&2; exit 1 ;;
  esac
}
budget_mb() {  # budget_mb <blocks> <pct>: shared_buffers in MB (128 blocks per MB)
  if [ "$2" = 100 ]; then echo $FULL_MB; else awk -v b="$1" -v p="$2" 'BEGIN { m = b * p / 100 / 128; print (m == int(m)) ? m : int(m) + 1 }'; fi
}
mem_bench() {  # mem_bench <step> <label> <duration> <args...>: ann_bench from the client
  local name="$1" label="$2" dur="$3"; shift 3
  step "$CLIENT" "$name" "BENCH_LABEL=$label bench/.venv/bin/python bench/ann_bench.py --dataset \"\$DATASET\" $* --num-queries \"\$NUM_QUERIES\" --duration $dur $REMOTE_DSN"
}

# ---- preflight: code on the nodes ------------------------------------------------------------
# ann_bench.py (pool mode) to both, make_query_pool.py to the client,
# run_experiment.sh (PREWARM=0) to the server. ann_bench.py is replaced only
# if the node's copy is HEAD's, so nothing changed on a node is lost.
want="$(git -C "$ROOT" show HEAD:bench/ann_bench.py | shasum -a 256 | cut -d' ' -f1)"
for n in "$SERVER" "$CLIENT"; do
  have="$(ssh_to "$n" "sha256sum < $DEST/bench/ann_bench.py | cut -d' ' -f1")"
  if [ "$have" != "$(shasum -a 256 < "$ROOT/bench/ann_bench.py" | cut -d' ' -f1)" ]; then
    [ "$have" = "$want" ] || { echo "error: $n's ann_bench.py is not HEAD's; look before replacing it" >&2; exit 1; }
  fi
done
for n in "$SERVER" "$CLIENT"; do
  ( cd "$ROOT" && rsync -azR -e "ssh ${SSH_OPTS[*]}" bench/ann_bench.py bench/run_experiment.sh \
      bench/cloudlab/make_query_pool.py bench/cloudlab/recall_gate.py bench/cloudlab/perf_window.sh \
      bench/cloudlab/net_diag.sh bench/cloudlab/perf_export.sh bench/cloudlab/perf_hotlines.sh \
      "$REMOTE_USER@$n.$DOMAIN:$DEST/" )
done

require_measurement_state
step_done "$SERVER" hng5b-nopf-r1-export ||
  { echo "error: hn_g5b_nopf.sh has not finished" >&2; exit 1; }
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-perf-enable" '
  sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 kernel.nmi_watchdog=0
  echo "call graphs: $(cat '"$CG_FILE"')"; mkdir -p '"$OUT"

# ---- 0. the disk's ceiling, and the load pool ------------------------------------------------
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-fio" "$NOPG"'
  command -v fio >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q fio >/dev/null
  findmnt -no SOURCE,FSTYPE /mydata; lsblk -d -o NAME,ROTA,MODEL /dev/sda
  f=/mydata/fio.test
  for j in 1 8 40 90; do
    fio --name=randread8k-j$j --filename=$f --size=16G --direct=1 --rw=randread --bs=8k \
        --ioengine=psync --numjobs=$j --runtime=30 --time_based --group_reporting
  done
  rm -f $f'
step "$CLIENT" "$T-pool" \
  "[ -s $POOL ] && echo 'pool exists' || bench/.venv/bin/python bench/cloudlab/make_query_pool.py --n 1000000"

for arm in $ARMS; do
  arm_conf "$arm"

  # ---- 1. index ------------------------------------------------------------------------------
  if [ -n "$BUILD" ]; then
    step "$SERVER" "$T-$arm-build" "$NOPG; $BUILD bench/run_experiment.sh build_pipnn && ./run_postgres.sh stop"
    # shellcheck disable=SC2016  # expanded on the node
    step "$SERVER" "$T-$arm-build-summary" '
      grep -aE "dropping|reusing|CREATE INDEX|imported graph|^Time:|GB" '"$STEPS/$T-$arm"'-build.log | tail -12; df -h /mydata'
  fi

  for pct in $PCTS; do
    tag="p${pct/./_}"
    mb="$(budget_mb "$BLOCKS" "$pct")"
    S="$T-$arm-$tag"
    L="g5b-mem-$arm-$tag"

    # ---- server at this budget, empty -----------------------------------------------------
    step "$SERVER" "$S-reserve" "QUERY_SB=${mb}MB; $HP_RESERVE"
    step "$SERVER" "$S-serve" \
      "EXTRA_PG_OPTS='$PG_OPTS' PREWARM=0 QUERY_SB=${mb}MB $SERVE SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
    # shellcheck disable=SC2016  # expanded on the node
    step "$SERVER" "$S-check" 'idx='"$IDX"'
      q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
      r=$(q -c "SELECT current_setting('"'"'huge_pages_status'"'"') || '"' '"' || current_setting('"'"'debug_io_direct'"'"') || '"' '"' ||
                       current_setting('"'"'io_method'"'"') || '"' '"' || (SELECT setting::bigint * 8 / 1024 FROM pg_settings WHERE name = '"'"'shared_buffers'"'"') || '"' '"' ||
                       current_setting('"'"'block_size'"'"') || '"' '"' || pg_relation_size('"'"'$idx'"'"') / 8192")
      echo "huge_pages io_direct io_method shared_buffers_MB block_size index_blocks: $r"
      [ "$r" = "on data sync '"$mb"' 8192 '"$BLOCKS"'" ] || { echo "error: expected on data sync '"$mb"' 8192 '"$BLOCKS"'"; exit 1; }
      lib=$(postgres/install/bin/pg_config --pkglibdir)/vector.so
      echo "library: $(readlink -f $lib) calico symbols: $(nm -D $lib | grep -c calico_)"
      q -c "SELECT string_agg(indexrelid::regclass::text, '"', '"' ORDER BY 1) FROM pg_index WHERE indrelid = '"'"'$PIPNN_TABLE'"'"'::regclass"'

    if [ "$pct" = 100 ]; then
      # ---- 2. footprint (empty pool before each N, one pass) -------------------------------
      for n in 1000 10000 100000 1000000; do
        mem_bench "$T-$arm-fp$n" "g5b-mem-$arm-fp" 0 "$ARGS $COMMON --pool-limit $n --evict-first --sweep 80 --clients 90"
      done
      # shellcheck disable=SC2016  # expanded on the node
      step "$SERVER" "$S-prewarm" 'idx='"$IDX"'
        q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
        q -c "SELECT pg_buffercache_evict_all()" >/dev/null
        q -c "SELECT pg_prewarm('"'"'$PIPNN_TABLE'"'"'), pg_prewarm('"'"'$idx'"'"')"'
      mem_bench "$S-warm" "$L-warm" "$WINDOW" "$ARGS $COMMON --sweep 80 --clients 90 --no-save"
    else
      mem_bench "$S-warm" "$L-warm" "$WINDOW" "$ARGS $COMMON --sweep 80,80,80,80 --clients 90 --no-save"
    fi

    # ---- 3. measurements, with iostat over the session --------------------------------------
    ssh_to "$SERVER" "if [ -f $STEPS/$S-iostat.pid ] && kill -0 \$(cat $STEPS/$S-iostat.pid) 2>/dev/null; then echo 'iostat running'; else nohup iostat -dxmt sda 5 >> $STEPS/$S-iostat.txt 2>&1 < /dev/null & echo \$! > $STEPS/$S-iostat.pid; echo iostat started; fi"
    mem_bench "$S-c90" "$L" "$WINDOW" "$ARGS $COMMON --warmup $PT_WARM --sweep $EFS --clients 90"
    mem_bench "$S-c1" "$L" "$WINDOW" "$ARGS $COMMON --warmup $PT_WARM --sweep $EFS --clients 1"
    name="$arm-$tag-c90-ef80"
    if ! { step_done "$CLIENT" "$S-client-prof" && step_done "$SERVER" "$S-perf" && step_done "$SERVER" "$S-wait"; }; then
      start_step "$CLIENT" "$S-client-prof" \
        "BENCH_LABEL=g5bprof-mem-$arm-$tag bench/.venv/bin/python bench/ann_bench.py --dataset \"\$DATASET\" $ARGS $COMMON --sweep 80 --clients 90 --num-queries \"\$NUM_QUERIES\" --duration 170 $REMOTE_DSN"
      start_step "$SERVER" "$S-perf" \
        "PRECISE=1 CALLGRAPH=\$(cat $CG_FILE) PROFILE_DIR=$PD bench/cloudlab/perf_window.sh $name 30 20"
      start_step "$SERVER" "$S-wait" \
        "NIC=$NIC PGWAIT=1 PROFILE_DIR=$PD bench/cloudlab/net_diag.sh $name 30 20"
      wait_step "$SERVER" "$S-wait"
      wait_step "$SERVER" "$S-perf"
      wait_step "$CLIENT" "$S-client-prof"
    fi
    ssh_to "$SERVER" "kill \$(cat $STEPS/$S-iostat.pid) 2>/dev/null; rm -f $STEPS/$S-iostat.pid; true"
    step "$SERVER" "$S-release" "$HP_RELEASE"
  done

  # ---- 4. recall must not depend on memory ---------------------------------------------------
  for pct in $PCTS; do
    [ "$pct" = 100 ] && continue
    tag="p${pct/./_}"
    step "$CLIENT" "$T-$arm-$tag-gate" \
      "bench/.venv/bin/python bench/cloudlab/recall_gate.py g5b-mem-$arm-$tag g5b-mem-$arm-p100 --tol 0 --min-common 3 --results $JSONL"
  done
done

# ---- exports and results -----------------------------------------------------------------------
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-export" 'bench/cloudlab/perf_export.sh '"$OUT"' && bench/cloudlab/perf_hotlines.sh '"$OUT"' &&
  cd '"$OUT"' && for f in *.perf.data; do n=${f%.perf.data}; timeout 900 perf report -i $f --stdio --no-children --sort comm,dso,sym -g none --percent-limit 0.01 > $n.flat.txt 2>$n.flat.log; echo "$n flat $? $(wc -l < $n.flat.txt)"; done'
LPD="$ROOT/$OUT"
mkdir -p "$LPD/server-steps" "$LPD/client-steps"
ssh_to "$CLIENT" "grep -E '\"label\": \"g5b(prof)?-mem-' $DEST/$JSONL" > "$LPD/client-results.jsonl"
rsync -az --exclude '*.data' --exclude '*.data.old' --exclude '*.pdata' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$DEST/$OUT/" "$LPD/"
rsync -az --include "$T-*" --exclude '*' -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/" "$LPD/server-steps/"
rsync -az --include "$T-*" --exclude '*' -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$CLIENT.$DOMAIN:$STEPS/" "$LPD/client-steps/"
say "done; labels g5b-mem-<arm>-<budget> in $OUT/client-results.jsonl"
