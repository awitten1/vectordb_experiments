#!/usr/bin/env bash
# pgvectorfast + PiPNN + tq4 on 8 KB pages, with the per-search scan lock off,
# on a fresh c220g5 pair (nodes-wisc.sh, from 2026-11-28). The same arm as
# hn_g5.sh's g5hp-pgvectorfast-tq4, but served by pgvectorfast_ntq at
# b2fabd1, which adds hnsw.rerank_limit, the AVX-512/AVX2 rerank kernel
# (hnsw.rerank_kernel, default auto) and hnsw.scan_lock.
#
# Prep (the default): everything up to an index ready to serve, no measurement.
#   0. setup_node.sh on both; on the server Postgres (8 KB pages), stock
#      pgvector, pgvectorfast_ntq and pipnn_export
#   1. the full dataset on both nodes, byte-identical
#   2. server: PIPNN_TABLE, its PiPNN graph, imported straight as tq4 + ntq12
#      (no float index, no main table: nothing else is measured)
#   3. a check: on huge pages, block_size 8192, hnsw.scan_lock can be turned
#      off, and one 10 s point at ef 80 (1 client, lock off) whose recall
#      should be near the old graph's 0.9645; then Postgres stops and the
#      huge pages go back
#
# Measurement (MEASURE=1): huge pages, scan lock off, rerank capped at RR
# (default 100 = 10 x k, as in hn_g5_nolock.sh; 0 = rerank every candidate),
# the full ef sweep at 1 client and at CLIENTS (default 90: with the lock off,
# 60 clients leave the server partly idle). Label g5b-tq4-nolock-rr$RR.
# CPU of both nodes and the server's link sampled; saturation report; results
# into bench/profiles/hn-g5b-tq4/.
#
# Run from the workstation, after setup_node.sh's disk mode and sync.sh push:
#   caffeinate -i bench/cloudlab/hn_g5b_tq4.sh             # prep
#   MEASURE=1 caffeinate -i bench/cloudlab/hn_g5b_tq4.sh   # measure
# Steps are detached and resumable (lib.sh); bump RUN to redo them. Don't edit
# this file while it runs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=bench/cloudlab/nodes-wisc.sh
. "$HERE/nodes-wisc.sh"
export ENV_FILE=bench/cloudlab/hn.env
export SMOKE=0
# shellcheck source=bench/cloudlab/lib.sh
. "$HERE/lib.sh"
# shellcheck source=bench/cloudlab/hp_lib.sh
. "$HERE/hp_lib.sh"

RUN="${RUN:-1}"
MEASURE="${MEASURE:-0}"
CLIENTS="${CLIENTS:-90}"
RR="${RR:-100}"
T="hng5b-tq4-r$RUN"
LABEL="g5b-tq4-nolock-rr$RR"
DS=hackernews_minilm_384
JSONL="bench/results/$DS.jsonl"
PD=bench/profiles/hn-g5b-tq4     # same path on the nodes and here
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
# shellcheck disable=SC2016  # expanded on the node
TQ_ARGS='--index hnsw --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64 --quantizer tq4 --rerank ntq12'
NOPG='if pgrep -x postgres >/dev/null; then echo "error: a Postgres is running"; exit 1; fi'

serve_hp() {  # serve_hp <name>: reserve huge pages, serve the tq4 arm, check it
  step "$SERVER" "$T-$1-reserve" "$HP_RESERVE"
  step "$SERVER" "$T-$1-serve" \
    "EXTRA_PG_OPTS='-c huge_pages=on' FAST_SO=$NTQ_SO SERVE_ARM=fast SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
  # shellcheck disable=SC2016  # expanded on the node
  step "$SERVER" "$T-$1-check" 'HP_MIN_GB=50; '"$HP_CHECK"'
    q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
    b=$(q -c "SHOW block_size"); echo "block_size: $b"
    [ "$b" = 8192 ] || { echo "error: not an 8 KB cluster"; exit 1; }
    r=$(q -c "SHOW hnsw.rerank_kernel"); echo "hnsw.rerank_kernel: $r"
    [ "$r" = auto ] || { echo "error: the served library has no hnsw.rerank_kernel"; exit 1; }
    r=$(q -c "SHOW hnsw.scan_lock"); echo "hnsw.scan_lock default: $r"
    [ "$r" = on ] || { echo "error: the served library has no hnsw.scan_lock"; exit 1; }
    r=$(q -c "SET hnsw.scan_lock = off" -c "SHOW hnsw.scan_lock" | tail -1); echo "hnsw.scan_lock after SET off: $r"
    [ "$r" = off ] || { echo "error: cannot turn hnsw.scan_lock off"; exit 1; }'
}

if [ "$MEASURE" != 1 ]; then
# ---- 0. Node setup and builds -------------------------------------------------
for n in "$SERVER" "$CLIENT"; do
  step_done "$n" g5b-setup || start_step "$n" g5b-setup "bench/cloudlab/setup_node.sh"
done
wait_step "$SERVER" g5b-setup
wait_step "$CLIENT" g5b-setup

step "$SERVER" g5b-build-pg "./build_postgres.sh && SKIP_PRISM=1 ./build_extensions.sh"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" g5b-build-ntq '
  set -eo pipefail
  PGC=$PWD/postgres/install/bin/pg_config
  grep -qE "^#define BLCKSZ 8192$" "$($PGC --includedir-server)/pg_config.h" ||
    { echo "error: this Postgres is not built with 8 KB pages"; exit 1; }
  so=pgvectorfast_ntq/vectorfast.so
  make -C pgvectorfast_ntq clean PG_CONFIG=$PGC > /dev/null
  make -C pgvectorfast_ntq -j"$(nproc)" PG_CONFIG=$PGC 2>&1 | grep -E " error|error:" || true
  st=$(strings $so)
  for s in hnsw.build_graph_file hnsw.scan_lock hnsw.rerank_kernel hnsw.rerank_limit "quantizer \"tq4\""; do
    grep -q "$s" <<< "$st" || { echo "error: no $s in $so"; exit 1; }
  done
  [ "$(nm $so | grep -c " calico_")" -gt 0 ] || { echo "error: no calico symbols in $so"; exit 1; }
  echo "built $so"
  b=pgvectorfast_pipnn/tools/pipnn_export/build
  cmake -S pgvectorfast_pipnn/tools/pipnn_export -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DPG_CONFIG=$PGC > $b.configure.log 2>&1 || { tail -30 $b.configure.log; exit 1; }
  cmake --build $b -j"$(nproc)" --target pipnn_export 2>&1 | tail -3
  [ -x $b/pipnn_export ] && echo "built $b/pipnn_export"'

# ---- 1. The full dataset on both nodes, then check the copies agree ----------
# shellcheck disable=SC2016  # expanded on the node
data_cmd='cd bench && .venv/bin/python -c "import sys, datasets; ds = datasets.load(sys.argv[1], num_queries=int(sys.argv[2])); print(ds.name, ds.train.shape, ds.test.shape)" hackernews "$NUM_QUERIES" && df -h /mydata /mydata_hdd'
for n in "$SERVER" "$CLIENT"; do
  step_done "$n" g5b-data || start_step "$n" g5b-data "$data_cmd"
done
wait_step "$SERVER" g5b-data
wait_step "$CLIENT" g5b-data
sums=()
for n in "$SERVER" "$CLIENT"; do
  sums+=("$(ssh_to "$n" "cd $DEST/bench/data && sha256sum ${DS}_train.npy ${DS}_meta.npz")")
done
printf '%s\n' "${sums[@]}" >&2
[ "${sums[0]}" = "${sums[1]}" ] || { echo "error: the two nodes' dataset files differ" >&2; exit 1; }

# ---- 2. The PiPNN graph, imported as tq4 ---------------------------------------
require_measurement_state
step "$SERVER" "$T-build-tq4" "$NOPG; FAST_SO=$NTQ_SO PIPNN_QUANTIZER=tq4 bench/run_experiment.sh build_pipnn"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-build-tq4-summary" '
  grep -aE "loaded|PiPNN index construction took|final graph stats|built in|wrote /var|imported graph|^Time:|GB" /mydata/steps/'"$T"'-build-tq4.log | tail -15
  df -h /mydata /var/tmp'

# ---- 3. Check: served on huge pages, lock off works, recall looks right -------
step "$CLIENT" "$T-client-idle" \
  'if pgrep -x ginger_bench >/dev/null; then echo "error: a ginger_bench is running"; exit 1; fi
   if pgrep -x postgres >/dev/null; then echo "error: Postgres runs on the client"; exit 1; fi; echo idle'
serve_hp prep
step "$CLIENT" "$T-prep-point" \
  "BENCH_LABEL=$LABEL-check bench/.venv/bin/python bench/ann_bench.py --dataset \"\$DATASET\" $TQ_ARGS --set hnsw.scan_lock=off --set hnsw.rerank_limit=$RR --sweep 80 --clients 1 --num-queries \"\$NUM_QUERIES\" --duration 10 $REMOTE_DSN"
step "$SERVER" "$T-prep-release" "$HP_RELEASE"
say "prep done; ef 80 recall above (old graph: 0.9645). Measure with MEASURE=1 $0"
exit 0
fi

# ---- Measurement: huge pages, scan lock off ---------------------------------------
require_measurement_state
for n in "$SERVER" "$CLIENT"; do
  ssh_to "$n" "mkdir -p $DEST/$PD"
done
step "$CLIENT" "$T-m-client-idle" \
  'if pgrep -x ginger_bench >/dev/null; then echo "error: a ginger_bench is running"; exit 1; fi
   if pgrep -x postgres >/dev/null; then echo "error: Postgres runs on the client"; exit 1; fi; echo idle'
ssh_to "$SERVER" "if [ -f $STEPS/nic-$NIC.pid ] && kill -0 \$(cat $STEPS/nic-$NIC.pid) 2>/dev/null; then echo 'nic monitor running'; else nohup sh -c 'while :; do echo \"\$(date +%s) \$(cat /sys/class/net/$NIC/carrier 2>/dev/null) \$(cat /sys/class/net/$NIC/statistics/rx_crc_errors) \$(cat /sys/class/net/$NIC/statistics/rx_packets)\"; sleep 2; done' >> $STEPS/$T-nic.txt 2>&1 < /dev/null & echo \$! > $STEPS/nic-$NIC.pid; echo nic monitor started; fi"
for n in "$SERVER" "$CLIENT"; do
  ssh_to "$n" "if [ -f $STEPS/$T-cpu.pid ] && kill -0 \$(cat $STEPS/$T-cpu.pid) 2>/dev/null; then echo 'cpu sampler running'; else nohup sh -c 'while :; do echo \"\$(date +%s) \$(head -1 /proc/stat)\"; sleep 2; done' >> $STEPS/$T-cpu.txt 2>&1 < /dev/null & echo \$! > $STEPS/$T-cpu.pid; echo cpu sampler started; fi"
done

serve_hp m
NL="--set hnsw.scan_lock=off --set hnsw.rerank_limit=$RR"
bench_step "$CLIENT" "$T-m-c1" "$LABEL" "$TQ_ARGS $NL --sweep \"\$EF_SWEEP\" --clients 1"
bench_step "$CLIENT" "$T-m-c$CLIENTS" "$LABEL" "$TQ_ARGS $NL --sweep \"\$EF_SWEEP\" --clients $CLIENTS"
step "$SERVER" "$T-m-release" "$HP_RELEASE"

# ---- Results back ------------------------------------------------------------------
for n in "$SERVER" "$CLIENT"; do
  ssh_to "$n" "kill \$(cat $STEPS/$T-cpu.pid) 2>/dev/null; rm -f $STEPS/$T-cpu.pid; true"
done
ssh_to "$SERVER" "kill \$(cat $STEPS/nic-$NIC.pid) 2>/dev/null; rm -f $STEPS/nic-$NIC.pid; true"
LPD="$HERE/../../$PD"
mkdir -p "$LPD/sat" "$LPD/server-steps" "$LPD/client-steps"
rsync -az -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/$T-cpu.txt" "$LPD/server-cpu.txt"
rsync -az -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$CLIENT.$DOMAIN:$STEPS/$T-cpu.txt" "$LPD/client-cpu.txt"
rsync -az -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/$T-nic.txt" "$LPD/nic.txt"
rsync -az -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/" "$LPD/server-steps/"
rsync -az -e "ssh ${SSH_OPTS[*]}" "$REMOTE_USER@$CLIENT.$DOMAIN:$STEPS/" "$LPD/client-steps/"
ssh_to "$CLIENT" "grep -E '\"label\": \"$LABEL' $DEST/$JSONL" > "$LPD/results.jsonl"
python3 - "$LPD/results.jsonl" "$CLIENTS" > "$LPD/sat/results.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    if json.loads(line).get("clients") == int(sys.argv[2]):
        print(line, end="")
PY
cp "$LPD/server-cpu.txt" "$LPD/client-cpu.txt" "$LPD/nic.txt" "$LPD/sat/"
python3 "$HERE/saturation_report.py" "$LPD/sat" | tee "$LPD/saturation.md"
say "done; label $LABEL in $PD/results.jsonl"
