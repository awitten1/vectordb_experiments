#!/usr/bin/env bash
# Follows hn_g5b_tq4.sh (prep, then MEASURE=1) on the same c220g5 pair: the
# same one-layer PiPNN graph, imported as floats, then searched by
# pgvectorfast and by stock pgvector.
#
#   1. the float import in place of the tq4 index (PIPNN_DROP names it; the
#      graph file in /var/tmp is reused, so tq4 comes back in ~25 min with
#      hn_g5b_tq4.sh's build step)
#   2. pgvectorfast (pgvectorfast_ntq at b2fabd1, the library the tq4 arm used;
#      its float path is pipnn-graph-import's), huge pages, hnsw.scan_lock off,
#      full ef sweep at 1 and CLIENTS (default 90). Label g5b-pvf-pipnn-nolock.
#   3. stock pgvector 0.8.7 on the same index, huge pages, same sweeps. It has
#      no hnsw.scan_lock, so every search takes the lock. Label g5b-pgv-pipnn.
#   4. recall gate: stock and fast search the same graph, so recall must be
#      identical at every ef; saturation report; results into
#      bench/profiles/hn-g5b-float/.
#
#   caffeinate -i bench/cloudlab/hn_g5b_float.sh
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
CLIENTS="${CLIENTS:-90}"
T="hng5b-float-r$RUN"
LFAST=g5b-pvf-pipnn-nolock
LSTOCK=g5b-pgv-pipnn
DS=hackernews_minilm_384
JSONL="bench/results/$DS.jsonl"
PD=bench/profiles/hn-g5b-float
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
FLOAT_IDX='${PIPNN_TABLE}_hnsw_m${PIPNN_M}_ef_construction64'
TQ_IDX="${FLOAT_IDX}_tq4_ntq12"
# shellcheck disable=SC2016  # expanded on the node
PIP_ARGS='--index hnsw --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64'
NOPG='if pgrep -x postgres >/dev/null; then echo "error: a Postgres is running"; exit 1; fi'

require_measurement_state
# The tq4 measurement must be finished (it releases the huge pages and stops Postgres).
step_done "$SERVER" hng5b-tq4-r1-m-release ||
  { echo "error: hn_g5b_tq4.sh MEASURE=1 has not finished; run it first" >&2; exit 1; }

# ---- 1. Float import in place of tq4 -----------------------------------------------
step "$SERVER" "$T-build" \
  "$NOPG; FAST_SO=$NTQ_SO PIPNN_DROP=\"$TQ_IDX\" bench/run_experiment.sh build_pipnn && ./run_postgres.sh stop"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-build-summary" '
  grep -aE "dropping|reusing|imported graph|^Time:|GB" /mydata/steps/'"$T"'-build.log | tail -10; df -h /mydata'

# ---- samplers ------------------------------------------------------------------------
for n in "$SERVER" "$CLIENT"; do ssh_to "$n" "mkdir -p $DEST/$PD"; done
step "$CLIENT" "$T-client-idle" \
  'if pgrep -x ginger_bench >/dev/null; then echo "error: a ginger_bench is running"; exit 1; fi
   if pgrep -x postgres >/dev/null; then echo "error: Postgres runs on the client"; exit 1; fi; echo idle'
ssh_to "$SERVER" "if [ -f $STEPS/nic-$NIC.pid ] && kill -0 \$(cat $STEPS/nic-$NIC.pid) 2>/dev/null; then echo 'nic monitor running'; else nohup sh -c 'while :; do echo \"\$(date +%s) \$(cat /sys/class/net/$NIC/carrier 2>/dev/null) \$(cat /sys/class/net/$NIC/statistics/rx_crc_errors) \$(cat /sys/class/net/$NIC/statistics/rx_packets)\"; sleep 2; done' >> $STEPS/$T-nic.txt 2>&1 < /dev/null & echo \$! > $STEPS/nic-$NIC.pid; echo nic monitor started; fi"
for n in "$SERVER" "$CLIENT"; do
  ssh_to "$n" "if [ -f $STEPS/$T-cpu.pid ] && kill -0 \$(cat $STEPS/$T-cpu.pid) 2>/dev/null; then echo 'cpu sampler running'; else nohup sh -c 'while :; do echo \"\$(date +%s) \$(head -1 /proc/stat)\"; sleep 2; done' >> $STEPS/$T-cpu.txt 2>&1 < /dev/null & echo \$! > $STEPS/$T-cpu.pid; echo cpu sampler started; fi"
done

serve_hp() {  # serve_hp <name> <serve env> <arm>: huge pages, serve, check
  step "$SERVER" "$T-$1-reserve" "$HP_RESERVE"
  step "$SERVER" "$T-$1-serve" \
    "EXTRA_PG_OPTS='-c huge_pages=on' $2 SERVE_ARM=$3 SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
  # shellcheck disable=SC2016  # expanded on the node
  step "$SERVER" "$T-$1-check" 'HP_MIN_GB=90; '"$HP_CHECK"'
    q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
    b=$(q -c "SHOW block_size"); echo "block_size: $b"
    [ "$b" = 8192 ] || { echo "error: not an 8 KB cluster"; exit 1; }
    n=$(q -c "SELECT count(*) FROM pg_index WHERE indrelid = '"'"'$PIPNN_TABLE'"'"'::regclass")
    echo "indexes on $PIPNN_TABLE: $n"; [ "$n" = 1 ] || { echo "error: expected only the float index"; exit 1; }'
}

# ---- 2. pgvectorfast, scan lock off ---------------------------------------------------
serve_hp fast "FAST_SO=$NTQ_SO" fast
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-fast-lockcheck" '
  r=$(postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres -c "SET hnsw.scan_lock = off" -c "SHOW hnsw.scan_lock" | tail -1)
  echo "hnsw.scan_lock after SET off: $r"; [ "$r" = off ] || { echo "error: cannot turn hnsw.scan_lock off"; exit 1; }'
bench_step "$CLIENT" "$T-fast-c1" "$LFAST" "$PIP_ARGS --set hnsw.scan_lock=off --sweep \"\$EF_SWEEP\" --clients 1"
bench_step "$CLIENT" "$T-fast-c$CLIENTS" "$LFAST" "$PIP_ARGS --set hnsw.scan_lock=off --sweep \"\$EF_SWEEP\" --clients $CLIENTS"
step "$SERVER" "$T-fast-release" "$HP_RELEASE"

# ---- 3. Stock pgvector on the same index -----------------------------------------------
serve_hp stock '' stock
bench_step "$CLIENT" "$T-stock-c1" "$LSTOCK" "$PIP_ARGS --sweep \"\$EF_SWEEP\" --clients 1"
bench_step "$CLIENT" "$T-stock-c$CLIENTS" "$LSTOCK" "$PIP_ARGS --sweep \"\$EF_SWEEP\" --clients $CLIENTS"
step "$SERVER" "$T-stock-release" "$HP_RELEASE"

# ---- 4. Checks and results ---------------------------------------------------------------
step "$CLIENT" "$T-gate" \
  "bench/.venv/bin/python bench/cloudlab/recall_gate.py $LSTOCK $LFAST --tol 0 --results $JSONL"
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
ssh_to "$CLIENT" "grep -E '\"label\": \"($LFAST|$LSTOCK)\"' $DEST/$JSONL" > "$LPD/results.jsonl"
python3 - "$LPD/results.jsonl" "$CLIENTS" > "$LPD/sat/results.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    if json.loads(line).get("clients") == int(sys.argv[2]):
        print(line, end="")
PY
cp "$LPD/server-cpu.txt" "$LPD/client-cpu.txt" "$LPD/nic.txt" "$LPD/sat/"
python3 "$HERE/saturation_report.py" "$LPD/sat" | tee "$LPD/saturation.md"
say "done; labels $LFAST and $LSTOCK in $PD/results.jsonl"
