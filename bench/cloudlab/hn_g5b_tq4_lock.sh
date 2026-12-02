#!/usr/bin/env bash
# The lock-on control for hn_g5b_tq4.sh's tq4 arm: the same index, library and
# settings (huge pages, rerank capped at RR=100, rerank kernel auto), but with
# hnsw.scan_lock on (the default), at 1 and CLIENTS (default 90) clients.
#
#   1. tq4 back in place of the float index hn_g5b_float.sh left (PIPNN_DROP
#      names it; the float import comes back from the same graph file in ~6 min)
#   2. serve on huge pages; sweeps with hnsw.scan_lock = on. Label
#      g5b-tq4-lock-rr$RR
#   3. recall gate against g5b-tq4-nolock-rr$RR at tolerance 0: the index is
#      re-imported from the same graph file, so it must search identically;
#      saturation report; results into bench/profiles/hn-g5b-tq4-lock/
#
#   caffeinate -i bench/cloudlab/hn_g5b_tq4_lock.sh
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
RR="${RR:-100}"
T="hng5b-tq4lock-r$RUN"
LABEL="g5b-tq4-lock-rr$RR"
REF="g5b-tq4-nolock-rr$RR"
DS=hackernews_minilm_384
JSONL="bench/results/$DS.jsonl"
PD=bench/profiles/hn-g5b-tq4-lock
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
FLOAT_IDX='${PIPNN_TABLE}_hnsw_m${PIPNN_M}_ef_construction64'
# shellcheck disable=SC2016  # expanded on the node
TQ_ARGS='--index hnsw --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64 --quantizer tq4 --rerank ntq12'
NOPG='if pgrep -x postgres >/dev/null; then echo "error: a Postgres is running"; exit 1; fi'

require_measurement_state
step_done "$CLIENT" hng5b-float-r1-gate ||
  { echo "error: hn_g5b_float.sh has not finished; this driver replaces its float index" >&2; exit 1; }

# ---- 1. tq4 in place of the float index -----------------------------------------------
step "$SERVER" "$T-build" \
  "$NOPG; FAST_SO=$NTQ_SO PIPNN_QUANTIZER=tq4 PIPNN_DROP=\"$FLOAT_IDX\" bench/run_experiment.sh build_pipnn && ./run_postgres.sh stop"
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

# ---- 2. Serve tq4 on huge pages, scan lock on ----------------------------------------------
step "$SERVER" "$T-reserve" "$HP_RESERVE"
step "$SERVER" "$T-serve" \
  "EXTRA_PG_OPTS='-c huge_pages=on' FAST_SO=$NTQ_SO SERVE_ARM=fast SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-check" 'HP_MIN_GB=50; '"$HP_CHECK"'
  q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
  b=$(q -c "SHOW block_size"); echo "block_size: $b"
  [ "$b" = 8192 ] || { echo "error: not an 8 KB cluster"; exit 1; }
  r=$(q -c "SHOW hnsw.scan_lock"); echo "hnsw.scan_lock default: $r"
  [ "$r" = on ] || { echo "error: hnsw.scan_lock is not on by default"; exit 1; }
  r=$(q -c "SHOW hnsw.rerank_kernel"); echo "hnsw.rerank_kernel: $r"
  [ "$r" = auto ] || { echo "error: the served library has no hnsw.rerank_kernel"; exit 1; }
  n=$(q -c "SELECT count(*) FROM pg_index WHERE indrelid = '"'"'$PIPNN_TABLE'"'"'::regclass")
  echo "indexes on $PIPNN_TABLE: $n"; [ "$n" = 1 ] || { echo "error: expected only the tq4 index"; exit 1; }'
LK="--set hnsw.scan_lock=on --set hnsw.rerank_limit=$RR"
bench_step "$CLIENT" "$T-c1" "$LABEL" "$TQ_ARGS $LK --sweep \"\$EF_SWEEP\" --clients 1"
bench_step "$CLIENT" "$T-c$CLIENTS" "$LABEL" "$TQ_ARGS $LK --sweep \"\$EF_SWEEP\" --clients $CLIENTS"
step "$SERVER" "$T-release" "$HP_RELEASE"

# ---- 3. Checks and results ---------------------------------------------------------------
step "$CLIENT" "$T-gate" \
  "bench/.venv/bin/python bench/cloudlab/recall_gate.py $LABEL $REF --tol 0 --results $JSONL"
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
ssh_to "$CLIENT" "grep -E '\"label\": \"$LABEL\"' $DEST/$JSONL" > "$LPD/results.jsonl"
python3 - "$LPD/results.jsonl" "$CLIENTS" > "$LPD/sat/results.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    if json.loads(line).get("clients") == int(sys.argv[2]):
        print(line, end="")
PY
cp "$LPD/server-cpu.txt" "$LPD/client-cpu.txt" "$LPD/nic.txt" "$LPD/sat/"
python3 "$HERE/saturation_report.py" "$LPD/sat" | tee "$LPD/saturation.md"
say "done; label $LABEL in $PD/results.jsonl"
