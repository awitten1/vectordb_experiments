#!/usr/bin/env bash
# Stock pgvector on a halfvec index of the same one-layer PiPNN graph: what
# halving the bytes per stored vector buys pgvector without any of
# pgvectorfast's changes. Same node pair, 8 KB pages, huge pages and settings
# as hn_g5b_float.sh's stock arm (g5b-pgv-pipnn, pgvector 0.8.7, which always
# takes the scan lock).
#
#   1. import the PiPNN graph file again (pgvectorfast_ntq b2fabd1's
#      hnsw.build_graph_file, PIPNN_HALFVEC=384) as the expression index
#      (embedding::halfvec(384)) halfvec_l2_ops, next to the float index; the
#      float index stays, and is left out of the buffer pool (PREWARM_SKIP):
#      heap 42 GB + float 52 GB + halfvec would not fit in 112 GB
#   2. stock pgvector serving it on huge pages: full ef sweep at 1 and CLIENTS
#      (default 90) clients, label g5b-pgv-halfvec; ann_bench --index
#      hnsw_halfvec sends ORDER BY embedding::halfvec(384) <-> $1::halfvec(384),
#      and check_plan makes sure every point uses the halfvec index
#   3. hn_g5b_prof.sh's profile at 1:80 90:10 90:80 90:640 (arm pgvhv, label
#      g5bprof-pgvhv) into bench/profiles/hn-g5b-prof-halfvec/
#   4. recall check against the float stock arm on the same graph (the stored
#      vectors are rounded to float16, so recall may move slightly; a broken
#      import would not be close), exports, results
#
# Steps are detached and resumable (lib.sh); bump RUN to redo them. Don't edit
# while it runs.
#
#   caffeinate -i bench/cloudlab/hn_g5b_halfvec.sh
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
T="hng5b-hv-r$RUN"
LABEL=g5b-pgv-halfvec
REF=g5b-pgv-pipnn
L=g5bprof
ARM=pgvhv
PD=hn-g5b-prof-halfvec
OUT="bench/profiles/$PD"
DS=hackernews_minilm_384
DIM=384
JSONL="bench/results/$DS.jsonl"
CG_FILE="$STEPS/hng5b-prof-r1-callgraph"
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
# shellcheck disable=SC2016  # expanded on the node
FLOAT_IDX='${PIPNN_TABLE}_hnsw_m${PIPNN_M}_ef_construction64'
# shellcheck disable=SC2016  # expanded on the node
HV_IDX='${PIPNN_TABLE}_hnsw_halfvec_m${PIPNN_M}_ef_construction64'
# shellcheck disable=SC2016  # expanded on the node
HV_ARGS='--index hnsw_halfvec --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64'
NOPG='if pgrep -x postgres >/dev/null; then echo "error: a Postgres is running"; exit 1; fi'
CONFIGS="1:80 90:10 90:80 90:640"
CLIENT_S=170

require_measurement_state
step_done "$SERVER" hng5b-nopf-r1-export ||
  { echo "error: hn_g5b_nopf.sh has not finished" >&2; exit 1; }

# run_experiment.sh gained PIPNN_HALFVEC and PREWARM_SKIP; the server's copy
# must be the committed one before it is replaced.
want="$(git -C "$HERE/../.." show HEAD:bench/run_experiment.sh | shasum -a 256 | cut -d' ' -f1)"
have="$(ssh_to "$SERVER" "sha256sum < $DEST/bench/run_experiment.sh | cut -d' ' -f1")"
new="$(shasum -a 256 < "$HERE/../run_experiment.sh" | cut -d' ' -f1)"
if [ "$have" != "$new" ]; then
  [ "$have" = "$want" ] ||
    { echo "error: the server's run_experiment.sh is neither HEAD's nor this one; look before replacing it" >&2; exit 1; }
  ( cd "$HERE/../.." && rsync -azR -e "ssh ${SSH_OPTS[*]}" bench/run_experiment.sh "$REMOTE_USER@$SERVER.$DOMAIN:$DEST/" )
  echo "run_experiment.sh updated on $SERVER"
fi

# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-perf-enable" '
  sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 kernel.nmi_watchdog=0
  echo "call graphs: $(cat '"$CG_FILE"')"; mkdir -p '"$OUT"

# ---- 1. halfvec import next to the float index ----------------------------------------------
step "$SERVER" "$T-build" \
  "$NOPG; FAST_SO=$NTQ_SO PIPNN_HALFVEC=$DIM bench/run_experiment.sh build_pipnn && ./run_postgres.sh stop"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-build-summary" '
  grep -aE "reusing|CREATE INDEX|imported graph|^Time:|GB" '"$STEPS/$T"'-build.log | tail -10; df -h /mydata'

# ---- 2. stock pgvector on halfvec, huge pages -------------------------------------------------
step "$SERVER" "$T-reserve" "$HP_RESERVE"
step "$SERVER" "$T-serve" \
  "EXTRA_PG_OPTS='-c huge_pages=on' PREWARM_SKIP=$FLOAT_IDX SERVE_ARM=stock SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-check" 'hv='"$HV_IDX"'; HP_MIN_GB=90; '"$HP_CHECK"'
  q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
  b=$(q -c "SHOW block_size"); echo "block_size: $b"; [ "$b" = 8192 ] || { echo "error: not an 8 KB cluster"; exit 1; }
  lib=$(postgres/install/bin/pg_config --pkglibdir)/vector.so
  if nm -D "$lib" | grep -q calico_; then echo "error: $lib is not stock pgvector"; exit 1; fi
  echo "extension: $(q -c "SELECT extversion FROM pg_extension WHERE extname = '"'"'vector'"'"'")"
  q -c "SELECT c.relname || '"' '"' || pg_size_pretty(pg_relation_size(c.oid)) || '"' valid='"' || i.indisvalid || '"' cached='"' ||
               round(100.0 * (SELECT count(*) FROM pg_buffercache b WHERE b.relfilenode = pg_relation_filenode(c.oid)) /
                     greatest(pg_relation_size(c.oid) / 8192, 1), 1) || '"'%'"'
        FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE i.indrelid = '"'"'$PIPNN_TABLE'"'"'::regclass ORDER BY 1"
  [ "$(q -c "SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass('"'"'$hv'"'"')")" = t ] ||
    { echo "error: no valid $hv"; exit 1; }'

bench_step "$CLIENT" "$T-c1" "$LABEL" "$HV_ARGS --sweep \"\$EF_SWEEP\" --clients 1"
bench_step "$CLIENT" "$T-c$CLIENTS" "$LABEL" "$HV_ARGS --sweep \"\$EF_SWEEP\" --clients $CLIENTS"

# ---- 3. profiles ---------------------------------------------------------------------------
for cfg in $CONFIGS; do
  c="${cfg%%:*}" ef="${cfg##*:}" name="$ARM-c$c-ef$ef"
  if step_done "$CLIENT" "$T-client-$name" && step_done "$SERVER" "$T-perf-$name" && step_done "$SERVER" "$T-wait-$name"; then
    say "$name: already done, skipping"; continue
  fi
  start_step "$CLIENT" "$T-client-$name" \
    "BENCH_LABEL=$L-$ARM bench/.venv/bin/python bench/ann_bench.py --dataset \"\$DATASET\" $HV_ARGS --sweep $ef --clients $c --num-queries \"\$NUM_QUERIES\" --duration $CLIENT_S $REMOTE_DSN"
  start_step "$SERVER" "$T-perf-$name" \
    "PRECISE=1 CALLGRAPH=\$(cat $CG_FILE) PROFILE_DIR=$PD bench/cloudlab/perf_window.sh $name 30 20"
  start_step "$SERVER" "$T-wait-$name" \
    "NIC=$NIC PGWAIT=1 PROFILE_DIR=$PD bench/cloudlab/net_diag.sh $name 30 20"
  wait_step "$SERVER" "$T-wait-$name"
  wait_step "$SERVER" "$T-perf-$name"
  wait_step "$CLIENT" "$T-client-$name"
done
step "$SERVER" "$T-release" "$HP_RELEASE"

# ---- 4. checks, exports, results -------------------------------------------------------------
LPD="$HERE/../profiles/$PD"
mkdir -p "$LPD/server-steps"
ssh_to "$CLIENT" "grep -E '\"label\": \"($LABEL|$L-$ARM)\"' $DEST/$JSONL" > "$LPD/client-results.jsonl"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-export" 'bench/cloudlab/perf_export.sh '"$OUT"' && bench/cloudlab/perf_hotlines.sh '"$OUT"' &&
  cd '"$OUT"' && for f in *.perf.data; do n=${f%.perf.data}; timeout 900 perf report -i $f --stdio --no-children --sort comm,dso,sym -g none --percent-limit 0.01 > $n.flat.txt 2>$n.flat.log; echo "$n flat $? $(wc -l < $n.flat.txt)"; done'
rsync -az --exclude '*.data' --exclude '*.data.old' --exclude '*.pdata' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$DEST/$OUT/" "$LPD/"
rsync -az --include "$T-*" --exclude '*' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/" "$LPD/server-steps/"
# Last, so a recall surprise still leaves every result on the workstation.
step "$CLIENT" "$T-recall" \
  "bench/.venv/bin/python bench/cloudlab/recall_gate.py $LABEL $REF --tol 0.01 --results $JSONL"
ssh_to "$CLIENT" "cat $STEPS/$T-recall.log" > "$LPD/recall.txt"
say "done; label $LABEL (sweeps) and $L-$ARM (profiles) in $PD/client-results.jsonl"
