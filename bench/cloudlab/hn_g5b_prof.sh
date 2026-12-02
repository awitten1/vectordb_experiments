#!/usr/bin/env bash
# Profiles of the four Postgres arms on the c220g5 pair (110919/110917), the
# arms hn_g5b_tq4.sh, hn_g5b_tq4_lock.sh and hn_g5b_float.sh measured:
#
#   tq4off  pgvectorfast_ntq b2fabd1, tq4 index, rerank_limit 100, scan lock off
#   tq4on   the same, scan lock on
#   pvf     the same library on the float import of the same graph, lock off
#   pgv     stock pgvector 0.8.7 on the float index (always takes the lock)
#
# Each at 90 clients and ef 10, 80, 640 (low, mid, high recall), and at 1 client
# and ef 80. Per configuration the client holds one ef_search for 170 s; on the
# server, after 30 s of warm-up:
#   perf_window.sh (PRECISE=1): five 20 s windows: core counters + DRAM traffic,
#     Top-Down, LBR call graphs (499 Hz), TLB walks, precise cycles and
#     L3-missing loads for source-line attribution
#   net_diag.sh (PGWAIT=1), over the first window: per-CPU /proc/stat, softirqs,
#     and what every client backend is doing (state, wait event) at 10 Hz
# Then perf_export.sh (folded stacks for flame graphs) and perf_hotlines.sh
# (source lines) on the server; everything but the raw perf data comes back to
# bench/profiles/hn-g5b-prof/.
#
# Order: the tq4 index is in place (hn_g5b_tq4_lock.sh left it), so tq4off and
# tq4on first, in one server session; then the float import in place of tq4
# (PIPNN_DROP names it; ~6 min from the kept graph file), pvf, pgv.
#
#   caffeinate -i bench/cloudlab/hn_g5b_prof.sh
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
T="hng5b-prof-r$RUN"
L=g5bprof
PD=hn-g5b-prof
OUT="bench/profiles/$PD"
DS=hackernews_minilm_384
JSONL="bench/results/$DS.jsonl"
CG_FILE="$STEPS/$T-callgraph"
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
FLOAT_IDX='${PIPNN_TABLE}_hnsw_m${PIPNN_M}_ef_construction64'
TQ_IDX="${FLOAT_IDX}_tq4_ntq12"
# shellcheck disable=SC2016  # expanded on the node
PIP_ARGS='--index hnsw --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64'
TQ_ARGS="$PIP_ARGS --quantizer tq4 --rerank ntq12 --set hnsw.rerank_limit=100"
NOPG='if pgrep -x postgres >/dev/null; then echo "error: a Postgres is running"; exit 1; fi'
CONFIGS="1:80 90:10 90:80 90:640"   # clients:ef
CLIENT_S=170                        # covers 30 s warm-up + five 20 s windows, with margin

for n in "$SERVER" "$CLIENT"; do
  ( cd "$HERE/../.." && rsync -azR -e "ssh ${SSH_OPTS[*]}" \
      bench/cloudlab/perf_window.sh bench/cloudlab/net_diag.sh bench/cloudlab/perf_export.sh \
      bench/cloudlab/perf_hotlines.sh "$REMOTE_USER@$n.$DOMAIN:$DEST/" )
done

require_measurement_state
step_done "$SERVER" hng5b-tq4lock-r1-release ||
  { echo "error: hn_g5b_tq4_lock.sh has not finished; it leaves the tq4 index this driver starts with" >&2; exit 1; }

# perf for the running kernel; system-wide and uncore events; LBR call stacks if
# the CPU offers them; are the profiled binaries built with debug info?
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-perf-enable" '
  perf --version >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q linux-tools-common linux-tools-$(uname -r)
  perf --version
  sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 kernel.nmi_watchdog=0
  if perf record -a --call-graph lbr -o /mydata/lbr-test.data -- sleep 1 >/dev/null 2>&1; then
    echo lbr > '"$CG_FILE"'; else echo fp > '"$CG_FILE"'; fi; rm -f /mydata/lbr-test.data
  echo "call graphs: $(cat '"$CG_FILE"')"
  perf record -a -e cycles:pp -e mem_load_retired.l3_miss:pp -o /mydata/pebs-test.data -- sleep 1 >/dev/null 2>&1 &&
    echo "precise cycles + L3-miss loads: yes" || echo "precise cycles + L3-miss loads: NO (perf_window falls back)"
  rm -f /mydata/pebs-test.data
  for b in '"$NTQ_SO"' postgres/install/lib/vector.so postgres/install/bin/postgres; do
    printf "%s: " "$b"; readelf -S "$b" | grep -q "\.debug_line" && echo "debug info" || echo "NO debug info"
  done
  ls /sys/bus/event_source/devices | grep -c uncore_imc | sed "s/^/IMC PMUs: /"
  mkdir -p '"$OUT"'; df -h /mydata'

# serve_hp <session> <serve env> <arm> <expected index pattern> <min GB>
serve_hp() {
  step "$SERVER" "$T-$1-reserve" "$HP_RESERVE"
  step "$SERVER" "$T-$1-serve" \
    "EXTRA_PG_OPTS='-c huge_pages=on' $2 SERVE_ARM=$3 SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
  # shellcheck disable=SC2016  # expanded on the node
  step "$SERVER" "$T-$1-check" 'HP_MIN_GB='"$5"'; '"$HP_CHECK"'
    q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
    b=$(q -c "SHOW block_size"); echo "block_size: $b"; [ "$b" = 8192 ] || { echo "error: not an 8 KB cluster"; exit 1; }
    i=$(q -c "SELECT string_agg(indexrelid::regclass::text, '"','"') FROM pg_index WHERE indrelid = '"'"'$PIPNN_TABLE'"'"'::regclass")
    echo "indexes on $PIPNN_TABLE: $i"
    case "$i" in *,*|"") echo "error: expected exactly one index"; exit 1;; esac
    [[ "$i" =~ '"$4"' ]] || { echo "error: not the expected index"; exit 1; }'
}

# profile <arm> <ann_bench args>: every configuration in CONFIGS
profile() {
  local arm="$1" args="$2" cfg c ef name
  for cfg in $CONFIGS; do
    c="${cfg%%:*}" ef="${cfg##*:}" name="$arm-c$c-ef$ef"
    if step_done "$CLIENT" "$T-client-$name" && step_done "$SERVER" "$T-perf-$name" && step_done "$SERVER" "$T-wait-$name"; then
      say "$name: already done, skipping"; continue
    fi
    start_step "$CLIENT" "$T-client-$name" \
      "BENCH_LABEL=$L-$arm bench/.venv/bin/python bench/ann_bench.py --dataset \"\$DATASET\" $args --sweep $ef --clients $c --num-queries \"\$NUM_QUERIES\" --duration $CLIENT_S $REMOTE_DSN"
    start_step "$SERVER" "$T-perf-$name" \
      "PRECISE=1 CALLGRAPH=\$(cat $CG_FILE) PROFILE_DIR=$PD bench/cloudlab/perf_window.sh $name 30 20"
    start_step "$SERVER" "$T-wait-$name" \
      "NIC=$NIC PGWAIT=1 PROFILE_DIR=$PD bench/cloudlab/net_diag.sh $name 30 20"
    wait_step "$SERVER" "$T-wait-$name"
    wait_step "$SERVER" "$T-perf-$name"
    wait_step "$CLIENT" "$T-client-$name"
  done
}

# ---- tq4: scan lock off, then on, one server session ----------------------------------
serve_hp tq4 "FAST_SO=$NTQ_SO" fast "_tq4_ntq12\$" 50
profile tq4off "$TQ_ARGS --set hnsw.scan_lock=off"
profile tq4on "$TQ_ARGS --set hnsw.scan_lock=on"
step "$SERVER" "$T-tq4-release" "$HP_RELEASE"

# ---- float import in place of tq4 ---------------------------------------------------------
step "$SERVER" "$T-float-build" \
  "$NOPG; FAST_SO=$NTQ_SO PIPNN_DROP=\"$TQ_IDX\" bench/run_experiment.sh build_pipnn && ./run_postgres.sh stop"

# ---- pgvectorfast on floats, scan lock off ---------------------------------------------
serve_hp pvf "FAST_SO=$NTQ_SO" fast "_ef_construction64\$" 90
profile pvf "$PIP_ARGS --set hnsw.scan_lock=off"
step "$SERVER" "$T-pvf-release" "$HP_RELEASE"

# ---- stock pgvector on the same float index ----------------------------------------------
serve_hp pgv '' stock "_ef_construction64\$" 90
profile pgv "$PIP_ARGS"
step "$SERVER" "$T-pgv-release" "$HP_RELEASE"

# ---- exports, then back to the workstation ----------------------------------------------
step "$SERVER" "$T-export" "bench/cloudlab/perf_export.sh $OUT && bench/cloudlab/perf_hotlines.sh $OUT"
ssh_to "$CLIENT" "grep -F '\"label\": \"$L-' $DEST/$JSONL" > "$HERE/../profiles/$PD-client-results.jsonl"
LPD="$HERE/../profiles/$PD"
mkdir -p "$LPD/server-steps"
mv "$HERE/../profiles/$PD-client-results.jsonl" "$LPD/client-results.jsonl"
rsync -az --exclude '*.data' --exclude '*.pdata' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$DEST/$OUT/" "$LPD/"
rsync -az --include "$T-*" --exclude '*' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/" "$LPD/server-steps/"
say "done; profiles in bench/profiles/$PD (raw perf data stays on $SERVER)"
