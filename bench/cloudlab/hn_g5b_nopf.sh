#!/usr/bin/env bash
# pgvectorfast on the float PiPNN index with hnsw.enable_prefetch = off: what
# the staged prefetching buys. Everything else as hn_g5b_float.sh's fast arm
# (pgvectorfast_ntq b2fabd1, huge pages, hnsw.scan_lock off, Calico active,
# calico.optimistic_reads at its default, on). With prefetch off the search
# skips the batched translation lookup and every software prefetch; each
# neighbour goes through HnswLoadFastCandSlow (one optimistic lookup, no pin);
# the distance is still the AVX/FMA kernel (chosen at compile time).
#
#   1. full ef sweep at 1 and CLIENTS (default 90) clients, label g5b-pvf-nopf;
#      recall gate against g5b-pvf-pipnn-nolock at tolerance 0 (prefetching
#      must not change what the search returns)
#   2. hn_g5b_prof.sh's profile at 1:80 90:10 90:80 90:640 (arm pvfnopf, label
#      g5bprof-pvfnopf) into bench/profiles/hn-g5b-prof-nopf/, exported there
#
# Needs the float index in place (hn_g5b_prof.sh leaves it). Steps are detached
# and resumable (lib.sh); bump RUN to redo them. Don't edit while it runs.
#
#   caffeinate -i bench/cloudlab/hn_g5b_nopf.sh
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
T="hng5b-nopf-r$RUN"
LABEL=g5b-pvf-nopf
REF=g5b-pvf-pipnn-nolock
L=g5bprof
ARM=pvfnopf
PD=hn-g5b-prof-nopf
OUT="bench/profiles/$PD"
DS=hackernews_minilm_384
JSONL="bench/results/$DS.jsonl"
CG_FILE="$STEPS/hng5b-prof-r1-callgraph"
NTQ_SO="$DEST/pgvectorfast_ntq/vectorfast.so"
# shellcheck disable=SC2016  # expanded on the node
PIP_ARGS='--index hnsw --table $PIPNN_TABLE --m $PIPNN_M --ef-construction 64'
SETS="--set hnsw.scan_lock=off --set hnsw.enable_prefetch=off"
CONFIGS="1:80 90:10 90:80 90:640"
CLIENT_S=170

require_measurement_state
step_done "$SERVER" hng5b-prof-r1-export ||
  { echo "error: hn_g5b_prof.sh has not finished; it leaves the float index this driver uses" >&2; exit 1; }

# perf settings do not survive a reboot; reapply (idempotent) and check the call-graph mode
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-perf-enable" '
  sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 kernel.nmi_watchdog=0
  echo "call graphs: $(cat '"$CG_FILE"')"; mkdir -p '"$OUT"

# ---- serve float pgvectorfast on huge pages -------------------------------------------
step "$SERVER" "$T-reserve" "$HP_RESERVE"
step "$SERVER" "$T-serve" \
  "EXTRA_PG_OPTS='-c huge_pages=on' FAST_SO=$NTQ_SO SERVE_ARM=fast SERVE_TABLE=\$PIPNN_TABLE LISTEN_IP=$SERVER_IP CLIENT_NET=$CLIENT_NET bench/run_experiment.sh serve"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-check" 'HP_MIN_GB=90; '"$HP_CHECK"'
  q() { postgres/install/bin/psql -X -At -p $PGPORT -U postgres -d postgres "$@"; }
  b=$(q -c "SHOW block_size"); echo "block_size: $b"; [ "$b" = 8192 ] || { echo "error: not an 8 KB cluster"; exit 1; }
  i=$(q -c "SELECT string_agg(indexrelid::regclass::text, '"','"') FROM pg_index WHERE indrelid = '"'"'$PIPNN_TABLE'"'"'::regclass")
  echo "indexes on $PIPNN_TABLE: $i"
  case "$i" in *,*|"") echo "error: expected exactly one index"; exit 1;; esac
  [[ "$i" =~ _ef_construction64$ ]] || { echo "error: not the float index"; exit 1; }
  r=$(q -q -c "SET hnsw.enable_prefetch = off" -c "SET hnsw.scan_lock = off" -c "SHOW hnsw.enable_prefetch" -c "SHOW hnsw.scan_lock" -c "SHOW calico.optimistic_reads" | paste -sd" ")
  echo "after SET: enable_prefetch scan_lock optimistic_reads = $r"
  [ "$r" = "off off on" ] || { echo "error: settings not as expected"; exit 1; }'

# ---- 1. sweeps -----------------------------------------------------------------------------
bench_step "$CLIENT" "$T-c1" "$LABEL" "$PIP_ARGS $SETS --sweep \"\$EF_SWEEP\" --clients 1"
bench_step "$CLIENT" "$T-c$CLIENTS" "$LABEL" "$PIP_ARGS $SETS --sweep \"\$EF_SWEEP\" --clients $CLIENTS"

# ---- 2. profiles ---------------------------------------------------------------------------
for cfg in $CONFIGS; do
  c="${cfg%%:*}" ef="${cfg##*:}" name="$ARM-c$c-ef$ef"
  if step_done "$CLIENT" "$T-client-$name" && step_done "$SERVER" "$T-perf-$name" && step_done "$SERVER" "$T-wait-$name"; then
    say "$name: already done, skipping"; continue
  fi
  start_step "$CLIENT" "$T-client-$name" \
    "BENCH_LABEL=$L-$ARM bench/.venv/bin/python bench/ann_bench.py --dataset \"\$DATASET\" $PIP_ARGS $SETS --sweep $ef --clients $c --num-queries \"\$NUM_QUERIES\" --duration $CLIENT_S $REMOTE_DSN"
  start_step "$SERVER" "$T-perf-$name" \
    "PRECISE=1 CALLGRAPH=\$(cat $CG_FILE) PROFILE_DIR=$PD bench/cloudlab/perf_window.sh $name 30 20"
  start_step "$SERVER" "$T-wait-$name" \
    "NIC=$NIC PGWAIT=1 PROFILE_DIR=$PD bench/cloudlab/net_diag.sh $name 30 20"
  wait_step "$SERVER" "$T-wait-$name"
  wait_step "$SERVER" "$T-perf-$name"
  wait_step "$CLIENT" "$T-client-$name"
done
step "$SERVER" "$T-release" "$HP_RELEASE"

# ---- 3. checks, exports, results -------------------------------------------------------------
step "$CLIENT" "$T-gate" \
  "bench/.venv/bin/python bench/cloudlab/recall_gate.py $LABEL $REF --tol 0 --results $JSONL"
# shellcheck disable=SC2016  # expanded on the node
step "$SERVER" "$T-export" 'bench/cloudlab/perf_export.sh '"$OUT"' && bench/cloudlab/perf_hotlines.sh '"$OUT"' &&
  cd '"$OUT"' && for f in *.perf.data; do n=${f%.perf.data}; timeout 900 perf report -i $f --stdio --no-children --sort comm,dso,sym -g none --percent-limit 0.01 > $n.flat.txt 2>$n.flat.log; echo "$n flat $? $(wc -l < $n.flat.txt)"; done'
LPD="$HERE/../profiles/$PD"
mkdir -p "$LPD/server-steps"
ssh_to "$CLIENT" "grep -E '\"label\": \"($LABEL|$L-$ARM)\"' $DEST/$JSONL" > "$LPD/client-results.jsonl"
rsync -az --exclude '*.data' --exclude '*.data.old' --exclude '*.pdata' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$DEST/$OUT/" "$LPD/"
rsync -az --include "$T-*" --exclude '*' -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_USER@$SERVER.$DOMAIN:$STEPS/" "$LPD/server-steps/"
ssh_to "$CLIENT" "cat $STEPS/$T-gate.log" > "$LPD/gate.txt"
say "done; label $LABEL (sweeps) and $L-$ARM (profiles) in $PD/client-results.jsonl"
