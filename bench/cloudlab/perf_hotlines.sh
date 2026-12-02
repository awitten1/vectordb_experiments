#!/usr/bin/env bash
# Source-line attribution of perf_window.sh's PRECISE=1 recordings.
#
#   bench/cloudlab/perf_hotlines.sh <profiles dir>
#
# For each <name>.precise.pdata (PEBS cycles:pp and, where recorded,
# mem_load_retired.l3_miss:pp; system-wide, no call stacks), writes:
#   <name>.precise.syms.txt   samples in postgres processes by dso and symbol
#   <name>.precise.lines.txt  the same by dso, symbol and source line (for
#                             inlined code, the innermost inlined line), so time
#                             inside one big inlined search loop splits by line
# Each file has one section per event. Needs the profiled binaries in place and
# built with debug info (Postgres's meson default; PGXS inherits its -g).
set -uo pipefail
DIR="${1:?profiles dir}"
for f in "$DIR"/*.precise.pdata; do
  [ -e "$f" ] || continue
  base="${f%.precise.pdata}"
  if [ -s "$base.precise.lines.txt" ]; then echo "== $f: done before"; continue; fi
  echo "== $f ($(du -h "$f" | cut -f1))"
  timeout 1800 perf report -i "$f" --stdio --no-children --comm postgres --sort dso,sym \
    -g none -n --percent-limit 0.1 > "$base.precise.syms.txt" 2>/dev/null
  timeout 3600 perf report -i "$f" --stdio --no-children --comm postgres --sort dso,sym,srcline \
    -g none -n --percent-limit 0.1 > "$base.precise.lines.txt" 2>/dev/null
  wc -l "$base.precise.syms.txt" "$base.precise.lines.txt" | sed 's/^/    /'
done
echo "== done"
