#!/bin/sh
# Every number in reports/review/phase1_gate2.md. Two processes, about 8 minutes:
#     sh reports/review/scripts/run_gate2.sh <second gate's runs folder> <first gate's runs folder> <folder for the rows>
# Reads the runs folders and never writes to them.
runs=$1 first=$2/phase1_online/20261225T015819_9d0941d rows=$3
cd "$(dirname "$0")/../../.." || exit 1
here=reports/review/scripts out=reports/review/logs
export PROCESSES=2 OPENBLAS_NUM_THREADS=1 BY_SEED=1
online=$runs/phase1b_online/20261225T032343_467f1a9 prior=$runs/phase1b_prior_map/20261225T033254_467f1a9
header() { echo "commit $(git rev-parse --short HEAD), src clean: $(git diff --quiet HEAD -- src && echo yes || echo no)"; }
uv run python $here/gate_rescore.py read "$online" "$rows/gate2_online.jsonl"
uv run python $here/gate_rescore.py read "$prior" "$rows/gate2_prior_map.jsonl"
{ header; uv run python $here/gate2_rules.py "$rows/gate2_online.jsonl" "$rows/gate2_prior_map.jsonl"
  uv run python $here/gate2_fix.py "$rows/gate2_online.jsonl"; } > $out/gate2_rules.txt 2>&1
{ header
  for h in online prior_map; do uv run python $here/gate_rescore.py table "$rows/gate2_$h.jsonl"; done
  uv run python $here/gate2_compare.py "$online/report.md" "$rows/gate2_online.jsonl"
  uv run python $here/gate2_compare.py "$prior/report.md" "$rows/gate2_prior_map.jsonl"; } > $out/gate2_tables.txt 2>&1
{ header
  uv run python $here/gate2_coverage.py "$online" alias40_novel30 mixture_null 1114
  uv run python $here/gate2_worst.py "$online" alias40_novel30 1114
  uv run python $here/gate2_coverage.py "$online" alias10_novel10 mixture_null 1109
  uv run python $here/gate2_worst.py "$online" alias10_novel10 1109; } > $out/gate2_coverage.txt 2>&1
{ header
  for c in alias10_novel10 alias40_novel30; do
      FRESH=1100 uv run python $here/gate_replay.py "$online" $c sure_step,sure,sure_true,sure_oracle,odometry
  done; } > $out/gate2_replay.txt 2>&1
{ header; echo "rule 6, on the first gate's seeds"
  for c in alias10_novel10 alias40_novel30; do uv run python $here/gate_replay.py "$first" $c gated_step,gated,gated_true; done; } > $out/gate2_rule6.txt 2>&1
{ header; uv run python $here/gate2_details.py "$online" "$rows/gate2_online.jsonl"; } > $out/gate2_details.txt 2>&1
