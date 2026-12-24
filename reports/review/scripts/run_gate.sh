#!/bin/sh
# Every number in reports/review/phase1_gate.md. Three processes, about 12 minutes:
#     sh reports/review/scripts/run_gate.sh <arena runs folder> <folder for the rows>
# Reads the runs folder and never writes to it.
runs=$1 rows=$2
cd "$(dirname "$0")/../../.." || exit 1
here=reports/review/scripts out=reports/review/logs stamp=20261225T015819_9d0941d
export PROCESSES=3
header() { echo "commit $(git rev-parse --short HEAD), src clean: $(git diff --quiet HEAD -- src && echo yes || echo no)"; }
online=$runs/phase1_online/$stamp
for half in prior_map online; do
    uv run python $here/gate_rescore.py read "$runs/phase1_$half/$stamp" "$rows/gate_$half.jsonl"
    { header
      uv run python $here/gate_configs.py "$rows/gate_$half.jsonl" "$runs/phase1_$half/$stamp"
      uv run python $here/gate_rescore.py table "$rows/gate_$half.jsonl"
      uv run python $here/gate_compare.py "$runs/gate_$half.log" "$rows/gate_$half.jsonl"
      uv run python $here/gate_order.py "$rows/gate_$half.jsonl"; } > $out/gate_$half.txt 2>&1
done
{ header; uv run python $here/gate_honesty.py "$online"; } > $out/gate_honesty.txt 2>&1
{ header; uv run python $here/gate_collapse.py "$online"; } > $out/gate_collapse.txt 2>&1
all=same,oracle,sure,thin,no_pump,no_heading,only_ci,sure_pump,none,none_sure
for c in alias40_novel30 alias10_novel10; do
    { header; uv run python $here/gate_replay.py "$online" $c $all; } > $out/gate_replay_$c.txt 2>&1
    { header; echo "fresh seeds 4100-4119"
      FRESH=4100 uv run python $here/gate_replay.py "$online" $c same,oracle,sure,thin; } > $out/gate_fresh_$c.txt 2>&1
done
for c in alias01_novel00 alias04_novel10; do
    { header; uv run python $here/gate_replay.py "$online" $c same,sure,oracle; } > $out/gate_replay_$c.txt 2>&1
done
{ header
  for c in alias01_novel00 alias04_novel10 alias40_novel30; do uv run python $here/gate_replay.py "$online" $c step; done
  uv run python $here/gate_replay.py "$online" alias10_novel10 step,nudge; } > $out/gate_steps.txt 2>&1
