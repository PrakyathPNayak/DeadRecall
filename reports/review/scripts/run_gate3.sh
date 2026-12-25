#!/bin/sh
# Every number in reports/review/phase1_gate3.md. Three processes, about 30 minutes:
#     sh reports/review/scripts/run_gate3.sh <phase1 worktree's runs folder> <first gate's runs folder> <folder for the rows> <F2's development rows, f2.jsonl>
# Reads the runs folders and never writes to them.
runs=$1 first=$2 rows=$3
cd "$(dirname "$0")/../../.." || exit 1
here=reports/review/scripts out=reports/review/logs
export PROCESSES=3 OPENBLAS_NUM_THREADS=1
g1=20261225T015819_9d0941d
online=$runs/phase1c_online/20261225T043705_dee438d prior=$runs/phase1c_prior_map/20261225T044435_dee438d
header() { echo "commit $(git rev-parse --short HEAD), src clean: $(git diff --quiet HEAD -- src && echo yes || echo no)"; }
f2() { uv run python $here/gate3_f2.py "$@"; }
uv run python $here/gate_rescore.py read "$online" "$rows/gate3_online.jsonl"
uv run python $here/gate_rescore.py read "$prior" "$rows/gate3_prior_map.jsonl"
{ header
  uv run python $here/gate3_rules.py "$rows/gate3_online.jsonl" "$rows/gate3_prior_map.jsonl" "$online/report.md" "$prior/report.md"
  for h in online prior_map; do uv run python $here/gate_rescore.py table "$rows/gate3_$h.jsonl"; done; } > $out/gate3_rules.txt 2>&1
{ header
  for c in alias40_novel30 alias10_novel10 alias04_novel10 alias01_novel00; do f2 online "$online" $c 1200 same,f1; done; } > $out/gate3_coverage.txt 2>&1
{ header
  for c in alias10_novel10 alias40_novel30; do
      f2 prior_map "$first/phase1_prior_map/$g1" $c 1000 same,lead,f1,nomerge,mean,match,look0
      f2 prior_map "$runs/phase1b_prior_map/20261225T033254_467f1a9" $c 1100 same,lead,f1,nomerge,mean,match,look0
  done; } > $out/gate3_surveyed.txt 2>&1
{ header
  for c in alias40_novel30 alias10_novel10; do
      f2 online "$first/phase1_online/$g1" $c 1000 same,own,nomerge,mean
      f2 online "$runs/phase1b_online/20261225T032343_467f1a9" $c 1100 same,own,nomerge,mean
  done; } > $out/gate3_online_variants.txt 2>&1
{ header; uv run python $here/gate3_luck.py "$rows/gate2_online.jsonl" "$rows/gate3_online.jsonl" "$4"; } > $out/gate3_luck.txt 2>&1
{ header; uv run python $here/gate3_rewrite.py "$online" alias01_novel00,alias04_novel10,alias10_novel10,alias40_novel30; } > $out/gate3_rewrite.txt 2>&1
{ header; uv run python $here/gate3_nees.py "$online" "$rows/gate3_online.jsonl"; } > $out/gate3_nees.txt 2>&1
{ header
  for c in alias40_novel30 alias10_novel10; do
      f2 online "$first/phase1_online/$g1" $c 1000 look0,one,one_look0
      f2 online "$runs/phase1b_online/20261225T032343_467f1a9" $c 1100 look0,one,one_look0
  done; } > $out/gate3_parts.txt 2>&1
