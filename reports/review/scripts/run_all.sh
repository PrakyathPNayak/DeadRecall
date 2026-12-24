#!/bin/sh
# Every number in reports/review/phase1_parts.md. One process, about 25 minutes:
#     sh reports/review/scripts/run_all.sh
# PROCESSES=3 speeds up the scripts that use a pool. Each output starts with the commit it came from.
cd "$(dirname "$0")/../../.." || exit 1
out=reports/review/logs
mkdir -p $out
one() {
    name=$1
    shift
    { echo "commit $(git rev-parse --short HEAD), src clean: $(git diff --quiet HEAD -- src && echo yes || echo no)"
      echo "command: uv run python reports/review/scripts/$*"
      uv run python reports/review/scripts/$@ 2>&1; } > "$out/$name.txt"
}
one ci_and_ekf ci_and_ekf.py
one posterior_grid posterior_grid.py
one posterior_after_fix_k10 posterior_after_fix.py 10
one posterior_after_fix_k50 posterior_after_fix.py 50
one posterior_calibration_k10 posterior_calibration.py 10
one leader_ratio leader_ratio.py
one covariance_frames covariance_frames.py
one contract_calls contract_calls.py
one world_check world_check.py
one world_scan world_scan.py
for part in table regimes road why tuned0 tuned1 tuned2 tuned3 tuned4; do
    one "pilot_b_$part" pilot_b_check.py $part
done
