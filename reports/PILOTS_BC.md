# Pilots B and C, reproduced (Phase 1)

**Trace:** config `configs/experiments/pilot_b.yaml`, seeds 100-109, commit `73d0bad` (clean), raw
rows in `runs/pilot_b/rows.jsonl` (not in git). Regenerate with
`uv run python experiments/pilot_b.py run runs/pilot_b`, then `... table runs/pilot_b` for the full
table with 95% intervals. Interval half-widths are at most about 0.02.

**Not a like-for-like copy.** The pilot did not record its map area, descriptor model or length
scale. We chose 6,000 places in 400 m x 400 m, 300 look-alikes per group and l = 5 m, and set the
descriptor noise so that K0 matched the pilot's 0.64. Only orderings can be compared.

## Recall@1 within 3 m, prior covariance correct

| Key | 0 m | 5 m | 10 m | 20 m | 40 m |
|---|---|---|---|---|---|
| K0 appearance | 0.64 | 0.64 | 0.64 | 0.64 | 0.64 |
| K1 map-normalised | 1.00 | 0.82 | 0.51 | 0.25 | 0.11 |
| K2 metric | 1.00 | 0.80 | 0.43 | 0.22 | 0.18 |
| K3 attenuated | 1.00 | 0.93 | 0.86 | 0.73 | 0.64 |
| K4 re-rank by distance | 0.99 | 0.95 | 0.83 | 0.60 | 0.31 |
| K4 re-rank by expected kernel | 0.99 | 0.97 | 0.91 | 0.80 | 0.68 |
| K5 uncertainty gate | 1.00 | 0.99 | 0.95 | 0.89 | 0.81 |

## Same, but the filter reports a quarter of its true standard deviation

| Key | 0 m | 5 m | 10 m | 20 m | 40 m |
|---|---|---|---|---|---|
| K3 attenuated | 1.00 | 0.82 | 0.50 | 0.38 | 0.52 |
| K4 re-rank by distance | 0.99 | 0.95 | 0.83 | 0.60 | 0.31 |
| K4 re-rank by expected kernel | 0.99 | 0.95 | 0.80 | 0.67 | 0.62 |
| K5 uncertainty gate | 1.00 | 0.51 | 0.31 | 0.26 | 0.24 |

## Reading

1. **The pilot's ordering holds.** A plain position key fails under drift, attenuation repairs it,
   and re-ranking by distance beats K3 at 5 m and loses at 10 m and beyond. (In the pilot the
   crossover was between 10 m and 20 m.)
2. **In this world, at these untuned settings,** K5 beats K3 at every non-zero drift when the
   covariance is right, and K4 with the expected kernel beats it in both tables.
3. **That does not generalise. Corrected 2026-12-25** after an independent check with equal tuning
   budgets (`reports/review/phase1_parts.md`, P1). An earlier version of this page said that K3 had
   no win over the best simple method.
   - Against K4 with a shortlist of 50, K3 wins where look-alikes fill the shortlist. On our own
     `fig8` at alias x40 its recall@10 is higher by 0.23, 0.19 and 0.06 at 5, 10 and 20 m.
   - Against K4 with a shortlist of 300, K3 never wins by more than 0.02.
   - Against K5, K3 wins on recall@1 on `fig8` at x10 and x40 at every drift, by 0.04 to 0.14.
4. **Why:** K3's score is a noisy Fourier copy of a closed form that K4 can compute
   (`position_keys.py`), so K3 gains only where the match misses K4's shortlist. What K3 offers is
   one index search instead of a long shortlist. Whether that is worth it is a question of cost.
5. **K5 depends on an honest covariance** and fails badly without one. **H2 is open:** its verdict
   depends on K4's shortlist and on what counts as large drift. Both are fixed in DECISIONS.md
   before Phase 2.
6. **Pilot C holds:** 5% map growth cuts K1's position-only recall@1 from 1.00 to 0.11 (pilot: 0.03).
   K2 stays at 1.00.
