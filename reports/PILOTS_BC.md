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
2. **K3 has no win over the best simple method.** K5 beats it at every non-zero drift when the
   covariance is right. K4 with the expected kernel beats it at every non-zero drift in both tables.
3. **Why:** K3's score is a noisy Fourier copy of a closed form (`position_keys.py`). K4 can use
   the closed form. K3 can only win where the true match falls outside K4's shortlist.
4. **K5 depends on an honest covariance** and fails badly without one, so filter calibration (NEES)
   decides which key is safe.
5. **H2 is leaning towards rejection:** on recall@10 K3 never beat K4 here. This is not the verdict.
   K3's remaining chance is where shortlists miss: larger look-alike groups or noisier descriptors.
   Phase 2 tests that, with weights and length scales tuned under equal budgets. None are tuned here.
6. **Pilot C holds:** 5% map growth cuts K1's position-only recall@1 from 1.00 to 0.11 (pilot: 0.03).
   K2 stays at 1.00.
