# DeadRecall

[![ci](https://github.com/PrakyathPNayak/DeadRecall/actions/workflows/ci.yml/badge.svg)](https://github.com/PrakyathPNayak/DeadRecall/actions/workflows/ci.yml)

**Can a robot use retrieval memory as a position sensor?**

A robot that navigates only by its own motion (wheel speed, gyro) drifts further off the longer it drives. DeadRecall gives
it a memory: a vector index of what it saw, and where it thought it was at the time. When a place looks familiar, the
remembered position helps correct the drift. There is no language model in the loop. This is retrieval-augmented
*estimation*.

The hard part is that places look alike. A wrong match can be worse than no memory at all. DeadRecall is a testbed for
finding out which ideas really help, and a clean negative result counts as a success.

> **Status:** research in progress, in simulation only. Phase 1 is complete. Nothing here has been tested on a real robot
> or on real data.

## How it works

At every observation, the robot:

1. **predicts** its position, and how uncertain it is, from wheel and gyro readings
2. **retrieves** the most similar past observations from memory
3. **decodes** them into possible positions, plus the option "none of these"
4. **corrects** its own estimate, if the evidence is good enough
5. **writes** the new observation to memory

Each step is a plug-in, so one idea can be swapped while the rest stays fixed.

## Results so far

The simulated robot drives three laps of a figure-eight and builds its memory as it goes, from its own drifting estimates.
"40 look-alikes" means that 40 places share one appearance. The table shows the median position error over 20 random seeds
that had not been used before.

| Look-alikes per place | Motion only | Best single match, loose check (untuned) | DeadRecall (F2) | F2 worse than motion only |
|---|---|---|---|---|
| 1 (none) | 9.5 m | 7.7 m | **4.5 m** | 0 of 20 |
| 4 | 9.5 m | 6.9 m | **4.9 m** | 0 of 20 |
| 10 | 9.5 m | 14.4 m | **4.9 m** | 1 of 20 |
| 40 | 9.5 m | 12.0 m | **5.4 m** | 1 of 20 |

F2 is a filter that keeps several guesses about the position at once and counts repeated looks at one spot only once.

> **Correction (2026-12-25):** the single-match column makes F2 look better than it is. That method used a loose check
> that was never tuned. In a later test on 20 new seeds, the same method with a strict check did about as well as F2 with
> up to 10 look-alikes per place (4.3 m against 4.6 m at 10). At 40 it was behind: 5.9 m against 5.6 m, or 1.1 m
> [0.1, 2.3] in the median seed-by-seed difference.

**Read these with care:**

- This was the third attempt. The first two versions did not pass, and the method was changed after each one. Every
  attempt used new seeds and pass rules written beforehand.
- The filter is given the simulator's exact noise values. Do not assume that it works as well with wrong ones.
- There is one path shape, the descriptors are simulated, and look-alikes are scattered at random.
- The final held-out seeds have not been run.

Details, including the failures: [gate 1](reports/GATE1_DIAGNOSIS.md), [gate 2](reports/GATE2.md),
[gate 3](reports/GATE3.md), and a [separate re-score](reports/review/phase1_gate3.md), which was not blind.

## Getting started

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
git clone https://github.com/PrakyathPNayak/DeadRecall.git
cd DeadRecall
uv sync
make check    # lint and tests, about a minute
```

For a small experiment, save this as `quick.yaml`:

```yaml
name: quick
mode: online
seeds: [1000, 1001]
world: {name: fig8, laps: 3}
map_laps: 1
proprio: {name: wheel_gyro}
memory: {name: standard, key: K0, index: exact, update: M0}
appearance: {name: kde_ratio}
loop: {k: 10, exclude_recent_s: 20, submap_length_m: 10}
conditions:
  ten_look_alikes: {alias: 10, novel: 0.1}
baseline: dead_reckoning
methods:
  dead_reckoning: {}
  F2:
    decoder: {name: D3, place_prior: occupancy, area: 10000}
    fusion: {name: F2, gate: 0.99, correlation: ci, area: 10000, look_length: 3.0}
```

Then run it:

```bash
uv run python -m deadrecall.arena.run quick.yaml --processes 2
```

It prints error, coverage and failure tables, and writes raw logs to `runs/`. The full gate 3 experiments are
`configs/experiments/phase1c_online.yaml` and `phase1c_prior_map.yaml`. Each writes about 3 GB of logs.

## What is where

| Path | Contents |
|---|---|
| `src/deadrecall/world/` | Simulator and motion models |
| `src/deadrecall/memory/` | Vector index, search keys, and how stored positions are updated |
| `src/deadrecall/estimation/` | Decoders and filters |
| `src/deadrecall/arena/` | Experiment runner, scoring and statistics |
| `configs/` | Experiments and seed splits |
| `reports/` | Results, reviews and the [prior-art note](reports/NOVELTY.md) |
| [`PROJECT.md`](PROJECT.md) | Full specification |
| [`DECISIONS.md`](DECISIONS.md) | Decisions, with reasons |

## Ground rules

- The estimator never sees the true position. Tests check this.
- Hypotheses and pass rules are written down before an experiment runs, and failed attempts are reported.
- Every reported number has a config, seeds, a commit and a raw log.

## Related work

Many of the parts are not new, including multi-hypothesis retrieval, "none of these" hypotheses and Fourier position
codes. See the [prior-art note](reports/NOVELTY.md) for the closest work and what remains open.
