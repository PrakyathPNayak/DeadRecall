# DeadRecall: retrieval memory as a position sensor

**For:** the lead agent (Claude Opus 5.6, `claude-opus-5-6`) running in Claude Code, with up to 5 subagents.
**Type:** research testbed. The output is a working system plus a tested answer to "which of these ideas actually work?"

---

## 1. Mission

A robot that navigates only by proprioception (IMU, wheel or joint encoders) drifts without limit. DeadRecall gives it a memory:

1. **Predict.** Proprioception propagates the pose and its uncertainty.
2. **Retrieve.** The current observation queries a vector database of past observations, each stored with an estimated position.
3. **Decode.** The retrieved entries are turned into a position estimate *with uncertainty*.
4. **Correct.** That estimate corrects the proprioceptive pose.
5. **Repair.** Expectation-maximisation (EM) uses the correction to fix past poses and the positions stored in memory.
6. **Write.** The new observation goes into the live HNSW index.

This is retrieval-augmented *estimation*. There is no language model in the loop. "Generation" is the pose posterior, conditioned on retrieved evidence.

**Research question:** under what drift and what amount of place aliasing does retrieval improve proprioceptive navigation, and which encoding, decoder, fusion rule and memory-update policy is responsible?

A clean negative result on any idea counts as success. An unexplained positive result does not.

## 2. What is already known

### 2.1 Pilot results (toy 2D simulations, done before this spec)

Treat these as direction, not evidence. Reproduce them in Phase 1.

**Pilot A: retrieval correcting dead reckoning.** Figure-eight path, three laps, 20 seeds, simulated descriptors, a query every 5 steps, 10 neighbours. The memory held *true* positions, so this was localisation, not full SLAM. "Alias xN" means N places share a look. "Novel" is the share of queries whose descriptor matches nothing. Values are median trajectory error in metres, with the worst seed in brackets.

| Condition | Dead reckoning | Mean of retrieved positions | Top-1 | Top-1, gated | Mixture + null |
|---|---|---|---|---|---|
| alias x1, novel 0% | 10.3 (22) | 1.2 (4) | 1.2 (4) | 3.3 (24) | **1.2 (3)** |
| alias x4, novel 10% | 10.6 (18) | 59.6 (63) | 30.0 (36) | 7.0 (26) | **1.4 (12)** |
| alias x10, novel 10% | 9.8 (21) | 70.8 (74) | 37.5 (43) | 5.4 (24) | **1.2 (25)** |
| alias x40, novel 30% | 10.8 (20) | 74.8 (78) | 61.6 (69) | 8.3 (21) | **1.7 (25)** |

- Averaging retrieved positions is worse than having no memory as soon as places look alike.
- A mixture over candidates plus a "none of these" hypothesis works in the median, but its worst seed can still lose track completely. **That tail is the main open problem.**

**Pilot B: position-encoded keys under drift.** 6,000 places, 300 look-alikes per group, 5 seeds, position weight 0.5 (untuned). Recall@1 within 3 m:

| Query position error (std) | Appearance only | Fixed encoding | Uncertainty-attenuated | Top-50 by appearance, then position re-rank |
|---|---|---|---|---|
| 0 m | 0.64 | 1.00 | 1.00 | 0.99 |
| 5 m | 0.64 | 0.67 | 0.75 | **0.93** |
| 10 m | 0.64 | 0.27 | 0.55 | **0.76** |
| 20 m | 0.64 | 0.10 | **0.70** | 0.51 |
| 40 m | 0.64 | 0.03 | **0.66** | 0.25 |

- A plain sinusoidal key fails exactly when it is needed most: after drift, it pulls the search towards the wrong place.
- The boring re-ranking baseline beats the clever key at moderate drift. It must be in every comparison.

**Pilot C: normalisation.** Scaling coordinates by the current map extent makes every stored vector stale whenever the map grows. A 5% growth cut position-only recall@1 from 1.00 to 0.03.

### 2.2 Prior art: do not claim these as new

| Idea | Source |
|---|---|
| Incremental HNSW for loop closure | FILD, https://arxiv.org/abs/1911.10752 |
| EM and soft data association in SLAM | Bowman et al. 2017, https://www.cis.upenn.edu/~kostas/mypub.dir/bowman17icra.pdf |
| Max-mixtures with a null hypothesis | Doherty et al., https://arxiv.org/abs/1909.11213 |
| Moment-matched probabilistic association | https://arxiv.org/abs/2609.05941 |
| Fourier-feature position codes in SLAM | SSP-SLAM, https://doi.org/10.3389/fnins.2023.1190515 and RFF-SLAM, https://arxiv.org/abs/2011.00594 |
| Attenuating a sinusoidal code by its uncertainty | mip-NeRF's integrated positional encoding, https://arxiv.org/abs/2103.13415 |
| HNSW quality loss under repeated updates | https://arxiv.org/abs/2407.07871 |
| Purely proprioceptive localisation on a prior map | https://arxiv.org/abs/2108.08015 |

**Candidate contribution:** the combination of uncertainty-aware position keys, multi-hypothesis decoding, and an index that stays correct while EM moves the map, with an honest map of where each part helps. Phase 0 must check this against recent literature before anyone calls it novel.

## 3. Core design

### 3.1 Position encoding

For a position `x` in metres and a **fixed** length scale `l` in metres:

```
W rows ~ N(0, I / l^2)                       # frozen at start-up, seeded
phi(x) = [cos(Wx), sin(Wx)] / sqrt(m)        # m frequencies, unit norm
phi(x) . phi(y)  ~  exp(-|x - y|^2 / (2 l^2))
```

- **Never normalise by map size** (Pilot C). "Normalised coordinates" here means divided by a physical length scale.
- **Uncertainty:** if `x ~ N(mu, S)`, then `E[phi(x)] = exp(-0.5 * diag(W S W^T)) * phi(mu)`, with the attenuation applied to both the cos and sin halves. Apply it to the *query*. High drift fades the position term out and leaves appearance in charge. Do not re-normalise afterwards, because that undoes it.
- **Shifts are rotations:** translating a point only rotates each (cos, sin) pair, so a rigid submap correction can be applied to the query instead of to every stored vector.
- Finite `m` leaves a noise floor of about `1/sqrt(m)` in the kernel. Measure whether it matters at large map sizes.

Joint key: `[a * appearance, b * phi(position)]`, searched by inner product.

### 3.2 Decoding

If two look-alike places are retrieved, the mean of their coordinates is a point where the robot has never been. The mean of their *encodings* keeps both peaks. Position decoding must therefore be able to return several hypotheses.

### 3.3 EM

- **Hidden variables:** which memory entry (or none) each observation matches.
- **E-step:** responsibility of candidate `k` is proportional to `prior_k * appearance_likelihood_k * N(position residual; 0, S)`. The null hypothesis has its own prior and a uniform spatial density.
- **M-step:** weighted least squares over the pose window *and* the stored anchor poses, combining proprioceptive factors with responsibility-weighted retrieval factors.
- **Appearance likelihood** must be a calibrated density ratio fitted on training data. Raw cosine similarity is not a probability.

### 3.4 Two traps

1. **Counting evidence twice.** Memory positions were written by the same drifting estimator, so they are correlated with the current pose. Treating them as independent GPS-like fixes makes the filter overconfident. Factor-graph variants handle this by keeping anchors as variables. Filter variants need an explicit fix, such as covariance intersection or inflation. Never retrieve entries from the last `N` seconds.
2. **Self-confirming maps.** One wrong correction, once written into memory, supports the next wrong correction. Every write stores provenance (`written_at`, covariance, supporting evidence) so it can be repaired or removed.

### 3.5 HNSW

HNSW is a layered proximity graph, not a tree. At a few thousand entries, exact search is probably just as fast, so **brute-force search is a required baseline**. Report the map size at which HNSW starts to win on the test machine.

## 4. The arena: ideas to test

Every idea is a plug-in behind a fixed interface, selected by config. Adding an idea must not require editing another.

| Axis | Options |
|---|---|
| **Key** | K0 appearance only · K1 classic sinusoidal, map-normalised (expected to fail) · K2 fixed metric scale · K3 K2 + uncertainty attenuation · K4 K0 search, then position re-rank |
| **Decoder** | D0 top-1 · D1 weighted mean · D2 phase decoding (sum encodings, find peaks) · D3 Gaussian mixture + null |
| **Fusion** | F0 gated EKF · F1 probabilistic-association EKF · F2 particle filter · F3 sliding-window factor graph with EM · F4 factor graph with max-mixture |
| **Memory update** | M0 never corrected · M1 delete and re-insert moved entries · M2 periodic rebuild · M3 submap-local encodings with the query moved into each candidate submap frame |

**Wildcards** (each gets a small, time-boxed trial):

- **W1 Proprioceptive keys.** Use a window of IMU and encoder signals (vibration, slope, turn profile) as the descriptor, so the robot recognises places with no camera or lidar.
- **W2 Path-shape keys.** Use the shape of the last 20-50 m of dead-reckoned path as the descriptor.
- **W3 Sequence retrieval.** Match short sequences instead of single observations.
- **W4 Superposition memory.** Replace the index with one matrix, `M = sum(appearance_k outer phi(p_k))`. Reads return a phase vector for D2, and moving an entry is a cheap additive edit. Find its capacity limit.
- **W5 Selective writing.** Store only observations that are distinctive or confidently placed.
- **W6 Tail rescue.** Detect divergence and recover: parallel hypotheses, delayed commitment, or a global appearance-only search.

**Agents may add ideas.** Each needs a one-paragraph hypothesis and a result that would kill it, written before the code.

**Search plan.** Do not run the full grid.
1. Start from the reference `K0 + D3 + F1 + M1` and vary one axis at a time.
2. Combine the best two options per axis.
3. Freeze at most 4 finalists and run them once on held-out data.

## 5. Hypotheses, fixed in advance

| ID | Claim | Rejected if |
|---|---|---|
| H1 | Retrieval with a null hypothesis beats dead reckoning under aliasing | Median error is not at least 50% lower at alias x10 |
| H2 | K3 beats K4 when drift is large | No drift level where K3's recall@10 is higher with non-overlapping 95% intervals |
| H3 | Multi-hypothesis decoding (D2/D3) is necessary under aliasing | D0 or D1 is within 10% of the best decoder |
| H4 | Correcting stored positions (M1-M3) matters | M0 is within 10% of the best update policy |
| H5 | M3 matches a full rebuild at a fraction of the cost | Trajectory error is over 5% worse than M2, or update time is not at least 5x lower |
| H6 | Proprioceptive keys (W1) carry usable place information | Recall@10 is no better than a position-prior-only baseline |

If a threshold turns out to be badly chosen, record the change and the reason in `DECISIONS.md` **before** looking at held-out results.

## 6. Data

| Tier | Source | Purpose |
|---|---|---|
| T0 | Own 2D/3D simulator with controllable drift, aliasing, novelty, scene change, kidnapping | All development and screening |
| T1 | NCLT (https://robots.engin.umich.edu/nclt): 27 sessions over 15 months from a wheeled robot with IMU, gyro, wheel odometry, lidar and cameras | Main real-world test |
| T2 (optional) | GrandTour (https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset): ANYmal-D quadruped with joint encoders, IMUs, lidar and cameras | Does it carry over to legged robots? |

- **Start small on NCLT:** ground truth, wheel/IMU/gyro data and lidar for 3 sessions. Use a CPU-friendly lidar descriptor such as Scan Context first; add learned visual descriptors later.
- **Splits by session.** Tuning sessions and held-out sessions are named in `configs/splits.yaml` before the first real run.
- NCLT's supplied odometry may already fuse a high-grade gyro. Check its paper, and also test a weaker proprioceptive setup (wheels plus MEMS IMU).
- NCLT ground truth itself comes from a SLAM solution. State this limit in the report.
- **Disk budget: 60 GB.** Check sizes before downloading, and ask the human before exceeding it.

## 7. Metrics

- **Trajectory:** absolute error, relative error per distance, final drift. Always report median, 95th percentile **and worst seed**.
- **Failure rate:** share of runs that end worse than dead reckoning. This is a headline number.
- **Retrieval:** recall@1/10 within 3 m, false-association rate.
- **Calibration:** NEES consistency. An accurate but overconfident filter is not a pass.
- **Recovery:** time and distance to relocalise after kidnapping.
- **Index:** recall against exact search, insert/update/query time at p50 and p99, memory, all against map size and number of corrections.

Simulation results use at least 20 paired seeds with bootstrap 95% intervals.

## 8. Contracts

The lead writes these in Phase 0 and commits them before starting any subagent. Changes after that go through the lead.

```python
@dataclass(frozen=True)
class Belief:                 # a pose estimate, possibly multi-modal
    means: np.ndarray         # (H, D)
    covs: np.ndarray          # (H, D, D)
    weights: np.ndarray       # (H,), sums to 1 - null_weight
    null_weight: float = 0.0

@dataclass
class MemoryEntry:
    id: int
    appearance: np.ndarray    # unit norm
    submap_id: int
    pose_in_submap: np.ndarray
    cov: np.ndarray
    written_at: float

class ProprioModel(Protocol):
    def predict(self, belief: Belief, samples, dt: float) -> Belief: ...

class Memory(Protocol):
    def write(self, entry: MemoryEntry) -> None: ...
    def query(self, appearance, prior: Belief, k: int, exclude_after: float) -> "Candidates": ...
    def apply_corrections(self, submap_poses: dict[int, np.ndarray]) -> "UpdateStats": ...

class Decoder(Protocol):
    def decode(self, candidates: "Candidates", prior: Belief) -> Belief: ...

class Fusion(Protocol):
    def update(self, prior: Belief, measurement: Belief) -> "FusionResult": ...   # posterior + anchor corrections
```

Every step also appends one JSON line of telemetry: time, estimate, covariance, candidates, responsibilities, null weight, update cost. Ground truth goes to a **separate file**.

**Suggested stack:** Python 3.11 or 3.12, NumPy, GTSAM (the stable wheel can lag new Python versions, so check, or use `gtsam-develop`), `hnswlib` or `usearch`, pytest, and one config file per experiment. Write C++ only where profiling proves it is needed.

## 9. The team

The lead plans, owns contracts, merges and writes the final report. It runs **at most 5 subagents**, and subagents do not start their own.

| Agent | Owns | Delivers | Must not |
|---|---|---|---|
| **world** | `src/deadrecall/world/`, `configs/data/` | Simulator, dataset loaders, proprioceptive models with verified noise | Expose ground truth to the estimator |
| **memory** | `src/deadrecall/memory/` | Encodings K0-K4, exact and HNSW search, update policies M0-M3, W4 | Tune on held-out sessions |
| **estimator** | `src/deadrecall/estimation/` | Decoders, fusion rules, EM, tail rescue (W6) | Change metrics |
| **arena** | `src/deadrecall/arena/`, `experiments/` | Runner, metrics, baselines, statistics, plots, W1-W3 and W5 trials | Drop failed runs |
| **skeptic** | `tests/adversarial/`, `reports/review/` | Leak hunting, independent re-runs, attempts to break every claim | Edit `src/`; it files issues instead |

The human saves this spec as `PROJECT.md` in an empty git repo and adds the settings file below **before** launch, so the limits apply from the start. The lead writes the agent files in Phase 0; if they do not show up as available agents, restart the session and continue from `.agent/STATE.md`. If the cap of five is meant to include the lead, run at most four subagents at once.

```jsonc
// .claude/settings.json
{ "env": { "CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS": "5",
           "CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH": "1" } }
```

```markdown
<!-- .claude/agents/memory.md : one file like this per agent -->
---
name: memory
description: Owns the retrieval memory, position encodings and index updates.
model: inherit
isolation: worktree
---
Read PROJECT.md sections 3, 4, 8 and 10, then .agent/STATE.md.
You own src/deadrecall/memory/ and its tests. Ask the lead for contract changes.
Finish with: what you built, the test evidence, what is unproven, and what you need next.
```

- Worktrees branch from the **default branch**, so commit contracts there first. Large data sits outside the repo at one absolute path.
- A subagent sees only its own prompt and the project's CLAUDE.md files, not the lead's conversation. Put everything it needs in the brief.

## 10. Working rules

1. **State lives in files.** Keep `.agent/STATE.md` (now, next, blocked), `DECISIONS.md` (choice, reason, alternatives) and `.agent/IDEAS.md` (every idea with its verdict) current enough for a fresh agent to resume.
2. **No ground-truth leaks.** Estimator code runs without the ground-truth file present. The skeptic tests this by deleting it.
3. **Every number traces** to a config, seed, commit and raw log. If it cannot be regenerated by one command, it does not go in the report.
4. **Report failures** at the same prominence as wins, including worst seeds.
5. **Tune baselines as hard as new ideas:** same search budget, logged.
6. **Small commits**, tests passing, no secrets or datasets in git. Push only if the human has set up a remote.
7. **Do not wait for the human** except for the items in section 13. Otherwise choose, log it and continue.

## 11. Phases and gates

| Phase | Work | Gate to pass |
|---|---|---|
| **0 Frame** (lead) | Literature check, contracts, stubs, splits, CI | Contracts committed; one-page novelty note |
| **1 Baseline** | Simulator, dead reckoning, exact search, D0/D1/D3, F0/F1, metrics | Pilot A's ordering reproduced with online-written memory, or the difference explained |
| **2 Screen** | One axis at a time, wildcards time-boxed | Verdict for every idea in `IDEAS.md` |
| **3 Harden** | Full EM, update policies, long runs, tail rescue | Failure rate at alias x10 under 5%, or a clear account of why not |
| **4 Real data** | NCLT tuning sessions, freeze finalists, then held-out sessions **once** | Skeptic reproduces the headline table from raw logs |
| **5 Report** | Write-up, demo, clean-up | Section 12 complete |

If Phase 1 fails its gate, stop adding ideas and fix the foundation.

## 12. Definition of done

- [ ] `make demo` runs a simulated robot with dead reckoning and DeadRecall side by side
- [ ] `make reproduce` regenerates every table and figure from raw logs
- [ ] Verdicts on H1-H6: supported, rejected or inconclusive, with intervals
- [ ] A map of **when to use which method** across drift and aliasing
- [ ] HNSW against exact search, including the crossover size
- [ ] `reports/REPORT.md`: method, results, failures, limits, prior art
- [ ] The skeptic's final review, with open objections listed rather than hidden

**Out of scope:** dense 3D reconstruction, a new visual descriptor, live hardware, ROS packaging, language queries over the map.

## 13. Decisions for the human

| Question | Default if unanswered |
|---|---|
| 2D or 3D position? | 2D position plus heading first; 3D only after Phase 3 |
| Real dataset? | NCLT; GrandTour only if Phase 4 passes |
| GPU? | Not assumed; needed only for learned visual descriptors |
| More than 60 GB of data, or any paid service? | **Stop and ask** |
| Making the repo or results public? | **Stop and ask** |

## 14. Kickoff prompt

```text
Read PROJECT.md in full. You are the lead agent. Tell me your plan in a few sentences,
then do Phase 0 yourself: check the prior art, write and commit the contracts, stubs and
data splits, and create the five subagent files. Then run Phase 1 with the team.
Give me a short update at each gate, with the numbers. Continue through the phases
without waiting for me, except for the items marked "Stop and ask" in section 13.
```
