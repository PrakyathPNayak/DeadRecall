"""Exact-search timing: uv run python experiments/time_exact.py"""

import time

import numpy as np

from deadrecall.memory.exact import ExactIndex


def main(dim: int = 64, k: int = 10, queries: int = 300) -> None:
    rng = np.random.default_rng(0)
    print(f"dim={dim} k={k} queries={queries}\n{'entries':>8} {'p50 ms':>8} {'p99 ms':>8}")
    for n in (1_000, 10_000, 100_000):
        index = ExactIndex(capacity=n)
        x = rng.normal(size=(n, dim)).astype(np.float32)
        for i, v in enumerate(x / np.linalg.norm(x, axis=1, keepdims=True)):
            index.add(i, v, float(i))
        q = rng.normal(size=(queries, dim)).astype(np.float32)
        index.search(q[0], k)
        times = []
        for v in q:
            start = time.perf_counter()
            index.search(v, k)
            times.append(1e3 * (time.perf_counter() - start))
        print(f"{n:>8} {np.percentile(times, 50):>8.3f} {np.percentile(times, 99):>8.3f}")


if __name__ == "__main__":
    main()
