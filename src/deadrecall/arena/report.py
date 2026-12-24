"""Tables for one experiment, computed from its raw files only.

    uv run python -m deadrecall.arena.report runs/<experiment>            # latest attempt
    uv run python -m deadrecall.arena.report runs/<experiment>/<attempt>

The rows come from the grid in the saved config, not from the files that happen to exist, so a run
that left nothing behind is still counted, as a failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import yaml

from deadrecall.arena import metrics, stats
from deadrecall.arena.config import grid, is_extra, methods_in, run_dir
from deadrecall.arena.runner import MAX_PROCESSES, import_all, parallel, write_json
from deadrecall.arena.scoring import failed_score, score_run

Key = tuple[str, str, int]


def latest_attempt(path: Path) -> Path:
    if (path / "experiment.yaml").exists():
        return path
    attempts = sorted(p.parent for p in path.glob("*/experiment.yaml"))
    if not attempts:
        raise FileNotFoundError(f"no experiment in {path}")
    return attempts[-1]


def score_task(attempt: int, path: Path, imports: list[str]) -> dict[str, Any]:
    import_all(imports)
    return score_run(path)


def load_scores(exp: dict[str, Any], out: Path, processes: int = 1) -> dict[Key, dict[str, Any]]:
    """Score every run of the grid again from telemetry and truth."""
    paths = {key: run_dir(out, *key) for key in grid(exp)}
    if processes <= 1:
        return {key: score_run(path) for key, path in paths.items()}
    tasks = {key: (score_task, (path, exp["imports"])) for key, path in paths.items()}
    scores = {
        key: failed_score(f"scoring failed: {error}") if error else score
        for key, score, error in parallel(tasks, min(processes, MAX_PROCESSES))
    }
    return {key: scores[key] for key in paths}


def check_pairing(scores: dict[Key, dict[str, Any]]) -> None:
    """Methods may be compared only if they saw the same world on the same seed."""
    seen: dict[tuple[str, int], set] = {}
    for (condition, _, seed), s in scores.items():
        if s["world_digest"] is not None:
            seen.setdefault((condition, seed), set()).add(s["world_digest"])
    broken = [k for k, digests in seen.items() if len(digests) > 1]
    if broken:
        raise ValueError(f"methods did not see the same world, so nothing is paired: {broken[:5]}")


def summarise(exp: dict[str, Any], scores: dict[Key, dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per condition and method. Every seed counts in every trajectory statistic."""
    check_pairing(scores)
    seeds, rows = [int(s) for s in exp["seeds"]], []
    for condition in exp["conditions"]:
        base = [scores[condition, exp["baseline"], s]["ate"] for s in seeds]
        for method in methods_in(exp, condition):
            cell = [scores[condition, method, s] for s in seeds]
            head = {"condition": condition, "method": method, "extra": is_extra(exp, method)}
            rows.append({**head, **_cell(cell, base, seeds)})
    return rows


def _cell(cell: list[dict[str, Any]], base: list[float], seeds: list[int]) -> dict[str, Any]:
    ate = [c["ate"] for c in cell]
    failures = sum(metrics.is_failure(a, b) for a, b in zip(ate, base, strict=True))
    worst, worst_seed = stats.worst(ate, seeds)
    done = [c for c in cell if c["ok"]]

    def pooled(group: str, count: str, total: str) -> float | None:
        parts = [c[group] for c in done if c[group] is not None]
        return metrics.rate(sum(p[count] for p in parts), sum(p[total] for p in parts))

    def typical(name: str) -> float | None:
        values = [c[name] for c in done if c[name] is not None]
        return stats.median(values) if values else None

    return {
        "runs": len(cell),
        "crashed": len(cell) - len(done),
        "ate_median": stats.median(ate),
        "ate_interval": stats.median_interval(ate),
        "ate_p95": stats.percentile(ate, 95),
        "ate_worst": worst,
        "worst_seed": worst_seed,
        "ate_aligned_median": stats.median([c["ate_aligned"] for c in cell]),
        "final_median": stats.median([c["final_drift"] for c in cell]),
        "failures": failures,
        "failure_interval": stats.rate_interval(failures, len(cell)),
        "difference": stats.paired_difference(ate, base),
        "reduction": stats.paired_bootstrap(ate, base, "reduction"),
        "rpe": {
            d: stats.median([c["rpe"][d] for c in cell])
            if all(c["rpe"][d] is not None for c in cell)
            else None
            for d in cell[0]["rpe"]
        },
        # Below here a crashed run has no value. Coverage counts it as 0; the rest say how many
        # runs they rest on through ``crashed``.
        "coverage3": sum(c["coverage3"] for c in cell) / len(cell),
        "coverage3_worst": min(c["coverage3"] for c in cell),
        "nees3": metrics.nees_consistency([c["nees3"] for c in done], 3),
        "nees2": metrics.nees_consistency([c["nees2"] for c in done], 2),
        "recall@1": pooled("recall", "hit@1", "answerable"),
        "recall@10": pooled("recall", "hit@10", "answerable"),
        "false_association": pooled("association", "false", "associations"),
        "associations": sum(c["association"]["associations"] for c in done if c["association"]),
        "accepted": typical("accepted"),
        "seconds": typical("seconds"),
    }


# Text -------------------------------------------------------------------------------------------


def _n(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}" if math.isfinite(x) else str(x)


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%" if math.isfinite(x) else str(x)


def _name(row: dict[str, Any]) -> str:
    return f"{row['method']} *(extra)*" if row["extra"] else row["method"]


def _pairs(scores: dict[Key, dict[str, Any]]) -> str:
    counts = {}
    for (condition, *_), s in scores.items():
        if s["calibration"]:
            c = s["calibration"]
            counts[condition] = f"{condition} {c['same_pairs']}/{c['different_pairs']}"
    return ", ".join(counts.values()) or "none used"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def render(
    exp: dict[str, Any],
    rows: list[dict[str, Any]],
    scores: dict[Key, dict[str, Any]],
    source: dict[str, Any],
    attempt: str,
) -> str:
    state = {True: "with uncommitted changes", False: "clean", None: "tree state unknown"}
    seeds = exp["seeds"]
    first = f"{min(seeds)}-{max(seeds)}" if len(seeds) > 1 else f"{seeds[0]}"
    out = [
        f"# {exp['name']} ({exp['mode']})",
        "",
        f"- Commit `{source.get('commit')}`, {state[source.get('dirty')]}. {attempt}",
        f"- {len(seeds)} paired seeds, {first}. Baseline: `{exp['baseline']}`.",
        f"- Appearance calibration pairs, same/different place: {_pairs(scores)}.",
        f"- Configurations tried per method beforehand: {exp.get('tuning', 'not recorded')}.",
        "",
        "## Trajectory",
        "",
        "Position RMSE in metres, not aligned: the start pose is known. A crashed run has error",
        "`inf` and is included everywhere. Failure means worse than the baseline on the same seed.",
        "Brackets are 95% intervals: exact for the failure rate and the paired difference, and a",
        "bootstrap over seeds elsewhere.",
        "Paired difference is the median over seeds of method minus baseline on the same seed;",
        "negative is better. Error removed compares the two medians, as H1 does.",
        "Rows marked *(extra)* are diagnostics: they cannot replace a main row in any verdict.",
        "",
    ]
    out += _table(
        ["Condition", "Method", "Median", "p95", "Worst (seed)", "Failure rate", "Crashed",
         "Paired difference, m", "Error removed", "Median final drift",
         "Relative error 10/50/100 m"],
        [
            [
                r["condition"],
                _name(r),
                f"{_n(r['ate_median'])} [{', '.join(map(_n, r['ate_interval']))}]",
                _n(r["ate_p95"]),
                f"{_n(r['ate_worst'])} ({r['worst_seed']})",
                f"{r['failures']}/{r['runs']} [{', '.join(map(_pct, r['failure_interval']))}]",
                str(r["crashed"]),
                "-"
                if r["method"] == exp["baseline"]
                else f"{_n(r['difference'][0])} [{', '.join(map(_n, r['difference'][1:]))}]",
                "-"
                if r["method"] == exp["baseline"]
                else f"{_pct(r['reduction'][0])} [{', '.join(map(_pct, r['reduction'][1:]))}]",
                _n(r["final_median"]),
                " / ".join("n/a" if v is None else f"{100 * v:.1f}%" for v in r["rpe"].values()),
            ]
            for r in rows
        ],
    )  # fmt: skip
    out += [
        "## Calibration and retrieval",
        "",
        "Inside own 95% ellipse: share of steps whose true pose lies in the filter's ellipse, as",
        "the mean over seeds and the worst seed; 95% is honest, a crash counts as 0. Average NEES",
        "is over seeds at each step, divided by its dimension: 1 is honest, higher is",
        "overconfident. The next column is the share of steps at which it is within, or above, its",
        "95% chi-square bounds.",
        "Recall is over queries that some eligible entry could answer, within 3 m of the truth.",
        "False associations are over accepted updates that trusted one entry more than null.",
        "",
    ]
    out += _table(
        ["Condition", "Method", "Inside 95% ellipse (mean / worst seed)", "Average NEES (pose)",
         "Within / above bounds", "Recall@1", "Recall@10", "False associations", "Updates accepted",
         "Seconds per run"],
        [
            [
                r["condition"],
                _name(r),
                f"{_pct(r['coverage3'])} / {_pct(r['coverage3_worst'])}",
                _n(r["nees3"]["mean"]),
                f"{_pct(r['nees3']['inside'])} / {_pct(r['nees3']['above'])}",
                _n(r["recall@1"], 2),
                _n(r["recall@10"], 2),
                "n/a"
                if r["false_association"] is None
                else f"{_pct(r['false_association'])} of {r['associations']}",
                _pct(r["accepted"]),
                _n(r["seconds"]),
            ]
            for r in rows
        ],
    )  # fmt: skip
    crashed = [(k, s["error"]) for k, s in scores.items() if not s["ok"]]
    out += [f"## Crashed, killed or missing runs: {len(crashed)} of {len(scores)}", ""]
    for (condition, method, seed), error in crashed:
        lines = str(error).strip().splitlines() or ["no message"]
        out.append(f"- `{condition}/{method}/seed_{seed}`: {lines[-1]}")
    return "\n".join(out).rstrip() + "\n"


def write_csv(path: Path, exp: dict[str, Any], scores: dict[Key, dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "seed", "ok", "ate", "ate_aligned", "final_drift",
                    "failure", "coverage3", "coverage2", "world_digest", "error"])  # fmt: skip
        for (c, m, s), v in scores.items():
            failure = metrics.is_failure(v["ate"], scores[c, exp["baseline"], s]["ate"])
            w.writerow([c, m, s, v["ok"], v["ate"], v["ate_aligned"], v["final_drift"], failure,
                        v["coverage3"], v["coverage2"], v["world_digest"], v["error"]])  # fmt: skip


def report(path: str | Path, processes: int = MAX_PROCESSES) -> str:
    """Score an attempt; write ``report.md``, ``scores.csv`` and ``summary.json``."""
    out = latest_attempt(Path(path))
    exp = yaml.safe_load((out / "experiment.yaml").read_text())
    source = json.loads((out / "provenance.json").read_text())
    scores = load_scores(exp, out, processes)
    rows = summarise(exp, scores)
    attempts = sorted(p.parent.name for p in out.parent.glob("*/experiment.yaml"))
    # Earlier attempts are named, so nobody can rerun until a result looks right unnoticed.
    attempt = f"Raw logs: `{out}`, attempt {attempts.index(out.name) + 1} of {len(attempts)}."
    text = render(exp, rows, scores, source, attempt)
    (out / "report.md").write_text(text)
    write_csv(out / "scores.csv", exp, scores)
    write_json(out / "summary.json", rows)
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--processes", type=int, default=MAX_PROCESSES)
    a = parser.parse_args(argv)
    print(report(a.path, a.processes))


if __name__ == "__main__":
    main()
