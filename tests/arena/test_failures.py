"""The rule this project depends on: a failed run is recorded, counted and shown, never dropped."""

import json
import math
import shutil

import arena_fakes
import pytest
import yaml

from deadrecall.arena import reproduce, runner
from deadrecall.arena.config import check_experiment, run_config, run_dir
from deadrecall.arena.report import check_pairing, load_scores, report, summarise
from deadrecall.arena.scoring import failed_score, score_run

QUIET = {"say": lambda *_: None}


def experiment(**changes):
    return check_experiment(arena_fakes.experiment(**changes))


def row(rows, method):
    return next(r for r in rows if r["method"] == method)


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Five seeds; one method raises on some of them, and one kills its process on some."""
    methods = {
        "dead_reckoning": {},
        "filter": arena_fakes.FILTER,
        "raises": {**arena_fakes.broken("raise"), "extra": True},
        "dies": arena_fakes.broken("die"),
    }
    exp = experiment(seeds=list(range(1, 6)), methods=methods)
    out = runner.run_experiment(exp, tmp_path_factory.mktemp("runs"), processes=2, **QUIET)
    return exp, out, load_scores(exp, out)


def test_crashed_and_killed_runs_are_recorded_and_the_others_survive(ran):
    exp, out, scores = ran
    states = {
        m: [
            json.loads((run_dir(out, "plain", m, s) / "status.json").read_text())
            for s in exp["seeds"]
        ]
        for m in exp["methods"]
    }
    for m in ("dead_reckoning", "filter"):  # shared a pool with processes that died
        assert [s["state"] for s in states[m]] == ["ok"] * 5
    for m, reason in (("raises", "deliberate crash"), ("dies", "died twice")):
        failed = [s for s in states[m] if s["state"] == "failed"]
        assert 0 < len(failed) < 5, "the fake must break some seeds and not others"
        assert all(reason in s["error"] for s in failed)
    assert "Traceback" in next(s for s in states["raises"] if s["state"] == "failed")["traceback"]


def test_every_failure_counts_in_every_trajectory_statistic(ran):
    exp, _, scores = ran
    rows = summarise(exp, scores)
    for m in ("raises", "dies"):
        lost = [s for s in exp["seeds"] if not scores["plain", m, s]["ok"]]
        r = row(rows, m)
        assert r["runs"] == 5 and r["crashed"] == len(lost)
        assert r["failures"] >= len(lost)
        assert r["ate_p95"] == r["ate_worst"] == math.inf and r["worst_seed"] in lost
        assert r["ate_interval"][1] == math.inf
    assert row(rows, "filter")["crashed"] == 0


def test_the_report_names_every_failed_run(ran):
    exp, out, scores = ran
    text = report(out, processes=1)
    for (condition, method, seed), s in scores.items():
        assert (f"- `{condition}/{method}/seed_{seed}`" in text) == (not s["ok"])
    assert "| inf (" in text
    assert "raises *(extra)*" in text and "filter *(extra)*" not in text
    assert (out / "scores.csv").read_text().count("\n") == 1 + len(scores)


def test_lost_and_unfinished_runs_are_failures_too(ran, tmp_path):
    exp, original, _ = ran
    out = tmp_path / "copy"
    shutil.copytree(original, out)
    shutil.rmtree(run_dir(out, "plain", "filter", 1))  # vanished
    unfinished = run_dir(out, "plain", "filter", 2) / "status.json"
    status = json.loads(unfinished.read_text())
    unfinished.write_text(json.dumps({**status, "state": "started"}))  # killed with the machine
    telemetry = run_dir(out, "plain", "filter", 3) / "telemetry.jsonl"
    telemetry.write_text(telemetry.read_text()[:-200])  # truncated
    short = run_dir(out, "plain", "filter", 4) / "telemetry.jsonl"
    short.write_text("".join(short.read_text().splitlines(keepends=True)[:-1]))  # one step short

    scores = load_scores(exp, out, processes=2)
    r = row(summarise(exp, scores), "filter")
    assert r["runs"] == 5 and r["crashed"] == 4 and r["failures"] >= 4
    assert [scores["plain", "filter", s]["ok"] for s in (1, 2, 3, 4, 5)] == [False] * 4 + [True]


def test_resume_runs_only_what_did_not_end(tmp_path):
    methods = {"dead_reckoning": {}, "raises": arena_fakes.broken("raise", always=True)}
    exp = experiment(seeds=[1, 2, 3, 4], methods=methods)
    out = runner.run_experiment(exp, tmp_path, processes=2, **QUIET)
    before = {p: p.read_text() for p in out.glob("plain/*/*/status.json")}
    base = run_dir(out, "plain", "dead_reckoning", 0).parent
    shutil.rmtree(base / "seed_1")  # never started
    for seed, attempt in ((2, 1), (3, 2)):  # cut short once, and twice
        path = base / f"seed_{seed}" / "status.json"
        path.write_text(json.dumps({**json.loads(before[path]), "state": "started",
                                    "attempt": attempt}))  # fmt: skip
    runner.run_experiment(exp, tmp_path, processes=2, resume=out, **QUIET)
    after = {p: json.loads(p.read_text()) for p in out.glob("plain/*/*/status.json")}
    assert set(after) == set(before)
    states = {s: after[base / f"seed_{s}" / "status.json"] for s in (1, 2, 3, 4)}
    assert [states[s]["state"] for s in (1, 2, 3, 4)] == ["ok", "ok", "started", "ok"]
    assert states[2]["attempt"] == 2
    for path in before:  # a crash is a result: it is not tried again
        if "raises" in str(path):
            assert path.read_text() == before[path] and after[path]["state"] == "failed"
    with pytest.raises(ValueError, match="same config"):
        runner.run_experiment({**exp, "seeds": [1]}, tmp_path, resume=out, **QUIET)


def test_a_hung_run_becomes_a_recorded_failure(tmp_path):
    methods = {"dead_reckoning": {}, "x": arena_fakes.broken("hang", always=True)}
    exp = experiment(timeout_s=2, methods=methods)
    status = runner.run_one(run_config(exp, "plain", "x"), 1, tmp_path, source={})
    assert status["state"] == "failed" and "TimeoutError" in status["error"]
    assert score_run(tmp_path)["ate"] == math.inf


def test_a_failed_calibration_fails_the_runs_that_need_it(tmp_path):
    exp = experiment(
        seeds=[1, 2], conditions={"plain": {}, "impossible": {"places": -1}}, appearance="missing"
    )
    out = runner.run_experiment(exp, tmp_path, processes=2, **QUIET)
    rows = summarise(exp, load_scores(exp, out))
    assert len(rows) == 4 and all(r["runs"] == 2 for r in rows)
    crashed = {(r["condition"], r["method"]): r["crashed"] for r in rows}
    assert crashed["plain", "dead_reckoning"] == 0 and crashed["plain", "filter"] == 2
    assert crashed["impossible", "dead_reckoning"] == 2


def test_summary_against_hand_computed_values():
    exp = {"seeds": [1, 2, 3, 4], "conditions": {"c": {}}, "baseline": "base",
           "methods": {"base": {}, "new": {}}}  # fmt: skip
    errors = {"base": [10, 10, 10, 10], "new": [2, 4, 12, None]}
    scores = {}
    for m, values in errors.items():
        for seed, e in zip(exp["seeds"], values, strict=True):
            s = failed_score("gone")
            if e is not None:
                s = {**s, "ok": True, "error": None, "ate": e, "nees3": [1.0], "nees2": [1.0]}
            scores["c", m, seed] = s
    r = row(summarise(exp, scores), "new")
    assert r["ate_median"] == 8 and r["ate_p95"] == math.inf and r["worst_seed"] == 4
    assert r["failures"] == 2 and r["crashed"] == 1  # seed 3 is worse than 10 m, seed 4 crashed
    assert r["reduction"][0] == pytest.approx(0.2)
    assert row(summarise(exp, scores), "base")["failures"] == 0


def test_unpaired_worlds_are_refused():
    a, b = ({**failed_score("x"), "world_digest": d} for d in ("one", "two"))
    with pytest.raises(ValueError, match="same world"):
        check_pairing({("c", "m1", 1): a, ("c", "m2", 1): b})
    check_pairing({("c", "m1", 1): a, ("c", "m1", 2): b})


def test_reproduce_reruns_or_uses_raw_logs_and_reports_attempts(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump(arena_fakes.experiment(seeds=[1, 2])))
    (tmp_path / "script.py").write_text("import sys; print('table', sys.argv[1])")
    (tmp_path / "experiments" / "manifest.yaml").write_text(
        "fake: {config: exp.yaml}\nother: {script: script.py, run: [run], table: [made]}"
    )
    reproduce.main(["--processes", "1"], root=tmp_path)
    results = tmp_path / "experiments" / "results"
    first = (results / "fake.md").read_text()
    assert "attempt 1 of 1" in first and (results / "other.md").read_text() == "table made\n"
    reproduce.main(["fake", "--from-logs", "--processes", "1"], root=tmp_path)
    assert (results / "fake.md").read_text() == first
    shutil.rmtree(tmp_path / "runs")
    with pytest.raises(SystemExit):
        reproduce.main(["fake", "--from-logs"], root=tmp_path)
