"""Run one configuration on one seed, or a whole grid in parallel. No scoring happens here.

``run_one`` never raises for a broken run: it records the traceback in ``status.json``. The status
says ``started`` before any work begins, so even a killed process leaves a trace, and scoring counts
anything other than ``ok`` as a failure.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import platform
import signal
import subprocess
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from deadrecall.arena import adapters, calibration, oracle, seeds
from deadrecall.arena.config import grid, run_config, run_dir
from deadrecall.arena.loop import LoopSettings, Plugins, estimate
from deadrecall.contracts import SensorLog
from deadrecall.registry import build
from deadrecall.telemetry import TelemetryWriter

MAX_PROCESSES = 4
BLAS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


# Provenance -------------------------------------------------------------------------------------


@functools.lru_cache
def provenance() -> dict[str, Any]:
    def git(*args):
        command = ["git", "--no-optional-locks", *args]
        done = subprocess.run(command, cwd=seeds.ROOT, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    changes = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if changes is None else bool(changes),
        "changes": (changes or "").splitlines()[:50],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host": platform.node(),
    }


def log_digest(log: SensorLog) -> str:
    """Identifies the world a run saw. Paired methods must agree on it."""
    h = hashlib.sha256()
    for a in (log.t, log.v, log.omega, log.obs_index, log.appearance):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def write_json(path: Path, value: Any) -> None:
    """Replace the file in one step, so a reader or a kill never sees half of it."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, indent=1))
    part.replace(path)


# One run ----------------------------------------------------------------------------------------


def prepare(config: dict[str, Any], seed: int, out_dir: Path) -> dict[str, Any]:
    """Make the world, cut off the map laps, and save log, truth and (prior_map only) the map."""
    world, map_laps = config["world"], config["map_laps"]
    log, truth, map_log, map_truth = oracle.make_run_world(world, map_laps, seed)
    adapters.save_log(out_dir / "log.npz", log)
    adapters.save_truth(out_dir / "truth.npz", truth)
    if config["mode"] == "prior_map" and config["memory"] is not None:
        surveyed = oracle.survey(log, truth, map_log, map_truth)
        oracle.save_map(out_dir / "oracle_map.npz", surveyed)
    return {"world_digest": log_digest(log), "observations": len(log.obs_index)}


def estimate_run(config: dict[str, Any], out_dir: Path, calibration_file: Path | None) -> None:
    """Run the estimator from saved files. ``truth.npz`` is not needed and may be deleted."""
    log = adapters.load_log(out_dir / "log.npz")
    proprio = config["proprio"]
    plugins = Plugins(adapters.make_proprio(proprio, log), adapters.make_proprio(proprio, log))
    submaps = {}
    if config["memory"] is not None:
        model = calibration.fit(config["appearance"], calibration_file)
        plugins.memory = build("memory", config["memory"])
        plugins.decoder = build("decoder", config["decoder"], appearance_model=model)
        plugins.fusion = build("fusion", config["fusion"])
        if config["mode"] == "prior_map":
            submaps = oracle.fill(plugins.memory, oracle.load_map(out_dir / "oracle_map.npz"))
    settings = LoopSettings(**config["loop"], write=config["mode"] == "online", submaps=submaps)
    with TelemetryWriter(out_dir / "telemetry.jsonl") as telemetry:
        estimate(log, plugins, settings, telemetry.step)


def run_one(
    config: dict[str, Any],
    seed: int,
    out_dir: str | Path,
    *,
    calibration_file: str | Path | None = None,
    heldout_reason: str | None = None,
    source: dict[str, Any] | None = None,
    attempt: int = 1,
) -> dict[str, Any]:
    """Run and record. Returns the status; ``state`` is ``ok`` or ``failed``.

    Without ``calibration_file`` the model is calibrated here first, which is slower but gives the
    same result. A refused seed raises: that is a mistake by the caller, not a failed run.
    """
    seeds.authorize([seed], heldout_reason, {"run": str(out_dir)})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if attempt == 1 and (out / "status.json").exists():
        raise FileExistsError(f"{out} already holds a run; runs are never overwritten")
    status: dict[str, Any] = {
        "state": "started",
        "seed": int(seed),
        "config": config,
        "attempt": attempt,
        "heldout_reason": heldout_reason,
        "blas_threads": os.environ.get(BLAS[0]),
        **(source or provenance()),
    }
    write_json(out / "status.json", status)
    clock = time.perf_counter()
    try:
        with _time_limit(config["timeout_s"]):
            import_all(config["imports"])
            status.update(prepare(config, seed, out))
            if config["memory"] is not None:
                if calibration_file is None:
                    calibration_file = out / "calibration.npz"
                    _calibrate(config, calibration_file)
                status["calibration"] = calibration.describe(Path(calibration_file))
            estimate_run(config, out, calibration_file)
        status["state"] = "ok"
    except Exception as e:  # recorded, and counted as a failure when scoring
        status.update(state="failed", error=f"{type(e).__name__}: {e}")
        status["traceback"] = traceback.format_exc()
    status["seconds"] = round(time.perf_counter() - clock, 3)
    write_json(out / "status.json", status)
    return status


def _calibrate(config: dict[str, Any], path: Path) -> None:
    calibration.calibrate(
        config["world"],
        config["map_laps"],
        seeds.split_seeds("calibration"),
        config["loop"]["exclude_recent_s"],
        path,
    )


def import_all(modules: list[str]) -> None:
    for name in modules:
        importlib.import_module(name)


class _time_limit:
    """Turns a hung run into a recorded ``TimeoutError``. Works in the main thread of a process."""

    def __init__(self, seconds: float) -> None:
        self.seconds = math.ceil(seconds)

    def __enter__(self) -> None:
        def stop(*_):
            raise TimeoutError(f"run took longer than {self.seconds} s")

        self.old = signal.signal(signal.SIGALRM, stop)
        signal.alarm(self.seconds)

    def __exit__(self, *_) -> None:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, self.old)


# A grid of runs ---------------------------------------------------------------------------------


def run_experiment(
    exp: dict[str, Any],
    root: Path,
    processes: int = MAX_PROCESSES,
    heldout_reason: str | None = None,
    say=print,
    resume: Path | None = None,
) -> Path:
    """Run every condition, method and seed into a new directory under ``root``.

    ``resume`` finishes an attempt that was interrupted, with the same config and commit. It runs
    what never ran. A run that was cut short gets one more try, as when a worker dies; a run that
    ended, well or badly, is never repeated.
    """
    seeds.authorize(exp["seeds"], heldout_reason, {"experiment": exp["name"]})
    source = provenance()
    if resume is None:
        stamp = time.strftime("%Y%m%dT%H%M%S")
        out = Path(root) / exp["name"] / f"{stamp}_{(source['commit'] or 'nogit')[:7]}"
        out.mkdir(parents=True)  # an existing directory is an error: no run is ever overwritten
        (out / "experiment.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
        write_json(out / "provenance.json", source)
    else:
        out = Path(resume)
        before = json.loads((out / "provenance.json").read_text())
        same_code = all(before[k] == source[k] for k in ("commit", "dirty", "changes"))
        if yaml.safe_load((out / "experiment.yaml").read_text()) != exp or not same_code:
            raise ValueError("only the same config and commit can be resumed; start a new attempt")

    processes = max(1, min(processes, MAX_PROCESSES))
    clock = time.perf_counter()
    first = {c: run_config(exp, c, _any_with_memory(exp)) for c in exp["conditions"]}
    files = {c: out / "calibration" / f"{c}.npz" for c in first}
    if any(config["memory"] is not None for config in first.values()):
        todo = [c for c in first if not files[c].exists()]
        tasks = {c: (_calibration_task, (first[c], files[c])) for c in todo}
        for c, _, error in parallel(tasks, processes):
            if error:  # the runs that need this file will fail, and be recorded as failures
                say(f"calibration of {c} failed:\n{error}")
                (out / "calibration").mkdir(exist_ok=True)
                (out / "calibration" / f"{c}.error.txt").write_text(str(error))
    say(f"calibrated in {time.perf_counter() - clock:.0f} s")

    jobs = {}
    for c, m, s in grid(exp):
        keywords = {
            "calibration_file": files[c], "heldout_reason": heldout_reason, "source": source,
        }  # fmt: skip
        path = run_dir(out, c, m, s)
        tries = _tries(path)
        if tries is not None:
            jobs[c, m, s] = (_run_task, (run_config(exp, c, m), s, path, keywords, tries))
    n_failed = 0
    for n, (key, status, error) in enumerate(parallel(jobs, processes), 1):
        if error:  # the process died, or run_one itself raised
            status = _record_failure(jobs[key][1], error)
        if status["state"] != "ok":
            n_failed += 1
            say(f"FAILED {'/'.join(map(str, key))}: {status['error'].strip().splitlines()[-1]}")
        if n % 50 == 0 or n == len(jobs):
            say(f"{n}/{len(jobs)} runs, {n_failed} crashed, {time.perf_counter() - clock:.0f} s")
    return out


def _any_with_memory(exp: dict[str, Any]) -> str:
    return next((name for name, m in exp["methods"].items() if m), exp["baseline"])


def _calibration_task(attempt: int, config: dict[str, Any], path: Path) -> None:
    import_all(config["imports"])
    _calibrate(config, path)


def _tries(path: Path) -> int | None:
    """How often a run was already cut short, or ``None`` if it must not run again."""
    try:
        status = json.loads((path / "status.json").read_text())
    except FileNotFoundError:
        return 0
    return 1 if status["state"] == "started" and status["attempt"] == 1 else None


def _run_task(attempt: int, config, seed, out_dir, keywords, tries: int) -> dict[str, Any]:
    return run_one(config, seed, out_dir, attempt=attempt + tries, **keywords)


def _record_failure(arguments: tuple, error: str) -> dict[str, Any]:
    """The process could not write its own verdict, so write it here."""
    config, seed, out_dir, *_ = arguments
    path = Path(out_dir) / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {"seed": seed, "config": config}
    status.update(state="failed", error=error)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, status)
    return status


def parallel(tasks: dict[Any, tuple], processes: int):
    """Yield ``(key, value, error)`` for every task, whatever happens to the workers.

    A task is ``(function, arguments)`` and is called as ``function(attempt, *arguments)``.

    When a process dies, the pool cannot say which task killed it. The tasks that were under way
    are then run again one at a time, so only the guilty one is blamed; a second death is final.
    """
    waiting = list(tasks)[::-1]
    while waiting:
        running, suspects = {}, []
        with _pool(processes) as pool:
            while (waiting and not suspects) or running:
                while waiting and not suspects and len(running) < processes:
                    f, args = tasks[key := waiting.pop()]
                    try:
                        running[pool.submit(f, 1, *args)] = key
                    except BrokenProcessPool:
                        suspects.append(key)
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    key = running.pop(future)
                    try:
                        yield key, *_outcome(future)
                    except BrokenProcessPool:
                        suspects.append(key)
        for key in suspects:
            f, args = tasks[key]
            with _pool(1) as pool:
                try:
                    result = _outcome(pool.submit(f, 2, *args))
                except BrokenProcessPool:
                    result = None, "the process running this died twice (killed or crashed)"
            yield key, *result


def _outcome(future: Future) -> tuple[Any, str | None]:
    try:
        return future.result(), None
    except BrokenProcessPool:
        raise
    except Exception as e:
        return None, "".join(traceback.format_exception(e))


def _pool(processes: int) -> ProcessPoolExecutor:
    """Workers are spawned, so they read the BLAS setting before NumPy is loaded."""
    for name in BLAS:
        os.environ[name] = "1"
    return ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"))
