"""Portable, opt-in export of recorded Harbor trial evidence."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .summarize import _trial_scores, _trial_status
from .view.scan import read_json, safe_segments


def _object(value):
    return value if isinstance(value, dict) else {}


def _fields(value, names):
    value = _object(value)
    return {name: value.get(name) for name in names}


def _digest(root: Path, name: str) -> dict:
    parts = safe_segments(name)
    if not parts:
        raise ValueError(f"invalid relative file path: {name!r}")
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"symlinks are not allowed: {name!r}")
    if not path.is_file():
        raise ValueError(f"not a regular file: {name!r}")
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise ValueError(f"cannot read {name!r}: {exc}") from exc
    return {"path": name, "sha256": digest.hexdigest(), "bytes": size}


def export_trial(trial: Path, files: list[str] | None = None) -> dict:
    """Export one trial; absent fields are null, never guessed from the current checkout."""
    if not trial.is_dir():
        raise ValueError(f"not a trial directory: {trial}")
    result = read_json(trial / "result.json")
    if not isinstance(result, dict):
        raise ValueError(f"missing or invalid trial result: {trial / 'result.json'}")
    config = _object(result.get("config"))
    if not config:
        config = _object(read_json(trial / "config.json"))
    job = _object(read_json(trial.parent / "result.json"))
    job_config = _object(read_json(trial.parent / "config.json"))
    agent_info = _object(result.get("agent_info"))
    scores, reward_file = _trial_scores(trial, result)
    # Only numeric verifier metrics are exported, not arbitrary diagnostics.
    scores = {k: v for k, v in scores.items()
              if isinstance(k, str) and isinstance(v, (int, float))
              and not isinstance(v, bool) and math.isfinite(v)}
    status, error = _trial_status(result)
    reward = _object(read_json(reward_file)) if reward_file else {}
    gated = reward.get("gated")
    if not isinstance(gated, bool) and gated not in (0, 1):
        gated = None
    elif gated is not None:
        gated = bool(gated)
    return {
        "schema": "rlebench.trial-export",
        "schema_version": 1,
        "job": {
            "id": job.get("id"),
            "n_total_trials": job.get("n_total_trials"),
            "n_attempts": job_config.get("n_attempts"),
            "retry": _fields(job_config.get("retry"), (
                "max_retries", "include_exceptions", "exclude_exceptions",
                "wait_multiplier", "min_wait_sec", "max_wait_sec")),
        },
        "trial": {
            "id": result.get("id"),
            "name": result.get("trial_name"),
            "status": status,
            "failure_type": error,
            "started_at": result.get("started_at"),
            "finished_at": result.get("finished_at"),
        },
        "task": {
            "name": result.get("task_name"),
            "source": result.get("source"),
            "harbor_task_checksum": result.get("task_checksum"),
            "config": _fields(config.get("task"), ("name", "ref", "git_commit_id")),
        },
        "agent": {
            "name": agent_info.get("name"),
            "version": agent_info.get("version"),
            "model": _fields(agent_info.get("model_info"), ("name", "provider")),
            "config": _fields(config.get("agent"), (
                "name", "import_path", "model_name", "override_timeout_sec",
                "override_setup_timeout_sec", "max_timeout_sec", "resume_trajectory")),
        },
        "execution": {
            "timeout_multiplier": config.get("timeout_multiplier"),
            "agent_timeout_multiplier": config.get("agent_timeout_multiplier"),
            "verifier_timeout_multiplier": config.get("verifier_timeout_multiplier"),
            "environment": _fields(config.get("environment"), (
                "type", "override_cpus", "override_memory_mb", "override_storage_mb",
                "override_gpus")),
            "verifier": _fields(config.get("verifier"), (
                "disable", "override_timeout_sec", "max_timeout_sec")),
            "verifier_environment_mode": result.get("verifier_environment_mode"),
        },
        "outcome": {"metrics": scores, "gated": gated},
        "files": [_digest(trial, name) for name in sorted(set(files or []))],
        "unavailable": {
            "benchmark_revision": None,
            "harness_revision": None,
            "image_digest": None,
            "dependency_digest": None,
            "seeds": None,
            "scoring_configuration": None,
            "aggregation_method": None,
        },
    }


def run(trial: Path, files: list[str]) -> int:
    try:
        record = export_trial(trial, files)
        print(json.dumps(record, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0
