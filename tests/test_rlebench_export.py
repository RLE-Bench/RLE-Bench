"""Portable trial exports preserve recorded evidence without copying full configs."""
import hashlib
import json

import pytest

from rlebench import cli
from rlebench.export import export_trial


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_export_recorded_trial_and_selected_files(tmp_path, capsys):
    job = tmp_path / "job"
    trial = job / "trial"
    write(job / "result.json", {"id": "job-id", "n_total_trials": 3})
    write(job / "config.json", {
        "n_attempts": 2, "retry": {"max_retries": 1, "include_exceptions": ["ApiError"]},
        "env": {"TOKEN": "secret-job"},
    })
    write(trial / "result.json", {
        "id": "trial-id", "trial_name": "trial", "task_name": "open-fridge",
        "task_checksum": "recorded-checksum", "source": "L1",
        "started_at": "start", "finished_at": "finish",
        "config": {
            "task": {"name": "task01/L1", "git_commit_id": "commit", "path": "/private/path"},
            "agent": {"name": "agent", "model_name": "model",
                      "env": {"API_KEY": "secret-agent"}, "kwargs": {"token": "secret"}},
            "environment": {"type": "docker", "override_gpus": 0, "env": {"X": "secret-env"}},
            "verifier": {"disable": False},
        },
        "agent_info": {"name": "agent", "version": "1", "model_info": {"name": "model"}},
        "verifier_result": {"rewards": {"reward": 0.4}},
        "step_results": [{"step_name": "evaluate",
                          "verifier_result": {"rewards": {"reward": 0.4}}}],
    })
    write(trial / "steps/evaluate/verifier/reward.json", {"reward": 0.4, "gated": 1})
    write(trial / "steps/evaluate/verifier/report.json", {"success_rate": 0.25, "detail": "private"})
    artifact = trial / "artifacts/submission.py"
    artifact.parent.mkdir()
    artifact.write_bytes(b"solution\n")
    assert cli.main(["export-trial", str(trial), "--hash-file", "artifacts/submission.py"]) == 0
    raw = capsys.readouterr().out
    record = json.loads(raw)
    assert record["schema_version"] == 1
    assert record["trial"]["status"] == "completed"
    assert record["task"]["harbor_task_checksum"] == "recorded-checksum"
    assert record["job"]["retry"]["max_retries"] == 1
    assert record["outcome"] == {"metrics": {"reward": 0.4, "success_rate": 0.25}, "gated": True}
    assert record["files"] == [{"path": "artifacts/submission.py",
                                "sha256": hashlib.sha256(b"solution\n").hexdigest(), "bytes": 9}]
    assert record["unavailable"]["image_digest"] is None
    assert "secret" not in raw and "/private/path" not in raw and '"detail"' not in raw


def test_missing_fields_and_failed_step(tmp_path):
    trial = tmp_path / "trial"
    write(trial / "result.json", {"step_results": [
        {"step_name": "evaluate", "exception_info": {"exception_type": "Timeout"}},
    ]})
    record = export_trial(trial)
    assert record["trial"]["status"] == "failed"
    assert record["trial"]["failure_type"] == "Timeout"
    assert record["job"]["id"] is None
    assert record["task"]["harbor_task_checksum"] is None
    assert record["outcome"] == {"metrics": {}, "gated": None}
    assert record["files"] == []


@pytest.mark.parametrize("name", ["../secret", "/etc/passwd", "dir/../../secret", "link", "link/file"])
def test_hash_paths_cannot_escape_or_follow_symlinks(tmp_path, name):
    trial = tmp_path / "trial"
    write(trial / "result.json", {})
    (tmp_path / "secret").write_text("secret")
    (trial / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        export_trial(trial, [name])


def test_invalid_and_nonfinite_inputs(tmp_path, capsys):
    with pytest.raises(SystemExit, match="missing or invalid trial result"):
        cli.main(["export-trial", str(tmp_path)])
    write(tmp_path / "result.json", {"verifier_result": {"rewards": {
        "reward": float("nan"), "other": float("inf"), "valid": 0,
    }}})
    assert cli.main(["export-trial", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"]["metrics"] == {"valid": 0}


def test_pinned_harbor_serialized_models(tmp_path):
    pytest.importorskip("harbor")
    from harbor.models.job.config import JobConfig, RetryConfig
    from harbor.models.task.id import LocalTaskId
    from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
    from harbor.models.trial.result import AgentInfo, ModelInfo, TrialResult
    from harbor.models.verifier.result import VerifierResult

    job = tmp_path / "job"
    trial = job / "trial"
    task_config = TaskConfig(path="tasks/task01/L1/01-open-fridge")
    config = TrialConfig(task=task_config, agent=AgentConfig(name="oracle", model_name="example"))
    result = TrialResult(
        task_name="01-open-fridge", trial_name="trial", trial_uri="file:///trial",
        task_id=LocalTaskId(path=task_config.path), task_checksum="recorded-checksum",
        config=config, agent_info=AgentInfo(name="oracle", version="1",
                                          model_info=ModelInfo(name="example")),
        verifier_result=VerifierResult(rewards={"reward": 0.75}),
    )
    job_config = JobConfig(job_name="job", n_attempts=2, retry=RetryConfig(max_retries=3))
    write(job / "config.json", job_config.model_dump(mode="json"))
    write(trial / "result.json", result.model_dump(mode="json"))

    exported = export_trial(trial)
    assert exported["task"]["harbor_task_checksum"] == "recorded-checksum"
    assert exported["agent"]["name"] == "oracle"
    assert exported["agent"]["model"]["name"] == "example"
    assert exported["job"]["retry"]["max_retries"] == 3
    assert exported["outcome"]["metrics"]["reward"] == 0.75
    assert exported["unavailable"]["benchmark_revision"] is None
