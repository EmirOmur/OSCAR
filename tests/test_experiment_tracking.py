import json

import pytest

from oscar_pipeline.experiment_tracking import RunTracker, generate_run_id
from oscar_pipeline.paths import ProjectPaths


def _paths(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    return ProjectPaths.from_env()


def test_generate_run_id_is_unique_and_safe():
    a = generate_run_id("final run!")
    b = generate_run_id("final run!")
    assert a != b
    assert " " not in a and "!" not in a


def test_run_tracker_creates_expected_files_and_dirs(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    tracker = RunTracker(paths, experiment_name="unit_test", config={"a": 1}, command=["python", "x.py"])

    for sub in ("checkpoints", "plots", "logs", "predictions"):
        assert (tracker.run_dir / sub).is_dir()

    for filename in ("git_info.json", "environment.json", "system_info.json", "config.yaml", "command.txt", "summary.json"):
        assert (tracker.run_dir / filename).exists(), filename

    summary = json.loads((tracker.run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "running"
    assert summary["run_id"] == tracker.run_id

    command_text = (tracker.run_dir / "command.txt").read_text(encoding="utf-8")
    assert "x.py" in command_text
    tracker._log_file_handle.close()


def test_run_tracker_metrics_csv_and_jsonl(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    tracker = RunTracker(paths, experiment_name="metrics_test", config={})

    tracker.log_epoch_metrics(1, {"train_loss": 0.5, "validation_mNoCoAP": 0.2})
    tracker.log_epoch_metrics(2, {"train_loss": 0.3, "validation_mNoCoAP": 0.4})

    csv_text = (tracker.run_dir / "metrics.csv").read_text(encoding="utf-8")
    assert "epoch" in csv_text.splitlines()[0]
    assert csv_text.count("\n") >= 3  # header + 2 rows (+ trailing newline)

    jsonl_lines = (tracker.run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 2
    row = json.loads(jsonl_lines[0])
    assert row["epoch"] == 1
    assert row["train_loss"] == 0.5
    tracker._log_file_handle.close()


def test_track_context_manager_marks_completed_on_success(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    tracker = RunTracker(paths, experiment_name="ok_run", config={})

    with tracker.track():
        tracker.log_epoch_metrics(1, {"loss": 1.0})

    summary = json.loads((tracker.run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["ended_at"] is not None
    assert summary["duration_seconds"] >= 0
    assert summary["error"] is None


def test_track_context_manager_marks_failed_and_preserves_metrics(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    tracker = RunTracker(paths, experiment_name="bad_run", config={})

    with pytest.raises(RuntimeError):
        with tracker.track():
            tracker.log_epoch_metrics(1, {"loss": 1.0})
            raise RuntimeError("boom")

    summary = json.loads((tracker.run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert "boom" in summary["error"]
    # Metrics logged before the failure must survive.
    jsonl_lines = (tracker.run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 1


def test_finalize_preserves_manually_set_best_metric(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    tracker = RunTracker(paths, experiment_name="best_metric_run", config={})

    with tracker.track():
        tracker.summary.best_metric = {"epoch": 3, "validation_mNoCoAP": 0.87}

    summary = json.loads((tracker.run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["best_metric"] == {"epoch": 3, "validation_mNoCoAP": 0.87}
