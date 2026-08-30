from pathlib import Path

from oscar_pipeline.paths import ProjectPaths


def test_defaults_are_under_workspace(monkeypatch):
    for var in (
        "PROJECT_ROOT", "DATA_ROOT", "SIRST_ROOT", "OUTPUT_ROOT",
        "CHECKPOINT_DIR", "EXPERIMENT_DIR", "LOG_DIR", "REPORT_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    paths = ProjectPaths.from_env()
    assert paths.project_root == Path("/workspace")
    assert paths.checkpoint_dir == Path("/workspace/outputs/checkpoints")
    assert paths.sirst_root == Path("/workspace/data/SIRST-V2")


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "custom_outputs"))
    paths = ProjectPaths.from_env()
    assert paths.project_root == tmp_path
    assert paths.output_root == tmp_path / "custom_outputs"
    # Derived defaults still relative to the overridden root when not
    # explicitly set themselves.
    assert paths.checkpoint_dir == tmp_path / "custom_outputs" / "checkpoints"


def test_ensure_output_dirs_creates_tree(monkeypatch, tmp_path):
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    paths = ProjectPaths.from_env()
    paths.ensure_output_dirs()
    assert paths.checkpoint_dir.is_dir()
    assert paths.experiment_dir.is_dir()
    assert paths.log_dir.is_dir()
    assert paths.report_dir.is_dir()


def test_as_dict_has_no_none_values(monkeypatch, tmp_path):
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    paths = ProjectPaths.from_env()
    for key, value in paths.as_dict().items():
        assert value, f"{key} should not be empty"
