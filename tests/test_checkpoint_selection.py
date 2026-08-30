from pathlib import Path

from oscar_pipeline.checkpointing import epoch_number, select_checkpoint
from oscar_pipeline.elbow_selection import find_elbow_epoch


def test_epoch_number_best_named_checkpoint():
    assert epoch_number("best_mNoCoAP_epoch_7.pth") == 7


def test_epoch_number_plain_checkpoint():
    assert epoch_number(Path("/some/dir/epoch_12.pth")) == 12


def test_epoch_number_unrecognized_name_returns_minus_one():
    assert epoch_number("model_final.pth") == -1


def _touch(path: Path, size_bytes: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0" * size_bytes)


def test_select_checkpoint_prefers_best_named(tmp_path):
    _touch(tmp_path / "epoch_5.pth")
    _touch(tmp_path / "best_mNoCoAP_epoch_3.pth")
    selected = select_checkpoint(tmp_path, prefer_best=True)
    assert selected.name == "best_mNoCoAP_epoch_3.pth"


def test_select_checkpoint_falls_back_to_highest_epoch(tmp_path):
    _touch(tmp_path / "epoch_1.pth")
    _touch(tmp_path / "epoch_9.pth")
    _touch(tmp_path / "epoch_4.pth")
    selected = select_checkpoint(tmp_path, prefer_best=True)  # no best_* files present
    assert selected.name == "epoch_9.pth"


def test_select_checkpoint_prefer_best_false_ignores_best_named(tmp_path):
    _touch(tmp_path / "best_mNoCoAP_epoch_99.pth")
    _touch(tmp_path / "epoch_2.pth")
    selected = select_checkpoint(tmp_path, prefer_best=False)
    assert selected.name == "epoch_2.pth"


def test_select_checkpoint_empty_dir_returns_none(tmp_path):
    assert select_checkpoint(tmp_path, prefer_best=True) is None


def test_elbow_selection_on_flattening_curve():
    epochs = list(range(1, 11))
    # Rapid rise then plateau — the elbow should land somewhere in the
    # rise-to-plateau transition, not at the very first or last point.
    values = [0.1, 0.3, 0.5, 0.65, 0.72, 0.75, 0.76, 0.765, 0.767, 0.768]
    result = find_elbow_epoch(epochs, values)
    assert result.elbow_epoch is not None
    assert epochs[0] < result.elbow_epoch < epochs[-1]


def test_elbow_selection_insufficient_data():
    result = find_elbow_epoch([1, 2], [0.1, 0.2], min_points=4)
    assert result.elbow_epoch is None
    assert result.method == "insufficient_data"


def test_elbow_selection_mismatched_lengths_treated_as_insufficient():
    result = find_elbow_epoch([1, 2, 3, 4], [0.1, 0.2, 0.3])
    assert result.elbow_epoch is None
