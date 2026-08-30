
import pytest

from oscar_pipeline.early_stopping import EarlyStopping, EarlyStoppingConfig


def test_never_stops_before_min_epochs():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=1, min_epochs=4, max_epochs=30))
    # Every epoch is worse than the last -> patience alone would trigger a
    # stop at epoch 2, but the min_epochs grace period (epoch < 4) forbids
    # stopping until epoch 4 is reached.
    values = [0.9, 0.5, 0.4]
    for epoch, value in enumerate(values, start=1):
        step = stopper.step(epoch, value)
        assert step.should_stop is False, f"epoch {epoch} should be within the grace period"

    # At epoch == min_epochs the grace period ends and patience applies.
    step = stopper.step(4, 0.3)
    assert step.should_stop is True
    assert step.reason == "patience_exceeded"


def test_stops_on_patience_exceeded_after_min_epochs():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=2, min_delta=0.001, min_epochs=2, max_epochs=30))
    steps = []
    for epoch, value in enumerate([0.5, 0.6, 0.6, 0.6, 0.6], start=1):
        step = stopper.step(epoch, value)
        steps.append(step)
        if step.should_stop:
            break
    assert steps[-1].should_stop is True
    assert steps[-1].reason == "patience_exceeded"
    assert steps[-1].best_epoch == 2


def test_min_delta_prevents_tiny_improvements_from_resetting_patience():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=2, min_delta=0.01, min_epochs=1, max_epochs=30))
    step1 = stopper.step(1, 0.500)
    step2 = stopper.step(2, 0.505)  # improvement smaller than min_delta
    assert step1.is_best is True
    assert step2.is_best is False
    assert step2.num_bad_epochs == 1


def test_stops_at_max_epochs():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=100, min_epochs=1, max_epochs=3))
    stopper.step(1, 0.1)
    stopper.step(2, 0.2)
    step = stopper.step(3, 0.3)
    assert step.should_stop is True
    assert step.reason == "max_epochs_reached"


def test_mode_min_lower_is_better():
    stopper = EarlyStopping(EarlyStoppingConfig(mode="min", patience=1, min_epochs=1, max_epochs=30))
    stopper.step(1, 1.0)
    step = stopper.step(2, 0.5)
    assert step.is_best is True
    assert stopper.best_value == 0.5


def test_nan_metric_triggers_immediate_stop():
    stopper = EarlyStopping(EarlyStoppingConfig(min_epochs=1))
    step = stopper.step(1, float("nan"))
    assert step.should_stop is True
    assert step.reason == "nan_validation_metric"


def test_check_nan_loss_flags_nan_and_inf():
    stopper = EarlyStopping(EarlyStoppingConfig())
    assert stopper.check_nan_loss(1.23) is None
    assert stopper.check_nan_loss(float("nan")) == "nan_or_inf_loss"


def test_step_after_stopped_raises():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=1, min_epochs=1, max_epochs=1))
    stopper.step(1, 0.5)
    with pytest.raises(RuntimeError):
        stopper.step(2, 0.6)


def test_state_dict_roundtrip_resumes_correctly():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=3, min_epochs=1, max_epochs=30))
    stopper.step(1, 0.5)
    stopper.step(2, 0.6)
    state = stopper.state_dict()

    resumed = EarlyStopping(state=state)
    assert resumed.best_value == stopper.best_value
    assert resumed.best_epoch == stopper.best_epoch
    assert resumed.config.patience == 3

    step = resumed.step(3, 0.65)
    assert step.epoch == 3


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        EarlyStoppingConfig(mode="sideways")
    with pytest.raises(ValueError):
        EarlyStoppingConfig(patience=0)
    with pytest.raises(ValueError):
        EarlyStoppingConfig(max_epochs=1, min_epochs=5)
