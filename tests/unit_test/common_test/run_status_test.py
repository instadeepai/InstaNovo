"""The MLflow status a training or prediction run ends with, and SIGTERM turned into an exception so the run can end."""

from __future__ import annotations

import os
import signal
import sys
import threading
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest

from instanovo.common.predictor import AccelerateDeNovoPredictor
from instanovo.common.tracking import TerminationSignal, raise_on_sigterm, run_status
from instanovo.common.trainer import AccelerateDeNovoTrainer


class StatusTracker:
    """Stand-in tracker that keeps the status it was closed with."""

    def __init__(self) -> None:
        self.statuses: list[str] = []

    def close(self, status: str = "FINISHED") -> None:
        """Keep the status."""
        self.statuses.append(status)


# On Windows, os.kill ends the process it is given instead of delivering a signal, so it would end pytest itself.
SENDS_SIGTERM = pytest.mark.skipif(sys.platform == "win32", reason="os.kill ends the process on Windows instead of signalling it")


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (None, "FINISHED"),
        (RuntimeError("loss is NaN"), "FAILED"),
        (SystemExit(1), "FAILED"),
        (KeyboardInterrupt(), "KILLED"),
        (TerminationSignal(signal.SIGTERM), "KILLED"),
    ],
)
def test_run_status(error: BaseException | None, status: str) -> None:
    """A completed run is FINISHED, one stopped by SIGTERM or Ctrl-C is KILLED, and any other exception FAILED."""
    assert run_status(error) == status


def test_termination_signal_exits_like_a_process_the_signal_killed() -> None:
    """The exit code is 128 plus the signal number, and `except Exception` does not catch it."""
    error = TerminationSignal(signal.SIGTERM)
    assert error.code == 128 + signal.SIGTERM
    assert not isinstance(error, Exception)


@SENDS_SIGTERM
def test_sigterm_raises_inside_the_block_and_the_handler_is_restored() -> None:
    """SIGTERM raises TerminationSignal inside the block, and the handler from before is back afterwards."""
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(TerminationSignal), raise_on_sigterm():
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("SIGTERM did not interrupt the block")
    assert signal.getsignal(signal.SIGTERM) is before


def test_raise_on_sigterm_does_nothing_off_the_main_thread() -> None:
    """Only the main thread can set signal handlers, so in any other the block just runs."""
    ran: list[bool] = []

    def run() -> None:
        with raise_on_sigterm():
            ran.append(True)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert ran == [True]


def _trainer(train: Any) -> SimpleNamespace:
    return SimpleNamespace(tracker=StatusTracker(), accelerator=SimpleNamespace(is_main_process=True), _train=train)


def _predictor(predict: Any) -> SimpleNamespace:
    return SimpleNamespace(tracker=StatusTracker(), accelerator=SimpleNamespace(is_main_process=True), _predict=predict)


def _fail() -> None:
    raise RuntimeError("loss is NaN")


def _terminate() -> None:
    os.kill(os.getpid(), signal.SIGTERM)
    pytest.fail("SIGTERM did not interrupt training")


def test_training_that_completes_ends_its_run_finished() -> None:
    """Training that returns closes the run as FINISHED."""
    trainer = _trainer(lambda: None)
    AccelerateDeNovoTrainer.train(cast(AccelerateDeNovoTrainer, trainer))
    assert trainer.tracker.statuses == ["FINISHED"]


def test_training_that_raises_ends_its_run_failed() -> None:
    """An exception in training closes the run as FAILED and still propagates."""
    trainer = _trainer(_fail)
    with pytest.raises(RuntimeError, match="NaN"):
        AccelerateDeNovoTrainer.train(cast(AccelerateDeNovoTrainer, trainer))
    assert trainer.tracker.statuses == ["FAILED"]


@SENDS_SIGTERM
def test_training_stopped_by_sigterm_ends_its_run_killed() -> None:
    """SIGTERM during training, as when a scheduler cancels the job, closes the run as KILLED and exits with 143."""
    trainer = _trainer(_terminate)
    with pytest.raises(TerminationSignal) as raised:
        AccelerateDeNovoTrainer.train(cast(AccelerateDeNovoTrainer, trainer))
    assert raised.value.code == 128 + signal.SIGTERM
    assert trainer.tracker.statuses == ["KILLED"]


def test_prediction_returns_its_result_and_ends_its_run_finished() -> None:
    """Prediction that completes returns the predictions and closes the run as FINISHED."""
    predictions = pl.DataFrame({"predictions": ["PEPTIDE"]})
    predictor = _predictor(lambda: predictions)
    assert AccelerateDeNovoPredictor.predict(cast(AccelerateDeNovoPredictor, predictor)) is predictions
    assert predictor.tracker.statuses == ["FINISHED"]


@SENDS_SIGTERM
def test_prediction_stopped_by_sigterm_ends_its_run_killed() -> None:
    """SIGTERM during prediction closes the run as KILLED."""
    predictor = _predictor(_terminate)
    with pytest.raises(TerminationSignal):
        AccelerateDeNovoPredictor.predict(cast(AccelerateDeNovoPredictor, predictor))
    assert predictor.tracker.statuses == ["KILLED"]
