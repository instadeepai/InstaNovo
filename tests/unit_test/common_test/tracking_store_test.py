"""MLFlowTracker against a real MLflow store: a SQLite database in a temporary directory."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import mlflow
import mlflow.tracking._tracking_service.utils as tracking_utils
import pandas as pd
import pytest
from datasets import Dataset, IterableDataset
from mlflow.tracking.client import MlflowClient

from instanovo.common.tracking import MLFlowTracker, create_tracker, log_started_manifest


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A SQLite tracking URI in `tmp_path`, with the default `./mlruns` artifact root there too."""
    monkeypatch.chdir(tmp_path)
    previous_uri = tracking_utils._tracking_uri
    with patch.dict(os.environ):
        for name in ("MLFLOW_TRACKING_URI", "MLFLOW_WORKSPACE", "VCS_AUTHOR_EMAIL", "MLFLOW_ENABLE_ASYNC_LOGGING"):
            os.environ.pop(name, None)
        yield f"sqlite:///{tmp_path}/mlflow.db"
        # set_tracking_uri(None) unsets the URI, which its annotation omits.
        mlflow.set_tracking_uri(previous_uri)  # ty: ignore[invalid-argument-type]


def _tracker(store: str, **kwargs: Any) -> MLFlowTracker:
    return MLFlowTracker(run_name="run", experiment_name="experiment", tracking_uri=store, log_system_metrics=False, **kwargs)


def _artifacts(client: MlflowClient, run_id: str, path: str | None = None) -> set[str]:
    found: set[str] = set()
    for info in client.list_artifacts(run_id, path):
        if info.is_dir:
            found |= _artifacts(client, run_id, info.path)
        else:
            found.add(info.path)
    return found


@pytest.mark.parametrize("status", ["FAILED", "KILLED"])
def test_a_run_ends_with_the_status_close_is_given(store: str, status: str) -> None:
    """A run closed as failed or killed is stored with that status, not as finished."""
    tracker = _tracker(store)
    tracker.close(status)

    assert MlflowClient(store).get_run(tracker.run_id).info.status == status


def test_close_rejects_a_status_mlflow_has_not_for_an_ended_run(store: str) -> None:
    """RUNNING is not an end state, so close refuses it and leaves the run open to be closed properly."""
    tracker = _tracker(store)
    with pytest.raises(ValueError, match="RUNNING"):
        tracker.close("RUNNING")
    tracker.close()

    assert MlflowClient(store).get_run(tracker.run_id).info.status == "FINISHED"


def test_metrics_params_and_tags_reach_the_store(store: str) -> None:
    """Metrics, flattened parameters and tags are stored with the run, which ends as finished."""
    tracker = _tracker(store, tags={"variant": "default"})
    tracker.log_scalar("train/loss", 0.5, step=1)
    tracker.log_scalar("train/loss", 0.25, step=2)
    tracker.log_param("seed", "7")
    tracker.log_params({"batch_size": 32})
    tracker.log_hparams({"model": {"layers": 2, "dims": [4, 8], "activation": None}, "path": Path("data")}, metrics={"final/accuracy": 0.9})
    tracker.close()

    client = MlflowClient(store)
    run = client.get_run(tracker.run_id)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "run"
    assert client.get_experiment(tracker.experiment_id).name == "experiment"
    assert run.data.tags["variant"] == "default"
    assert run.data.params == {
        "seed": "7",
        "batch_size": "32",
        "model.layers": "2",
        "model.dims": "[4, 8]",
        "model.activation": "None",
        "path": "data",
    }
    assert [(m.step, m.value) for m in client.get_metric_history(tracker.run_id, "train/loss")] == [(1, 0.5), (2, 0.25)]
    assert run.data.metrics["final/accuracy"] == 0.9


def test_artifacts_reach_the_store(store: str, tmp_path: Path) -> None:
    """Text, files, folders and figures are stored as artifacts, and logged figures are closed."""
    single = tmp_path / "notes.txt"
    single.write_text("notes")
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    figure = plt.figure()

    tracker = _tracker(store)
    tracker.log_text("configs/config.yaml", "lr: 0.1\n")
    tracker.log_artifact(str(single))
    tracker.log_artifact(str(folder), artifact_path="folder")
    tracker.log_figure("curve", figure, step=3)
    tracker.log_figure("summary", plt.figure())
    tracker.close()

    assert _artifacts(MlflowClient(store), tracker.run_id) == {
        "configs/config.yaml",
        "notes.txt",
        "folder/a.txt",
        "figures/curve_step_3.png",
        "figures/summary.png",
    }
    assert not plt.fignum_exists(figure.number)


def test_datasets_are_logged_as_inputs_and_counts(store: str) -> None:
    """Datasets from HuggingFace and evaluation are run inputs, every dataset's size is a metric."""
    data = Dataset.from_dict({"sequence": ["PEPTIDE", "ACDEK"], "precursor_charge": [2, 3]})
    evaluation = pd.DataFrame({"prediction": ["PEPTIDE", "ACDEK"], "target": ["PEPTIDE", "ACDEF"]})

    tracker = _tracker(store)
    tracker.log_hf_dataset(data, context="training", name="train_demo", source="data/train.parquet", num_samples=2)
    tracker.log_evaluation_dataset(evaluation, targets="target", predictions="prediction", dataset_name="demo")
    tracker.log_dataset(context="validation", name="valid_demo", source="data/valid.parquet", num_samples=5)
    tracker.close()

    run = MlflowClient(store).get_run(tracker.run_id)
    assert run.inputs is not None
    inputs = {d.dataset.name: {tag.value for tag in d.tags} for d in run.inputs.dataset_inputs}
    assert inputs == {"train_demo": {"training"}, "demo": {"evaluation"}}
    assert run.data.metrics["dataset.training.total_samples"] == 2
    assert run.data.metrics["dataset.validation.total_samples"] == 5
    assert run.data.params["dataset.validation.name"] == "valid_demo"
    assert run.data.params["dataset.validation.source"] == "data/valid.parquet"


def test_a_streaming_dataset_falls_back_to_its_metadata(store: str) -> None:
    """A streaming dataset, which MLflow cannot digest, is logged by name, source and size."""
    streaming = IterableDataset.from_generator(lambda: iter([{"sequence": "PEPTIDE"}]))

    tracker = _tracker(store)
    tracker.log_hf_dataset(streaming, context="training", name="train_stream", source="s3://bucket/train", num_samples=10)
    tracker.close()

    run = MlflowClient(store).get_run(tracker.run_id)
    assert run.data.params["dataset.training.name"] == "train_stream"
    assert run.data.params["dataset.training.source"] == "s3://bucket/train"
    assert run.data.metrics["dataset.training.total_samples"] == 10


def test_a_new_tracker_ends_the_active_run(store: str) -> None:
    """Starting a tracker ends the run another tracker left active."""
    first = _tracker(store)
    second = _tracker(store)
    second.close()

    client = MlflowClient(store)
    assert client.get_run(first.run_id).info.status == "FINISHED"
    assert first.run_id != second.run_id


def test_create_tracker_from_a_config(store: str) -> None:
    """`create_tracker` reads the store, tags and run name from the config."""
    tracker = create_tracker(
        {"mlflow_tracking_uri": store, "mlflow_experiment_name": "  ", "mlflow_log_system_metrics": False, "tags": {"arm": 1}},
        run_name="configured",
    )
    tracker.close()

    run = MlflowClient(store).get_run(tracker.run_id)
    assert run.data.tags["arm"] == "1"
    assert run.info.run_name == "configured"


def test_log_started_manifest(store: str, tmp_path: Path) -> None:
    """The manifest that `INSTANOVO_MANIFEST` names is logged as a parameter and an artifact."""
    manifests = tmp_path / "aichor_manifests"
    (manifests / "ablations").mkdir(parents=True)
    (manifests / "ablations" / "arm_a.yaml").write_text("kind: AIchorManifest\n")
    (manifests / "manifest.yaml").write_text("kind: other\n")

    tracker = _tracker(store)
    with patch.dict(os.environ, {"INSTANOVO_MANIFEST": "ablations/arm_a.yaml"}):
        log_started_manifest(tracker, manifests)
    tracker.close()

    client = MlflowClient(store)
    assert client.get_run(tracker.run_id).data.params["aichor_manifest"] == "ablations/arm_a.yaml"
    assert "configs/manifest.yaml" in _artifacts(client, tracker.run_id)
