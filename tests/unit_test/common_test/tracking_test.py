"""Tests for the experiment tracking module."""

import logging
import os
from pathlib import Path
from types import MethodType
from typing import Any, cast
from unittest.mock import MagicMock, patch

# Import the concrete mlflow.pytorch module (not the lazy `mlflow.pytorch` loader
# attribute) so TestLogModel patches the same object the production code resolves.
# Otherwise the patch target is order-dependent and `log_model` leaks through.
import mlflow.pytorch
import numpy as np
import pandas as pd
import polars as pl
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from instanovo.common.tracking import (
    MLFlowTracker,
    _apply_author_mlflow_token,
    _apply_mlflow_env_defaults,
    _mask_uri_userinfo,
    _numeric_values,
    _silence_mlflow_int_schema_warning,
    _to_peptide_string,
    create_tracker,
    recall_vs_training_figure,
    substitution_heatmap,
)
from instanovo.utils.git_utils import get_current_git_branch
from instanovo.utils.metrics import OVERALL_GROUP, Metrics, recall_against_training
from instanovo.utils.residues import ResidueSet


class TestGetCurrentGitBranch:
    """Tests for get_current_git_branch."""

    @patch.dict(os.environ, {"VCS_REF_NAME_SLUG": "149-mlflow"}, clear=False)
    def test_uses_vcs_ref_name_slug_env_var(self) -> None:
        """VCS_REF_NAME_SLUG (AIchor) takes priority over GitPython."""
        assert get_current_git_branch() == "149-mlflow"

    @patch.dict(os.environ, {"VCS_REF_NAME_SLUG": "feature-my-branch"}, clear=False)
    def test_returns_slug_as_is(self) -> None:
        """VCS_REF_NAME_SLUG is already slugified by AIchor."""
        assert get_current_git_branch() == "feature-my-branch"

    @patch.dict(os.environ, {"VCS_REF_NAME_SLUG": ""}, clear=False)
    def test_falls_back_to_gitpython_when_vcs_ref_name_slug_empty(self) -> None:
        """When VCS_REF_NAME_SLUG is empty, fall back to GitPython."""
        result = get_current_git_branch()
        assert result is None or isinstance(result, str)


class TestMLFlowTracker:
    """Tests for MLFlowTracker."""

    @patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}, clear=False)
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.set_workspace")
    def test_init(
        self,
        mock_set_workspace: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test MLFlowTracker initialization without a workspace."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run", experiment_name="test_exp")

        mock_set_tracking_uri.assert_called_once_with("sqlite:///mlflow.db")
        mock_set_workspace.assert_not_called()
        mock_set_experiment.assert_called_once_with("test_exp")
        mock_start_run.assert_called_once_with(run_name="test_run")
        assert tracker.run_id == "test-run-id"

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.log_metric")
    def test_log_scalar(
        self,
        mock_log_metric: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test logging scalar values."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker.log_scalar("train/loss", 0.5, step=100)

        mock_log_metric.assert_called_once_with(key="train/loss", value=0.5, step=100)

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_log_scalar_nan_raises(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test that logging NaN raises ValueError."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")

        with pytest.raises(ValueError, match="NaN value detected"):
            tracker.log_scalar("test/metric", float("nan"), step=1)

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.log_text")
    def test_log_text(
        self,
        mock_log_text: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test logging text values as artifact files."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker.log_text("test/text.txt", "hello world")

        mock_log_text.assert_called_once_with(text="hello world", artifact_file="test/text.txt")

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.log_param")
    def test_log_param(
        self,
        mock_log_param: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test logging run-level parameters."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker.log_param("git.commit_message", "fix: something (abc1234)")

        mock_log_param.assert_called_once_with(key="git.commit_message", value="fix: something (abc1234)")

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.log_params")
    def test_log_params(
        self,
        mock_log_params: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test logging multiple run-level parameters."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker.log_params({"dataset/validation/group.a": "s3://bucket/group_a", "dataset/validation/group.b": "s3://bucket/group_b"})

        mock_log_params.assert_called_once_with(
            {"dataset/validation/group.a": "s3://bucket/group_a", "dataset/validation/group.b": "s3://bucket/group_b"}
        )

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.log_params")
    def test_log_hparams(
        self,
        mock_log_params: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test logging hyperparameters."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker.log_hparams({"lr": 0.001, "batch_size": 32})

        mock_log_params.assert_called_once_with({"lr": 0.001, "batch_size": 32})

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.end_run")
    def test_close(
        self,
        mock_end_run: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test closing the tracker."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker.close()

        mock_end_run.assert_called_once()

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_log_mlflow_evaluation_logs_dataset_and_skips_artifacts(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """When log_artifacts=False, only the EvaluationDataset is logged, no artifact files are produced."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        data = pl.DataFrame(
            {
                "target": ["PEPTIDE", "AAAA"],
                "prediction": ["PEPTIDE", "AAAB"],
                "confidence": [0.9, 0.2],
            }
        )

        with (
            patch.object(MLFlowTracker, "log_evaluation_dataset") as mock_log_dataset,
            patch.object(MLFlowTracker, "_build_eval_artifacts") as mock_build,
        ):
            result = tracker.log_mlflow_evaluation(
                data=data,
                dataset_name="eval_set",
                context="predict_evaluation",
                log_artifacts=False,
            )

        assert result == {"artifacts": {}}
        mock_log_dataset.assert_called_once()
        mock_build.assert_not_called()

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_log_mlflow_evaluation_normalizes_list_rows(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """List-of-token rows are comma-joined before reaching downstream code."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "rid"
        mock_run.info.experiment_id = "eid"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        data = pl.DataFrame(
            {
                "target": [["N", "H", "G", "M", "H", "F", "R"], "PEPTIDE"],
                "prediction": [["N", "H", "M[UNIMOD:35]", "G"], "PEPTIDQ"],
            },
            schema={"target": pl.Object, "prediction": pl.Object},
        )

        captured: dict[str, pl.DataFrame] = {}

        def _capture(self: MLFlowTracker, data: pl.DataFrame, **_: object) -> None:
            captured["df"] = data

        with (
            patch.object(MLFlowTracker, "log_evaluation_dataset", _capture),
            patch.object(MLFlowTracker, "_build_eval_artifacts"),
        ):
            tracker.log_mlflow_evaluation(
                data=data,
                dataset_name="eval_set",
                context="train_validation",
                log_artifacts=False,
            )

        passed_df = captured["df"]
        assert passed_df["target"].to_list() == ["N,H,G,M,H,F,R", "PEPTIDE"]
        assert passed_df["prediction"].to_list() == ["N,H,M[UNIMOD:35],G", "PEPTIDQ"]

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_log_mlflow_evaluation_hands_mlflow_a_pandas_frame(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """A polars frame goes in, and MLflow's `from_pandas` gets the same rows as a pandas frame."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "rid"
        mock_run.info.experiment_id = "eid"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        tracker._mlflow = MagicMock()
        data = pl.DataFrame({"target": ["PEPTIDE", "AAAA"], "prediction": ["PEPTIDE", "AAAB"], "confidence": [0.9, 0.2]})

        with patch("mlflow.data.pandas_dataset.from_pandas") as mock_from_pandas:
            result = tracker.log_mlflow_evaluation(data=data, dataset_name="eval_set", context="predict_evaluation", log_artifacts=False)

        assert result == {"artifacts": {}}
        mock_from_pandas.assert_called_once()
        handed = mock_from_pandas.call_args.args[0]
        assert isinstance(handed, pd.DataFrame)
        assert handed.to_dict(orient="list") == data.to_dict(as_series=False)
        assert mock_from_pandas.call_args.kwargs["targets"] == "target"
        assert mock_from_pandas.call_args.kwargs["predictions"] == "prediction"
        tracker._mlflow.log_input.assert_called_once_with(mock_from_pandas.return_value, context="predict_evaluation")

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_log_mlflow_evaluation_returns_none_on_failure(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test artifact-building failures do not crash tracking."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test_run")
        data = pl.DataFrame({"target": ["PEPTIDE"], "prediction": ["PEPTIDQ"]})

        with (
            patch.object(MLFlowTracker, "log_evaluation_dataset"),
            patch.object(MLFlowTracker, "_build_eval_artifacts", side_effect=RuntimeError("boom")),
        ):
            result = tracker.log_mlflow_evaluation(
                data=data,
                dataset_name="eval_set",
                context="train_validation",
                log_artifacts=True,
            )

        assert result is None


class TestCreateTracker:
    """Tests for the create_tracker factory function."""

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_creates_mlflow_tracker(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test creating MLFlow tracker from config."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({"mlflow_tracking_uri": None})
        tracker = create_tracker(config, run_name="test")

        assert isinstance(tracker, MLFlowTracker)

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_dict_config(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test creating tracker from plain dict."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = {"mlflow_tracking_uri": None}
        tracker = create_tracker(config, run_name="test")

        assert isinstance(tracker, MLFlowTracker)

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_with_experiment_name(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Test creating tracker with custom experiment name."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({"mlflow_experiment_name": "custom_experiment"})
        tracker = create_tracker(config, run_name="test")

        mock_set_experiment.assert_called_once_with("custom_experiment")
        assert isinstance(tracker, MLFlowTracker)

    @patch("mlflow.set_workspace")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_with_experiment_name_and_workspace(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_set_workspace: MagicMock,
    ) -> None:
        """Workspace from config is applied (lowercased) before set_experiment."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({"mlflow_experiment_name": "custom_experiment", "mlflow_workspace": "InstaNovo"})
        tracker = create_tracker(config, run_name="test")

        mock_set_workspace.assert_called_once_with("instanovo")
        mock_set_experiment.assert_called_once_with("custom_experiment")
        assert isinstance(tracker, MLFlowTracker)

    @patch("instanovo.common.tracking.get_current_git_branch", return_value="149-mlflow")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_default_experiment_name_uses_git_branch(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_git_branch: MagicMock,
    ) -> None:
        """When mlflow_experiment_name is not set, use current git branch."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({})
        create_tracker(config, run_name="instanovo_26_02_25_07_48")

        mock_set_experiment.assert_called_once_with("149-mlflow")

    @patch("instanovo.common.tracking.get_current_git_branch", return_value="149-mlflow")
    @patch("mlflow.set_workspace")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_default_experiment_name_uses_git_branch_with_workspace(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_set_workspace: MagicMock,
        mock_git_branch: MagicMock,
    ) -> None:
        """Workspace is set independently, the experiment name is the bare branch."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({"mlflow_workspace": "InstaNovo"})
        create_tracker(config, run_name="instanovo_26_02_25_07_48")

        mock_set_workspace.assert_called_once_with("instanovo")
        mock_set_experiment.assert_called_once_with("149-mlflow")

    @patch("instanovo.common.tracking.get_current_git_branch", return_value=None)
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_default_experiment_name_fallback_to_run_name(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_git_branch: MagicMock,
    ) -> None:
        """When git branch cannot be determined, fall back to run_name."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({})
        create_tracker(config, run_name="my_run")

        mock_set_experiment.assert_called_once_with("my_run")

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.set_tags")
    def test_with_tags(
        self,
        mock_set_tags: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Tags supplied as a mapping are forwarded verbatim to mlflow.set_tags."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        config = DictConfig({"tags": {"variant": "default", "owner": "alice"}})
        tracker = create_tracker(config, run_name="test")

        mock_set_tags.assert_called_once_with({"variant": "default", "owner": "alice"})
        assert isinstance(tracker, MLFlowTracker)

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_legacy_list_tags_raise(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Legacy list-style tags raise with a migration hint."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_run.info.experiment_id = "test-exp-id"
        mock_start_run.return_value = mock_run

        with pytest.raises(TypeError, match="tags must be a mapping"):
            create_tracker(DictConfig({"tags": ["foo", "bar"]}), run_name="test")

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_auth_failure_raises(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """Auth failure on a remote URI fails fast (the legacy ./mlruns fallback was removed)."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_set_experiment.side_effect = Exception("401 Authentication required")

        with pytest.raises(Exception, match="401 Authentication required"):
            create_tracker(
                DictConfig({"mlflow_tracking_uri": "https://mlflow.example.com"}),
                run_name="test",
            )

        mock_start_run.assert_not_called()


class TestEphemeralTrackingURI:
    """Tests for the ``ephemeral`` tracking URI shortcut."""

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.get_experiment_by_name", return_value=None)
    @patch("mlflow.create_experiment")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    @patch("mlflow.end_run")
    def test_ephemeral_uri_creates_tempdir_and_cleans_up(
        self,
        mock_end_run: MagicMock,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_create_experiment: MagicMock,
        mock_get_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
    ) -> None:
        """``ephemeral`` URI provisions a tempdir and removes it on close."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        mock_run = MagicMock()
        mock_run.info.run_id = "rid"
        mock_run.info.experiment_id = "eid"
        mock_start_run.return_value = mock_run

        tracker = MLFlowTracker(run_name="test", tracking_uri="ephemeral")

        # set_tracking_uri received a SQLite URI whose database lives in a real tempdir.
        first_uri = mock_set_tracking_uri.call_args_list[0].args[0]
        assert first_uri.startswith("sqlite:///") and first_uri.endswith("/mlflow.db")
        tmp_path = os.path.dirname(first_uri.removeprefix("sqlite:///"))
        assert os.path.isdir(tmp_path)

        # The experiment's artifacts also live in the tempdir, not in ./mlruns.
        artifact_location = mock_create_experiment.call_args.kwargs["artifact_location"]
        assert artifact_location == Path(tmp_path, "artifacts").as_uri()

        tracker.close()

        assert not os.path.isdir(tmp_path)
        assert tracker._ephemeral_tracking_dir is None

    @pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="lists the open files through /proc")
    def test_close_closes_the_ephemeral_database(self) -> None:
        """Closing the tracker closes MLflow's connections to its temporary database.

        Windows can't delete an open file, so an open connection stopped every run there at
        `close` with `PermissionError: [WinError 32]`.
        """
        tracker = MLFlowTracker(run_name="test", tracking_uri="ephemeral")
        assert tracker._ephemeral_tracking_dir is not None
        directory = tracker._ephemeral_tracking_dir.name
        tracker.log_scalar("loss", 1.0, 0)

        tracker.close()

        def open_files() -> list[str]:
            files = []
            for fd in os.listdir("/proc/self/fd"):
                try:
                    files.append(os.readlink(f"/proc/self/fd/{fd}"))
                except OSError:
                    continue
            return files

        assert [path for path in open_files() if path.startswith(directory)] == []


class TestLogModel:
    """Tests for ``log_model`` model-registry integration."""

    def _make_tracker(self) -> MLFlowTracker:
        with (
            patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}, clear=False),
            patch("mlflow.set_tracking_uri"),
            patch("mlflow.set_experiment"),
            patch("mlflow.start_run") as mock_start_run,
            patch("mlflow.get_tracking_uri", return_value="sqlite:///mlflow.db"),
        ):
            mock_run = MagicMock()
            mock_run.info.run_id = "rid"
            mock_run.info.experiment_id = "eid"
            mock_start_run.return_value = mock_run
            return MLFlowTracker(run_name="test_run")

    @patch.object(mlflow.pytorch, "log_model")
    def test_log_model_happy_path(self, mock_log_model: MagicMock) -> None:
        """Successful log_model delegates to mlflow.pytorch.log_model with a clean copy."""
        import torch

        tracker = self._make_tracker()
        model = torch.nn.Linear(4, 2)

        tracker.log_model(model, artifact_path="model", registered_model_name="my-model")

        mock_log_model.assert_called_once()
        kwargs = mock_log_model.call_args.kwargs
        assert kwargs["name"] == "model"
        assert kwargs["registered_model_name"] == "my-model"

    @patch.object(mlflow.pytorch, "log_model")
    def test_log_model_strips_the_mixed_precision_wrapper(self, mock_log_model: MagicMock) -> None:
        """The logged model runs without Accelerate's autocast wrapper, the training model keeps it."""
        import torch
        from accelerate.utils import convert_outputs_to_fp32

        tracker = self._make_tracker()
        model = torch.nn.Linear(4, 2)
        # What `Accelerator.prepare` does to a model under mixed precision.
        model.__dict__["_original_forward"] = model.forward
        model.forward = MethodType(convert_outputs_to_fp32(torch.autocast("cpu")(model.forward.__func__)), model)

        tracker.log_model(model, artifact_path="model")

        logged = mock_log_model.call_args.args[0]
        assert "_original_forward" not in logged.__dict__
        assert logged.forward.__func__ is torch.nn.Linear.forward
        assert "_original_forward" in model.__dict__, "the training model was modified"
        x = torch.randn(3, 4)
        assert torch.equal(logged(x), torch.nn.functional.linear(x, model.weight, model.bias))

    @patch.object(mlflow.pytorch, "log_model")
    def test_log_model_logs_the_module_inside_torch_compile(self, mock_log_model: MagicMock) -> None:
        """A compiled model is logged as the plain module it wraps."""
        import torch

        tracker = self._make_tracker()

        tracker.log_model(cast(torch.nn.Module, torch.compile(torch.nn.Linear(4, 2))), artifact_path="model")

        assert type(mock_log_model.call_args.args[0]) is torch.nn.Linear

    @patch.object(mlflow.pytorch, "log_model", side_effect=RuntimeError("boom"))
    def test_log_model_falls_back_to_state_dict(self, mock_log_model: MagicMock) -> None:
        """When the full-model path fails, the state_dict is logged as an artifact instead."""
        import torch

        tracker = self._make_tracker()
        model = torch.nn.Linear(4, 2)

        with patch.object(tracker, "_mlflow") as mock_mlflow:
            tracker.log_model(model, artifact_path="model", registered_model_name="my-model")
            mock_mlflow.log_artifact.assert_called_once()
            (local_path,) = mock_mlflow.log_artifact.call_args.args
            assert local_path.endswith("model_state_dict.pt")


class TestMaskUriUserinfo:
    """Tests for the URI credential-masking helper."""

    def test_masks_user_and_password(self) -> None:
        """user:password@host is replaced with ***@host."""
        assert _mask_uri_userinfo("https://alice:secret@mlflow.example.com/p?x=1") == "https://***@mlflow.example.com/p?x=1"

    def test_masks_user_only(self) -> None:
        """user@host (no password) is also masked."""
        assert _mask_uri_userinfo("http://alice@mlflow.example.com:5000") == "http://***@mlflow.example.com:5000"

    def test_passthrough_when_no_credentials(self) -> None:
        """URI without embedded credentials is returned unchanged."""
        assert _mask_uri_userinfo("https://mlflow.example.com") == "https://mlflow.example.com"

    def test_passthrough_for_non_http(self) -> None:
        """sqlite://, file://, and other schemes are returned unchanged."""
        assert _mask_uri_userinfo("sqlite:///mlflow.db") == "sqlite:///mlflow.db"
        assert _mask_uri_userinfo("file:///tmp/mlflow") == "file:///tmp/mlflow"
        assert _mask_uri_userinfo("") == ""


class TestApplyAuthorMlflowToken:
    """Tests for the per-author MLflow PAT resolution.

    The prod MLflow server uses HTTP basic auth, with each user's full
    email as the username and a per-user personal access token (injected as
    ``{NAME}__MLFLOW_TOKEN``) as the password.
    """

    @patch.dict(os.environ, {}, clear=True)
    def test_no_op_when_no_author_email(self) -> None:
        """No VCS_AUTHOR_EMAIL → no env vars are touched."""
        _apply_author_mlflow_token()
        assert "MLFLOW_TRACKING_USERNAME" not in os.environ
        assert "MLFLOW_TRACKING_PASSWORD" not in os.environ

    @patch.dict(
        os.environ,
        {
            "VCS_AUTHOR_EMAIL": "alice@example.com",
            "ALICE__MLFLOW_TOKEN": "alice-token",
        },
        clear=True,
    )
    def test_installs_email_and_token_as_basic_auth(self) -> None:
        """ALICE__MLFLOW_TOKEN → password, full email → username."""
        _apply_author_mlflow_token()
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "alice@example.com"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "alice-token"
        assert "MLFLOW_TRACKING_TOKEN" not in os.environ

    @patch.dict(
        os.environ,
        {
            "VCS_AUTHOR_EMAIL": "bob@example.com",
            "BOB__MLFLOW_TOKEN": "bob-token",
            "ALICE__MLFLOW_TOKEN": "wrong-token",
        },
        clear=True,
    )
    def test_picks_authors_token_not_anothers(self) -> None:
        """Multiple per-user vars present — only the author's is picked."""
        _apply_author_mlflow_token()
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "bob@example.com"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "bob-token"

    @patch.dict(
        os.environ,
        {
            "VCS_AUTHOR_EMAIL": "a-b.c-d@example.com",
            "A_B_C_D__MLFLOW_TOKEN": "normalized-token",
        },
        clear=True,
    )
    def test_normalizes_dots_and_dashes(self) -> None:
        """Hyphens and dots in the local-part both become underscores, uppercased."""
        _apply_author_mlflow_token()
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "normalized-token"
        # Username is the full email, unchanged
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "a-b.c-d@example.com"

    @patch.dict(
        os.environ,
        {
            "VCS_AUTHOR_EMAIL": "alice@example.com",
            "ALICE__MLFLOW_TOKEN": "alice-token",
            "MLFLOW_TRACKING_USERNAME": "service-account",
            "MLFLOW_TRACKING_PASSWORD": "service-account-pw",
        },
        clear=True,
    )
    def test_overwrites_shared_service_account_credentials(self) -> None:
        """Shared service-account creds get replaced by the per-user pair."""
        _apply_author_mlflow_token()
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "alice@example.com"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "alice-token"

    @patch.dict(
        os.environ,
        {
            "VCS_AUTHOR_EMAIL": "alice@example.com",
            "ALICE__MLFLOW_TOKEN": "alice-token",
            "MLFLOW_TRACKING_TOKEN": "stale-bearer",
        },
        clear=True,
    )
    def test_clears_stale_bearer_token(self) -> None:
        """Any MLFLOW_TRACKING_TOKEN is cleared so basic auth wins cleanly."""
        _apply_author_mlflow_token()
        assert "MLFLOW_TRACKING_TOKEN" not in os.environ
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "alice-token"

    @patch.dict(
        os.environ,
        {"VCS_AUTHOR_EMAIL": "unknown@example.com"},
        clear=True,
    )
    def test_no_op_when_authors_var_missing(self) -> None:
        """Email is set but no matching token var → nothing is touched."""
        _apply_author_mlflow_token()
        assert "MLFLOW_TRACKING_USERNAME" not in os.environ
        assert "MLFLOW_TRACKING_PASSWORD" not in os.environ
        assert "MLFLOW_TRACKING_TOKEN" not in os.environ

    @patch.dict(
        os.environ,
        {
            "MLFLOW_TRACKING_USERNAME": "service-account",
            "MLFLOW_TRACKING_PASSWORD": "service-account-pw",
        },
        clear=True,
    )
    def test_no_author_email_preserves_existing_basic_auth(self) -> None:
        """Without VCS_AUTHOR_EMAIL we leave any shared credentials alone."""
        _apply_author_mlflow_token()
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "service-account"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "service-account-pw"


class TestToPeptideString:
    """Tests for the helper that normalizes peptide-column values to strings."""

    def test_plain_string_passes_through(self) -> None:
        """Already-stringified peptides are returned unchanged."""
        assert _to_peptide_string("NHGMHFR") == "NHGMHFR"
        assert _to_peptide_string("N,H,M[UNIMOD:35],G") == "N,H,M[UNIMOD:35],G"

    def test_list_is_comma_joined(self) -> None:
        """Lists of tokens become comma-joined, not stringified literally."""
        # The bug we're fixing: str(['N','H',...]) → "['N', 'H', ...]" which
        # would land as a literal residue-key lookup inside Metrics and raise
        # ConfigKeyError. The helper produces "N,H,G,M,H,F,R" instead.
        assert _to_peptide_string(["N", "H", "G", "M", "H", "F", "R"]) == "N,H,G,M,H,F,R"
        assert _to_peptide_string(("N", "H", "M[UNIMOD:35]")) == "N,H,M[UNIMOD:35]"

    def test_none_and_nan_become_empty(self) -> None:
        """None / NaN entries are normalized to '' to keep eval rows aligned."""
        import math

        assert _to_peptide_string(None) == ""
        assert _to_peptide_string(float("nan")) == ""
        assert _to_peptide_string(math.nan) == ""
        assert _to_peptide_string(np.float64("nan")) == ""
        assert _to_peptide_string(np.float32("nan")) == ""

    def test_other_values_are_stringified(self) -> None:
        """Numbers that are not NaN, and other objects, become their `str`."""
        assert _to_peptide_string(1.5) == "1.5"
        assert _to_peptide_string(np.float32(2.0)) == "2.0"
        assert _to_peptide_string(7) == "7"
        assert _to_peptide_string(np.array([1, 2])) == "[1 2]"

    def test_list_with_none_tokens_raises(self) -> None:
        """None inside a token list is unexpected and must raise loudly."""
        with pytest.raises(TypeError, match="None inside a peptide token list"):
            _to_peptide_string(["N", None, "G"])


class TestRunUrlLogging:
    """Tests that the clickable MLflow run/experiment URLs are logged correctly."""

    @patch("mlflow.set_workspace")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_url_includes_workspace_query_param(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_set_workspace: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """When a workspace is set, the logged URLs append ?workspace=<name>."""
        mock_get_uri.return_value = "https://mlflow.example.com/"
        mock_run = MagicMock()
        mock_run.info.run_id = "rid-123"
        mock_run.info.experiment_id = "eid-456"
        mock_start_run.return_value = mock_run

        with caplog.at_level("INFO", logger="instanovo.common.tracking"):
            MLFlowTracker(run_name="rname", workspace="instanovo")

        messages = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "MLFlow run URL:        https://mlflow.example.com/#/experiments/eid-456/runs/rid-123?workspace=instanovo" in messages
        assert "MLFlow experiment URL: https://mlflow.example.com/#/experiments/eid-456?workspace=instanovo" in messages

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_url_without_workspace_omits_query_param(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """No workspace → no trailing ?workspace= query string."""
        mock_get_uri.return_value = "https://mlflow.example.com/"
        mock_run = MagicMock()
        mock_run.info.run_id = "rid"
        mock_run.info.experiment_id = "eid"
        mock_start_run.return_value = mock_run

        with caplog.at_level("INFO", logger="instanovo.common.tracking"):
            MLFlowTracker(run_name="rname")

        messages = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "MLFlow run URL:        https://mlflow.example.com/#/experiments/eid/runs/rid" in messages
        assert "?workspace=" not in messages


class TestApplyMlflowEnvDefaults:
    """Tests for the MLflow runtime env-var bootstrap (async + retry headroom)."""

    @patch.dict(os.environ, {}, clear=True)
    def test_sets_defaults_when_unset(self) -> None:
        """All four MLflow knobs land in os.environ when none are pre-set."""
        _apply_mlflow_env_defaults()
        assert os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] == "True"
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "10"
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "300"
        assert os.environ["MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR"] == "2"

    @patch.dict(
        os.environ,
        {
            "MLFLOW_HTTP_REQUEST_TIMEOUT": "60",
            "MLFLOW_ENABLE_ASYNC_LOGGING": "False",
        },
        clear=True,
    )
    def test_does_not_overwrite_pre_set_values(self) -> None:
        """Caller-supplied values must take precedence over defaults."""
        _apply_mlflow_env_defaults()
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "60"
        assert os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] == "False"
        # Vars that weren't pre-set should pick up our defaults.
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "10"
        assert os.environ["MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR"] == "2"


class TestSilenceMlflowIntSchemaWarning:
    """Tests for the integer-schema-warning suppression."""

    def test_filter_matches_mlflow_hint(self) -> None:
        """The exact warning MLflow emits is suppressed, unrelated warnings still fire."""
        import warnings as _warnings

        _silence_mlflow_int_schema_warning()
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            # Re-apply inside the recorder so the filter is active.
            _silence_mlflow_int_schema_warning()
            _warnings.warn(
                "Hint: Inferred schema contains integer column(s). Integer columns in Python ...",
                UserWarning,
                stacklevel=1,
            )
            _warnings.warn("some other unrelated MLflow warning", UserWarning, stacklevel=1)

        messages = [str(w.message) for w in caught]
        assert not any("Inferred schema contains integer column" in m for m in messages)
        assert any("unrelated" in m for m in messages)


class TestMLFlowWorkspaceIsOptional:
    """Workspaces are optional: tracking must work both with and without one.

    On a remote server that does use them, omitting the workspace files the run under the launching
    user, which is only noticed at read time.
    """

    CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs"
    OPTIONAL_WORKSPACE_CONFIGS = ["instanovoplus", "instanovoplus_distill", "inference/v1.2.0", "inference/v1.3.0"]

    @pytest.fixture(autouse=True)
    def _no_ambient_workspace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ignore any ambient `MLFLOW_WORKSPACE` (CI exports one), tests needing a workspace set it explicitly."""
        monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)

    @pytest.mark.parametrize("config_name", OPTIONAL_WORKSPACE_CONFIGS)
    def test_shipped_configs_do_not_hardcode_a_workspace(self, config_name: str) -> None:
        """No shipped default may name a private workspace -- it would be meaningless to anyone outside it."""
        root, _, name = config_name.rpartition("/")
        with initialize_config_dir(config_dir=str(self.CONFIG_DIR / root), version_base=None):
            config = compose(config_name=name)
        assert "mlflow_workspace" in config, f"{config_name} should document the key even when unset"
        assert not config.mlflow_workspace, (
            f"{config_name} hardcodes mlflow_workspace={config.mlflow_workspace!r}. Workspaces are optional and "
            "deployment-specific, set MLFLOW_WORKSPACE in the environment instead of shipping a value."
        )

    @patch("mlflow.set_workspace")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_no_workspace_means_set_workspace_is_never_called(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_set_workspace: MagicMock,
    ) -> None:
        """The OSS path: tracking works and the workspace API is left entirely alone."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        run = MagicMock()
        run.info.run_id, run.info.experiment_id = "r", "e"
        mock_start_run.return_value = run

        tracker = create_tracker(DictConfig({"mlflow_tracking_uri": None}), run_name="test")

        assert isinstance(tracker, MLFlowTracker)
        mock_set_workspace.assert_not_called()

    @patch.dict(os.environ, {"MLFLOW_WORKSPACE": "InstaDeep_WS"}, clear=False)
    @patch("mlflow.set_workspace")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_env_var_supplies_the_workspace_and_is_lowercased(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_set_workspace: MagicMock,
    ) -> None:
        """How a deployment opts in without editing shipped YAML. Workspace names must be lowercase."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        run = MagicMock()
        run.info.run_id, run.info.experiment_id = "r", "e"
        mock_start_run.return_value = run

        create_tracker(DictConfig({"mlflow_tracking_uri": None}), run_name="test")

        mock_set_workspace.assert_called_once_with("instadeep_ws")

    @patch.dict(os.environ, {"MLFLOW_WORKSPACE": "from_env"}, clear=False)
    @patch("mlflow.set_workspace")
    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_env_var_overrides_the_config(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        mock_set_workspace: MagicMock,
    ) -> None:
        """Same precedence as MLFLOW_TRACKING_URI, so per-deployment overrides behave predictably."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        run = MagicMock()
        run.info.run_id, run.info.experiment_id = "r", "e"
        mock_start_run.return_value = run

        create_tracker(DictConfig({"mlflow_tracking_uri": None, "mlflow_workspace": "from_config"}), run_name="test")

        mock_set_workspace.assert_called_once_with("from_env")

    @patch("mlflow.set_tracking_uri")
    @patch("mlflow.set_experiment")
    @patch("mlflow.start_run")
    @patch("mlflow.get_tracking_uri")
    def test_local_store_without_workspace_does_not_warn(
        self,
        mock_get_uri: MagicMock,
        mock_start_run: MagicMock,
        mock_set_experiment: MagicMock,
        mock_set_tracking_uri: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The point of the whole change: running without workspaces must be silent, not nagged."""
        mock_get_uri.return_value = "sqlite:///mlflow.db"
        run = MagicMock()
        run.info.run_id, run.info.experiment_id = "r", "e"
        mock_start_run.return_value = run

        with caplog.at_level(logging.WARNING):
            create_tracker(DictConfig({"mlflow_tracking_uri": "sqlite:///mlflow.db"}), run_name="test")

        assert not any("workspace" in m.lower() for m in caplog.messages), (
            f"a local tracking store must not warn about workspaces; got {caplog.messages}"
        )


def _mlflow_mock(tracker: MLFlowTracker) -> MagicMock:
    """The MagicMock standing in for the tracker's mlflow module."""
    return cast(MagicMock, tracker._mlflow)


class TestResidueSubstitutions:
    """Logging the residue substitution table and its heatmap."""

    @staticmethod
    def _table(residue_set: ResidueSet) -> pl.DataFrame:
        return Metrics(residue_set).substitution_table(
            ["PEPTIDEK", "PEPTIDEK", "PEPKA"], ["PEPTLDEK", "PEPTDEK", "PEPQA"], ["human", "human", "yeast"]
        )

    @staticmethod
    def _tracker() -> MLFlowTracker:
        tracker = object.__new__(MLFlowTracker)
        tracker._mlflow = MagicMock()
        return tracker

    def test_tables_go_to_fixed_paths_and_rates_to_scalars(self, extended_residue_set: ResidueSet) -> None:
        """Both tables are overwritten at fixed paths, the rates are scalars at the step, overall and per group."""
        tracker = self._tracker()
        tracker.log_substitutions(self._table(extended_residue_set), prefix="eval", step=10)

        metrics = {call.kwargs["key"]: (call.kwargs["value"], call.kwargs["step"]) for call in _mlflow_mock(tracker).log_metric.call_args_list}
        assert metrics == {
            "eval/substitutions.i_to_l": (0.5, 10),
            "eval/substitutions.k_to_q": (1 / 3, 10),
            "eval_human/substitutions.i_to_l": (0.5, 10),
            "eval_human/substitutions.k_to_q": (0.0, 10),
            "eval_yeast/substitutions.k_to_q": (1.0, 10),
        }
        paths = [call.kwargs["artifact_file"] for call in _mlflow_mock(tracker).log_text.call_args_list]
        assert paths == ["evaluation/eval_residue_substitutions.csv", "evaluation/eval_residue_precision_recall.csv"]
        _mlflow_mock(tracker).log_figure.assert_not_called()

    def test_heatmap(self, extended_residue_set: ResidueSet) -> None:
        """The heatmap is one figure, a table without substitutions, or none, logs nothing."""
        tracker = self._tracker()
        tracker.log_substitution_heatmap(self._table(extended_residue_set), prefix="eval")
        tracker.log_substitution_heatmap(None, prefix="eval")
        tracker.log_substitution_heatmap(Metrics(extended_residue_set).substitution_table(["PEK"], ["PEK"]), prefix="eval")

        _mlflow_mock(tracker).log_figure.assert_called_once()
        assert _mlflow_mock(tracker).log_figure.call_args.args[1] == "figures/eval_residue_substitutions.png"

    def test_heatmap_picks_the_most_frequent_substitutions(self, extended_residue_set: ResidueSet) -> None:
        """Rows and columns are the residues of the top pairs, deletions and insertions last."""
        figure = substitution_heatmap(self._table(extended_residue_set), top=2)
        assert figure is not None
        ax = figure.axes[0]
        assert [label.get_text() for label in ax.get_yticklabels()] == ["I"]
        assert [label.get_text() for label in ax.get_xticklabels()] == ["L", "-"]
        assert substitution_heatmap(Metrics(extended_residue_set).substitution_table([], [])) is None


class TestRecallVsTraining:
    """Logging per-residue recall against training data, and its plot."""

    @staticmethod
    def _tracker() -> MLFlowTracker:
        tracker = object.__new__(MLFlowTracker)
        tracker._mlflow = MagicMock()
        return tracker

    @staticmethod
    def _tables() -> tuple[pl.DataFrame, pl.DataFrame]:
        residues = ["A", "C", "D", "E", "F", "G", "M[UNIMOD:35]"]
        spectra = [10**3, 10**4, 10**5, 10**6, 10**7, 10**5, 10**4]
        sites = [1000, 1000, 1000, 1000, 1000, 1000, 5]
        recall = [0.5, 0.6, 0.7, 0.8, 0.9, 0.2, 0.0]
        precision_recall = pl.DataFrame(
            {
                "group": [OVERALL_GROUP] * 7,
                "residue": residues,
                "n_target": sites,
                "n_correct": [round(n * r) for n, r in zip(sites, recall, strict=True)],
                "recall": recall,
            }
        )
        counts = pl.DataFrame({"residue": residues, "spectra": spectra, "peptides": [s // 10 for s in spectra]})
        return precision_recall, counts

    def test_counts_table(self) -> None:
        """The training counts go to one fixed path."""
        tracker = self._tracker()
        tracker.log_train_residue_counts(self._tables()[1])
        assert _mlflow_mock(tracker).log_text.call_args.kwargs["artifact_file"] == "evaluation/train_residue_counts.csv"

    def test_table_and_scalars(self) -> None:
        """The table goes to a fixed path and the summary to scalars at the step."""
        tracker = self._tracker()
        table = tracker.log_recall_vs_training(*self._tables(), prefix="eval", step=7)

        keys = {call.kwargs["key"] for call in _mlflow_mock(tracker).log_metric.call_args_list}
        assert keys == {f"eval/recall_vs_training.{name}" for name in ("residues", "above_trend", "below_trend", "spearman")}
        assert {call.kwargs["step"] for call in _mlflow_mock(tracker).log_metric.call_args_list} == {7}
        assert _mlflow_mock(tracker).log_text.call_args.kwargs["artifact_file"] == "evaluation/eval_recall_vs_training.csv"
        assert table.height == 7

    def test_figure(self) -> None:
        """One figure, labelling the largest outliers first and never a residue with too few sites, an empty table, or none, logs nothing."""
        table = recall_against_training(*self._tables())
        figure = recall_vs_training_figure(table, suppressed={"M[UNIMOD:35]"}, max_labels=1)
        assert figure is not None
        assert {text.get_text() for text in figure.axes[0].texts} == {"G"}
        figure = recall_vs_training_figure(table)
        assert figure is not None
        assert "M[UNIMOD:35]" not in {text.get_text() for text in figure.axes[0].texts}

        tracker = self._tracker()
        tracker.log_recall_vs_training_figure(table, prefix="predict")
        tracker.log_recall_vs_training_figure(None, prefix="predict")
        tracker.log_recall_vs_training_figure(table.head(0), prefix="predict")
        _mlflow_mock(tracker).log_figure.assert_called_once()
        assert _mlflow_mock(tracker).log_figure.call_args.args[1] == "figures/predict_recall_vs_training.png"


def _artifact_frame() -> pl.DataFrame:
    """Three scored predictions, one wrong, with distinct confidences."""
    return pl.DataFrame(
        {
            "target": ["PEPTIDE", "PEPTIDE", "PEPTIDE"],
            "prediction": ["PEPTIDE", "PEPTLDE", "PEPTIDEK"],
            "confidence": [0.9, 0.6, 0.2],
        }
    )


def _build_artifacts(tmp_path: Path, data: pl.DataFrame, peptide_metrics: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    tracker = MLFlowTracker.__new__(MLFlowTracker)
    tracker._build_eval_artifacts(data, str(tmp_path), "target", "prediction", "confidence", "delta_mass_ppm", peptide_metrics, out)
    return out


def test_pr_curve_needs_the_run_metrics(tmp_path: Path) -> None:
    """Without a Metrics object there is no PR curve, rather than one from a different matching rule."""
    out = _build_artifacts(tmp_path, _artifact_frame(), peptide_metrics=None)

    assert "peptide_pr_curve" not in out
    assert "confidence_histogram" in out


def test_pr_curve_uses_the_run_metrics(tmp_path: Path, extended_residue_set: ResidueSet) -> None:
    """With a Metrics object the curve is drawn from its precision and recall."""
    metrics = MagicMock(wraps=Metrics(extended_residue_set))

    out = _build_artifacts(tmp_path, _artifact_frame(), peptide_metrics=metrics)

    assert "peptide_pr_curve" in out
    assert metrics.compute_precision_recall.call_count == 20


def test_pr_curve_with_rows_without_a_confidence(tmp_path: Path, extended_residue_set: ResidueSet) -> None:
    """A row with no confidence (NaN) is never kept by a threshold, it must not drop the whole curve."""
    data = pl.concat([_artifact_frame(), pl.DataFrame({"target": ["PEPTIDE"], "prediction": [None], "confidence": [float("nan")]})])
    metrics = MagicMock(wraps=Metrics(extended_residue_set))

    out = _build_artifacts(tmp_path, data, peptide_metrics=metrics)

    assert "peptide_pr_curve" in out
    targets, _, confidence, _ = metrics.compute_precision_recall.call_args.args
    assert len(confidence) == len(targets) == 4


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["0.5", "abc", None, " 2", "1e3", "nan", ""], [0.5, None, None, 2.0, 1000.0, float("nan"), None]),
        ([0.5, None, float("nan")], [0.5, None, float("nan")]),
        ([1, 2, None], [1.0, 2.0, None]),
    ],
)
def test_numeric_values_coerce_like_pandas(values: list[Any], expected: list[float | None]) -> None:
    """A value that is not a number becomes null, a NaN stays NaN, and the rest are floats, as `pd.to_numeric(errors="coerce")` gives."""
    result = _numeric_values(pl.Series(values))

    assert result.dtype == pl.Float64
    coerced = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce")
    for got, want, reference in zip(result.to_list(), expected, coerced.tolist(), strict=True):
        if want is None:
            assert got is None
            assert np.isnan(reference)
        elif np.isnan(want):
            assert np.isnan(got)
            assert np.isnan(reference)
        else:
            assert got == want == reference


def test_artifacts_skip_values_that_are_not_numbers(tmp_path: Path) -> None:
    """Strings, None and NaN in the confidence and delta-mass columns are left out of the histograms."""
    data = pl.DataFrame(
        {
            "target": ["PEPTIDE"] * 5,
            "prediction": ["PEPTIDE", "PEPTLDE", "PEPTIDE", "PEPTIDE", "PEPTIDEK"],
            "confidence": ["0.9", "0.6", "abc", None, "nan"],
            "delta_mass_ppm": [1.0, None, float("nan"), -2.0, 3.0],
        }
    )
    with patch("matplotlib.axes.Axes.hist", autospec=True) as hist:
        out = _build_artifacts(tmp_path, data, peptide_metrics=None)

    assert {"confidence_histogram", "delta_mass_distribution", "top_error_samples"} <= out.keys()
    plotted = [list(call.args[1]) for call in hist.call_args_list]
    assert plotted == [[0.9, 0.6], [1.0, -2.0, 3.0]]
    errors = pl.read_csv(out["top_error_samples"])
    assert errors["prediction"].to_list() == ["PEPTLDE", "PEPTIDEK"]


def test_artifacts_without_numbers_skip_the_histograms(tmp_path: Path) -> None:
    """A confidence or delta-mass column with no number in it draws no histogram."""
    data = pl.DataFrame(
        {
            "target": ["PEPTIDE", "PEPTIDE"],
            "prediction": ["PEPTIDE", "PEPTIDE"],
            "confidence": ["abc", None],
            "delta_mass_ppm": [float("nan"), None],
        }
    )

    assert _build_artifacts(tmp_path, data, peptide_metrics=None) == {}
