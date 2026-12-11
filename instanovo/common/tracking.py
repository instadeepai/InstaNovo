"""Experiment tracking module for InstaNovo.

This module provides MLFlow-based experiment tracking for training runs,
including metrics, parameters, artifacts, datasets, and models.

Params vs tags
--------------
MLflow exposes two run-level key/value stores that are easy to confuse. They
have different intents:

- **Params** (``log_param`` / ``log_params`` / ``log_hparams``): the inputs
  that produced the run — hyperparameters, dataset paths, seeds, model
  config. Logged once per key, immutable afterwards. Use these when the
  value is something you'd want a future reader to vary if reproducing the
  experiment.
- **Tags** (``mlflow.set_tags`` via the ``tags`` constructor argument): free
  post-hoc metadata for filtering and grouping in the MLflow UI — variant
  labels, owners, ticket IDs, "this is the run we shipped", etc. Mutable
  and ad-hoc. Use these when the value is descriptive but doesn't define
  the experiment.

See https://stackoverflow.com/a/72499899 for the canonical short summary.

Example usage:
    from instanovo.common.tracking import create_tracker

    # Create tracker from config
    tracker = create_tracker(config, run_name="my_experiment")

    # Log metrics
    tracker.log_scalar("train/loss", 0.5, step=100)

    # Log hyperparameters
    tracker.log_hparams({"learning_rate": 0.001, "batch_size": 32})

    # Close when done
    tracker.close()
"""

from __future__ import annotations

import math
import os
import signal
import sys
import tempfile
import threading
import traceback
import warnings
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import polars as pl
import torch.nn as nn
from omegaconf import DictConfig

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.evaluation_tables import evaluation_scalars, plot_calibration
from instanovo.utils.git_utils import get_current_git_branch
from instanovo.utils.metric_keys import metric_key
from instanovo.utils.metrics import (
    OVERALL_GROUP,
    RECALL_TREND_MIN_SITES,
    SUBSTITUTION_GAP,
    confusion_rates,
    recall_against_training,
    recall_training_summary,
    residue_precision_recall,
)

if TYPE_CHECKING:
    import polars as pl
    from matplotlib.figure import Figure

logger = ColorLog(console, __name__).logger


def _apply_author_mlflow_token() -> None:
    """Apply the per-author MLflow personal access token from the environment.

    AIchor injects a per-user MLflow personal access token (PAT) for each
    colleague as a ``{NAME}__MLFLOW_TOKEN`` env var derived from the commit
    author's email (e.g. ``ALICE__MLFLOW_TOKEN``, ``BOB__MLFLOW_TOKEN``). The
    prod MLflow server uses HTTP basic auth, with the user's full email as
    the username and the PAT as the password — so we install the PAT as
    ``MLFLOW_TRACKING_PASSWORD`` and ``VCS_AUTHOR_EMAIL`` as
    ``MLFLOW_TRACKING_USERNAME``, overwriting any shared service-account
    credentials the platform may also have injected.

    No-op when ``VCS_AUTHOR_EMAIL`` is unset (i.e. running locally) or when
    the corresponding ``{NAME}__MLFLOW_TOKEN`` env var isn't present.
    """
    author_email = os.environ.get("VCS_AUTHOR_EMAIL")
    if not author_email:
        return
    local_part = author_email.split("@", 1)[0]
    name = local_part.replace("-", "_").replace(".", "_").upper()
    var = f"{name}__MLFLOW_TOKEN"
    token = os.environ.get(var)
    if not token:
        logger.warning(f"MLflow token env var {var} not set; remote auth will likely fall back to any shared credentials")
        return
    os.environ["MLFLOW_TRACKING_USERNAME"] = author_email
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    os.environ.pop("MLFLOW_TRACKING_TOKEN", None)
    logger.info(f"Using MLflow basic-auth credentials from {var} for {author_email}")


def _apply_mlflow_env_defaults() -> None:
    """Apply our MLflow runtime defaults: async logging + extra retry headroom.

    Async logging moves log_metric / log_param / set_tag calls onto a
    background queue so the training loop doesn't block waiting for the
    tracking server (validated end-to-end in the async-vs-sync comparison
    on 149-mlflow-async — roughly 10% faster steady-state and qualitatively
    insulates training from server retries).

    Larger retry/backoff/timeout values let each call ride out the kind of
    short outages we've been seeing in the prod workspaces deployment
    instead of crashing the run at the first probe.

    Each variable is only set when missing so anything supplied by the
    platform/user still wins.

    - ``MLFLOW_ENABLE_ASYNC_LOGGING=True``      — buffer logs on a background thread.
    - ``MLFLOW_HTTP_REQUEST_MAX_RETRIES=10``    — retry budget per call.
    - ``MLFLOW_HTTP_REQUEST_TIMEOUT=300``       — per-attempt timeout in seconds.
    - ``MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=2``  — exponential backoff base.

    Together these give a single MLflow call ~17 minutes of cumulative
    retry/backoff before raising — long enough for typical server hiccups
    we've observed in the prod workspaces deployment.
    """
    defaults = {
        "MLFLOW_ENABLE_ASYNC_LOGGING": "True",
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "10",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": "300",
        "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "2",
    }
    applied = []
    for key, value in defaults.items():
        if key not in os.environ:
            os.environ[key] = value
            applied.append(key)
    if applied:
        logger.info(f"Applied MLflow env defaults for: {', '.join(applied)}")


def _silence_mlflow_int_schema_warning() -> None:
    """Suppress MLflow's hint about integer columns in inferred schemas.

    When we hand an InstaNovo HuggingFace Dataset (with integer columns like
    ``peptide_length`` / ``precursor_charge``) to ``mlflow.data.from_pandas``
    or ``from_huggingface``, MLflow emits a ``UserWarning`` warning:

        Hint: Inferred schema contains integer column(s). Integer columns
        in Python cannot represent missing values...

    The hint is only relevant when *inference-time* data could have missing
    integer values, which doesn't apply to our validation/evaluation
    datasets where those columns are always populated. The filter is
    pinned to the exact message prefix so other MLflow warnings still
    surface.
    """
    warnings.filterwarnings(
        "ignore",
        message=r"Hint: Inferred schema contains integer column\(s\).*",
        category=UserWarning,
    )


def _to_peptide_string(value: Any) -> str:
    """Coerce a per-row peptide value to the string form Metrics expects.

    Trainer/predictor pass peptides as either plain strings (``"NHGMHFR"`` or
    ``"N,H,M[UNIMOD:35],G,..."``) or as lists of tokens (``["N","H","G",...]``).
    ``Metrics.compute_precision_recall`` splits on commas when present and on
    characters otherwise, so emit comma-joined form for list/tuple inputs
    instead of letting ``str([...])`` produce the literal ``"['N','H',...]"``
    that triggers ``ConfigKeyError`` inside the residues lookup.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        for token in value:
            if token is None:
                raise TypeError(
                    "Encountered None inside a peptide token list, expected each token to be a "
                    "non-None string. Check the upstream decoder/predictions_to_df output."
                )
        return ",".join(str(token) for token in value)
    if _is_nan(value):
        return ""
    return str(value)


def _is_nan(value: Any) -> bool:
    """Return whether ``value`` is a float NaN, a Python float or a numpy floating scalar."""
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def _numeric_values(series: pl.Series) -> pl.Series:
    """Return ``series`` as Float64, with null for each value that is not a number.

    Strings are parsed after stripping surrounding whitespace, so ``" 2"`` gives 2.0 and
    ``"abc"`` gives null. A NaN stays NaN.
    """
    if series.dtype == pl.String:
        series = series.str.strip_chars()
    return series.cast(pl.Float64, strict=False)


def _mask_uri_userinfo(uri: str) -> str:
    """Return ``uri`` with any embedded ``user:password@`` replaced by ``***@``.

    Only http/https URIs are masked, other schemes (sqlite://, file://, ...)
    are returned unchanged.
    """
    if not uri or not uri.startswith(("http://", "https://")):
        return uri
    try:
        parts = urlsplit(uri)
    except ValueError:
        return uri
    if not parts.username and not parts.password:
        return uri
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))


def substitution_heatmap(table: pl.DataFrame, top: int = 20) -> Figure | None:
    """Draw the most frequent substitutions, insertions and deletions over every prediction.

    Rows are the target residues and columns the predicted residues of the `top` most frequent
    pairs of different tokens. Each cell is coloured by the fraction of the target residue's
    occurrences predicted as that column, and labelled with its count. Identical pairs are blank.

    Args:
        table: A table from `Metrics.substitution_table`.
        top: How many of the most frequent pairs pick the rows and columns.

    Returns:
        The figure, or None when every pair is identical.
    """
    import polars as pl
    from matplotlib.figure import Figure

    overall = table.filter(pl.col("group") == OVERALL_GROUP)
    errors = overall.filter(pl.col("target") != pl.col("predicted")).sort(["count", "target", "predicted"], descending=[True, False, False]).head(top)
    if errors.is_empty():
        return None

    def gap_last(token: str) -> tuple[bool, str]:
        return token == SUBSTITUTION_GAP, token

    targets = sorted(set(errors["target"]), key=gap_last)
    predicted = sorted(set(errors["predicted"]), key=gap_last)
    totals = dict(overall.group_by("target").agg(pl.col("count").sum()).iter_rows())
    counts = {(t, p): c for t, p, c in overall.select("target", "predicted", "count").iter_rows()}
    count_grid = np.array([[0 if t == p else counts.get((t, p), 0) for p in predicted] for t in targets])
    rate_grid = np.ma.masked_equal(count_grid / np.array([[totals[t]] for t in targets]), 0)

    fig = Figure(figsize=(1.5 + 0.55 * len(predicted), 1.0 + 0.45 * len(targets)))
    ax = fig.subplots()
    image = ax.imshow(rate_grid, cmap="Blues", vmin=0, aspect="auto")
    vmax = float(rate_grid.max())
    for row, col in zip(*np.nonzero(count_grid), strict=True):
        ax.text(
            col,
            row,
            f"{count_grid[row, col]:,}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if rate_grid[row, col] > 0.6 * vmax else "black",
        )
    ax.set_xticks(range(len(predicted)), predicted, rotation=90, fontsize=8)
    ax.set_yticks(range(len(targets)), targets, fontsize=8)
    ax.set_xlabel(f"predicted ({SUBSTITUTION_GAP} = insertion)")
    ax.set_ylabel(f"target ({SUBSTITUTION_GAP} = deletion)")
    ax.set_title(f"Top {len(errors)} residue substitutions")
    fig.colorbar(image, ax=ax, label="fraction of target residue")
    fig.tight_layout()
    return fig


def recall_vs_training_figure(table: pl.DataFrame, suppressed: Collection[str] = (), max_labels: int = 15) -> Figure | None:
    """Draw each residue's recall against the training spectra that carry it.

    Plain amino acids, kept modifications and suppressed modifications have their own colours.
    Residues with fewer than `RECALL_TREND_MIN_SITES` target sites are hollow. The grey line is
    the trend of `recall_against_training`, and the residues farthest above or below it are
    labelled, at most `max_labels`, skipping any label that would overlap another.

    Args:
        table: A table from `recall_against_training`.
        suppressed: The residues suppressed at decoding.
        max_labels: How many outliers to label at most.

    Returns:
        The figure, or None when no residue has a target site.
    """
    import polars as pl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    if table.is_empty():
        return None
    ink, muted, grid, base, surface = "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    colours = {"plain": "#1baf7a", "kept": "#2a78d6", "suppressed": "#eb6834"}

    def kind(residue: str) -> str:
        if residue in suppressed:
            return "suppressed"
        return "plain" if residue.isalpha() and len(residue) == 1 else "kept"

    rows = table.with_columns(pl.max_horizontal(pl.col("spectra"), pl.lit(1)).alias("x"))
    fig = Figure(figsize=(11, 7), facecolor=surface)
    FigureCanvasAgg(fig)  # Labels are placed by their drawn extents, see below.
    ax = fig.subplots()
    ax.set_facecolor(surface)
    trend = rows.filter(pl.col("trend").is_not_null()).sort("x")
    if not trend.is_empty():
        ax.plot(trend["x"].to_list(), trend["trend"].to_list(), color=base, linewidth=2, zorder=1)
    for residue, x, recall, sites in rows.select("residue", "x", "recall", "n_target").iter_rows():
        colour = colours[kind(residue)]
        enough = sites >= RECALL_TREND_MIN_SITES
        ax.scatter(
            x,
            recall,
            s=46 if enough else 30,
            facecolor=colour if enough else surface,
            edgecolor=surface if enough else colour,
            linewidth=1.0 if enough else 1.4,
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("training spectra carrying the residue (log scale)", color=ink, fontsize=9)
    ax.set_ylabel("recall", color=ink, fontsize=9)
    ax.grid(color=grid, linewidth=0.6, zorder=0)
    ax.tick_params(colors=muted, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(base)

    summary = recall_training_summary(table)
    spearman = f"Spearman {summary['spearman']:.2f}, " if "spearman" in summary else ""
    ax.set_title(
        f"Recall per residue against training data\n{spearman}{int(summary['above_trend'])} residues above the trend and "
        f"{int(summary['below_trend'])} below, of {int(summary['residues'])} with ≥ {RECALL_TREND_MIN_SITES} sites",
        loc="left",
        fontsize=10,
        color=ink,
    )
    legend = [
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=colours[k], markeredgecolor=surface, label=label)
        for k, label in (("plain", "plain amino acid"), ("kept", "modification"), ("suppressed", "modification, suppressed"))
    ]
    legend.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=6,
            markerfacecolor=surface,
            markeredgecolor=muted,
            label=f"hollow: < {RECALL_TREND_MIN_SITES} sites",
        )
    )
    legend_box = ax.legend(handles=legend, loc="lower right", frameon=False, fontsize=8, labelcolor=ink)

    # Label the largest outliers, trying a few offsets each and skipping labels that would overlap.
    outliers = (
        rows.filter(pl.col("position").is_in(["above", "below"]))
        .with_columns((pl.col("recall") - pl.col("trend")).abs().alias("distance"))
        .sort("distance", descending=True)
        .head(max_labels)
    )
    # Text extents need a drawn figure, get_window_extent then measures with the figure's renderer.
    fig.canvas.draw()
    placed = [legend_box.get_window_extent()]
    for residue, x, recall in outliers.select("residue", "x", "recall").iter_rows():
        for dx, dy in ((8, 0), (-8, 0), (8, 10), (-8, 10), (8, -10), (-8, -10)):
            note = ax.annotate(
                residue,
                (x, recall),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8,
                color=ink,
                ha="left" if dx > 0 else "right",
                va="center",
            )
            box = note.get_window_extent()
            if not any(box.overlaps(other) for other in placed) and ax.get_window_extent().contains(box.x0, box.y0):
                placed.append(box)
                break
            note.remove()
    fig.tight_layout()
    return fig


# MLflow's statuses for a run that has ended.
RUN_STATUSES = ("FINISHED", "FAILED", "KILLED")


class TerminationSignal(SystemExit):
    """Raised in the main thread when the process receives SIGTERM, which is how a scheduler cancels a job.

    As a SystemExit it passes through `except Exception` handlers, and `finally` blocks run on its way out. The exit
    code is 128 plus the signal number, as for a process the signal had killed.
    """

    def __init__(self, signum: int) -> None:
        super().__init__(128 + signum)
        self.signum = signum


def run_status(error: BaseException | None) -> str:
    """The MLflow status of a run that ends with `error` propagating, or normally when `error` is None.

    Args:
        error: The exception ending the run, None when the run completes.

    Returns:
        FINISHED for a completed run, KILLED for one stopped by SIGTERM or Ctrl-C, FAILED for any other exception.
    """
    if error is None:
        return "FINISHED"
    if isinstance(error, (KeyboardInterrupt, TerminationSignal)):
        return "KILLED"
    return "FAILED"


@contextmanager
def raise_on_sigterm() -> Generator[None]:
    """Turn SIGTERM into a `TerminationSignal` while the block runs, then restore the previous handler.

    Python's default for SIGTERM ends the process at once and skips `finally` blocks, so an MLflow run stays
    RUNNING. A process can only set signal handlers from its main thread, elsewhere this does nothing.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, _frame: object) -> None:
        logger.warning(f"Received {signal.Signals(signum).name}, stopping.")
        raise TerminationSignal(signum)

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _close_mlflow_database(uri: str) -> None:
    """Close the connections MLflow keeps open to the database at ``uri``.

    MLflow's tracking and model registry stores each keep one SQLAlchemy engine per database for the
    life of the process. The engine's pooled connections hold a SQLite file open, and Windows can't
    delete an open file.

    Args:
        uri: The tracking URI, such as ``sqlite:///path/to/mlflow.db``.
    """
    from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as RegistryStore
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore as TrackingStore

    for store in (TrackingStore, RegistryStore):
        engine = getattr(store, "_engine_map", {}).pop(uri, None)
        if engine is not None:
            engine.dispose()


class MLFlowTracker:
    """MLFlow experiment tracker.

    Provides comprehensive experiment tracking including metrics, parameters,
    artifacts, datasets, models, and system metrics.
    """

    def __init__(
        self,
        run_name: str,
        experiment_name: str | None = None,
        tracking_uri: str | None = None,
        workspace: str | None = None,
        tags: dict[str, str] | None = None,
        log_system_metrics: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize MLFlow tracker.

        Args:
            run_name: Name for the MLFlow run
            experiment_name: Optional experiment name (defaults to run_name)
            tracking_uri: Optional MLFlow tracking URI. Defaults to
                ``sqlite:///mlflow.db`` (local SQLite database) when unset.
                The legacy filesystem backend (``./mlruns``) is no longer
                supported — see https://github.com/mlflow/mlflow/issues/18534.
            workspace: Optional MLFlow workspace (lowercase). When set, the
                experiment is created inside this workspace via
                ``mlflow.set_workspace``.
            tags: Optional mapping of tag name to value applied to the run.
                Tags are descriptive metadata used for filtering/grouping in
                the MLflow UI, use ``log_param``/``log_hparams`` for the
                hyperparameters that *produce* the run. See the module
                docstring for the params vs tags distinction.
            log_system_metrics: Whether to log system metrics (GPU, CPU, memory)
            **kwargs: Additional arguments (ignored)
        """
        try:
            import mlflow

            self._mlflow = mlflow
        except ImportError as e:
            raise ImportError("MLFlow is not installed. Install it with: pip install mlflow") from e

        # On AIchor, resolve the commit author's MLflow token and copy it into
        # MLFLOW_TRACKING_TOKEN before any MLflow call so the SDK picks up
        # bearer-token auth instead of failing back to local.
        _apply_author_mlflow_token()
        # Turn on async logging + raise the retry/backoff budget so the
        # training loop doesn't block on a flaky tracking server and a
        # transient hiccup at the first MLflow probe doesn't kill the run.
        _apply_mlflow_env_defaults()
        # Squelch the (informational) integer-schema hint MLflow emits on
        # every from_pandas / from_huggingface call.
        _silence_mlflow_int_schema_warning()

        self._ephemeral_tracking_dir: tempfile.TemporaryDirectory[str] | None = None

        # Ensure we can safely create a new run in long-lived processes/tests.
        # Do this before potentially changing tracking URI, to avoid ending runs
        # against the wrong backend.
        active_run = mlflow.active_run()
        if active_run is not None:
            try:
                logger.warning(f"Ending existing active MLFlow run before starting a new one: {active_run.info.run_id}")
                mlflow.end_run()
            except Exception as e:
                logger.warning(f"Failed to end existing active MLFlow run: {e}")

        # Configure tracking URI
        effective_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
        if isinstance(effective_uri, str) and effective_uri.strip().lower() == "ephemeral":
            # If a file is still open, Windows refuses to delete it. Leaving the directory behind
            # then is better than failing a run that has finished.
            self._ephemeral_tracking_dir = tempfile.TemporaryDirectory(prefix="instanovo-mlflow-", ignore_cleanup_errors=True)
            effective_uri = f"sqlite:///{self._ephemeral_tracking_dir.name}/mlflow.db"
            self._ephemeral_tracking_uri = effective_uri
            logger.info(f"MLFlow tracking URI set to ephemeral local store: {effective_uri}")

        if not effective_uri:
            # Default to a local SQLite database backend. The legacy filesystem
            # backend (./mlruns) is deprecated upstream — see
            # https://github.com/mlflow/mlflow/issues/18534.
            effective_uri = "sqlite:///mlflow.db"

        mlflow.set_tracking_uri(effective_uri)
        logger.info(f"MLFlow tracking URI set to {_mask_uri_userinfo(effective_uri)}")

        # Check authentication for remote URIs
        if effective_uri.startswith(("http://", "https://")):
            self._check_auth_config(effective_uri)
            if not workspace:
                # Remote only: a local store has no workspaces to omit.
                logger.warning(
                    "MLFlow workspace is not set while tracking to a remote server. If that server uses "
                    "workspaces, this run will be filed under the launching user and may not be readable by "
                    "anyone else. Set mlflow_workspace in the config or MLFLOW_WORKSPACE in the environment. "
                    "Ignore this if the server does not use workspaces."
                )

        # Select workspace (new MLflow self-hosting model) and create the
        # experiment.
        exp_name = experiment_name or run_name
        try:
            if workspace:
                mlflow.set_workspace(workspace)
                logger.info(f"MLFlow workspace set to {workspace}")
            if self._ephemeral_tracking_dir is not None and mlflow.get_experiment_by_name(exp_name) is None:
                # A SQLite store puts artifacts under ./mlruns by default, keep them in the tempdir.
                artifact_location = Path(self._ephemeral_tracking_dir.name, "artifacts").as_uri()
                mlflow.create_experiment(exp_name, artifact_location=artifact_location)
            mlflow.set_experiment(exp_name)
        except Exception as e:
            logger.error(f"MLFlow set_workspace/set_experiment failed: {type(e).__name__}: {e}")
            self._handle_auth_error(e, effective_uri)
            raise

        # Enable system metrics logging if requested
        if log_system_metrics:
            try:
                mlflow.enable_system_metrics_logging()
                logger.info("MLFlow system metrics logging enabled")
            except Exception as e:
                logger.warning(f"Failed to enable system metrics logging: {e}")

        # Start run
        try:
            self.run = mlflow.start_run(run_name=run_name)
        except Exception as e:
            logger.error(f"MLFlow start_run failed: {type(e).__name__}: {e}")
            self._handle_auth_error(e, effective_uri)
            raise
        self.run_id = self.run.info.run_id
        self.experiment_id = self.run.info.experiment_id

        if tags:
            mlflow.set_tags(tags)

        # Log run info with clickable URL pointing into the right workspace
        # so the link drops the reader directly on the run page.
        tracking_uri = mlflow.get_tracking_uri()
        if tracking_uri.startswith(("http://", "https://")):
            base = _mask_uri_userinfo(tracking_uri).rstrip("/")
            workspace_qs = f"?workspace={workspace}" if workspace else ""
            run_url = f"{base}/#/experiments/{self.experiment_id}/runs/{self.run_id}{workspace_qs}"
            experiment_url = f"{base}/#/experiments/{self.experiment_id}{workspace_qs}"
            logger.info(f"MLFlow run started: {run_name} (ID: {self.run_id})")
            logger.info(f"MLFlow run URL:        {run_url}")
            logger.info(f"MLFlow experiment URL: {experiment_url}")
        else:
            logger.info(f"MLFlow run started: {run_name} (ID: {self.run_id})")

    def log_scalar(self, tag: str, value: float, step: int | None = None) -> None:
        """Log a scalar metric to MLFlow."""
        self._check_nan(tag, value, step)
        self._mlflow.log_metric(key=tag, value=value, step=step)

    def log_text(self, artifact_file: str, text: str) -> None:
        """Log text to MLFlow as an artifact file."""
        self._mlflow.log_text(text=text, artifact_file=artifact_file)

    def log_param(self, key: str, value: str) -> None:
        """Log a run-level parameter. Shown in Parameters in MLflow UI."""
        self._mlflow.log_param(key=key, value=value)

    def log_params(self, params: dict[str, Any]) -> None:
        """Log multiple run-level parameters."""
        self._mlflow.log_params(params)

    def log_hparams(self, params: dict[str, Any], metrics: dict[str, Any] | None = None) -> None:
        """Log hyperparameters to MLFlow."""
        # Flatten nested dicts and convert to strings for non-primitive types
        flat_params = self._flatten_params(params)
        self._mlflow.log_params(flat_params)

        # Note: metrics here are summary metrics associated with hyperparameters,
        # not time-series metrics. They're logged without step as final values.
        if metrics:
            for key, value in metrics.items():
                self._mlflow.log_metric(key=key, value=value)

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        """Log a file or directory as an artifact."""
        if os.path.isdir(local_path):
            self._mlflow.log_artifacts(local_path, artifact_path=artifact_path)
        else:
            self._mlflow.log_artifact(local_path, artifact_path=artifact_path)

    def log_dataset(
        self,
        context: str,
        name: str,
        source: str,
        num_samples: int,
    ) -> None:
        """Log dataset metadata to MLFlow.

        Logs the dataset source path and sample count as metrics.
        For in-memory HuggingFace datasets, prefer ``log_hf_dataset``
        which also records schema and digest via ``mlflow.data``.

        Args:
            context: Dataset context (e.g., "training", "validation")
            name: Human-readable dataset name
            source: Source path or URL for lineage tracking
            num_samples: Total number of samples in the dataset
        """
        try:
            self._mlflow.log_metric(f"dataset.{context}.total_samples", num_samples, step=0)
            self._mlflow.log_param(f"dataset.{context}.name", name)
            self._mlflow.log_param(f"dataset.{context}.source", source[:250])
        except Exception as e:
            logger.warning(f"Failed to log dataset metadata to MLFlow: {e}")

    def log_hf_dataset(
        self,
        data: Any,
        context: str,
        name: str,
        source: str,
        num_samples: int,
        targets: str | None = None,
    ) -> None:
        """Log an in-memory HuggingFace Dataset to MLFlow.

        Uses ``mlflow.data.from_huggingface`` for proper schema, digest, and
        source tracking. Falls back to ``log_dataset`` on failure.

        Args:
            data: HuggingFace Dataset (must not be an IterableDataset)
            context: Dataset context (e.g., "training", "validation")
            name: Human-readable dataset name
            source: Source path or URL for lineage tracking
            num_samples: Total number of samples
            targets: Optional target column name
        """
        try:
            from mlflow.data.huggingface_dataset import from_huggingface

            mlflow_dataset = from_huggingface(
                data,
                path=source,
                name=name,
                targets=targets,
            )
            self._mlflow.log_input(mlflow_dataset, context=context)
            self._mlflow.log_metric(f"dataset.{context}.total_samples", num_samples, step=0)
            logger.debug(f"Logged HF dataset '{name}' to MLFlow (digest: {mlflow_dataset.digest})")
        except Exception as e:
            logger.debug(f"from_huggingface failed, falling back to metadata-only: {e}")
            self.log_dataset(context=context, name=name, source=source, num_samples=num_samples)

    def log_evaluation_dataset(
        self,
        data: pl.DataFrame,
        targets: str,
        predictions: str,
        dataset_name: str,
        context: str = "evaluation",
    ) -> None:
        """Log an evaluation dataset with predictions for MLFlow evaluate integration.

        Creates an EvaluationDataset that can be used with mlflow.models.evaluate().

        See: https://mlflow.org/docs/latest/ml/dataset/#integration-with-mlflow-evaluate

        MLflow datasets are built from pandas, so ``data`` is converted here.

        Args:
            data: DataFrame containing features, targets, and predictions
            targets: Name of the target column
            predictions: Name of the predictions column
            dataset_name: Name for the dataset
            context: Context for the dataset
        """
        try:
            from mlflow.data.pandas_dataset import from_pandas

            # Create evaluation dataset with predictions specified
            eval_dataset = from_pandas(
                data.to_pandas(),
                source=self._local_dataset_source(f"evaluation_{dataset_name}"),
                name=dataset_name,
                targets=targets,
                predictions=predictions,
            )

            # Log the evaluation dataset — schema, digest, and source live on
            # the logged Dataset itself, no need to also stamp them as tags.
            self._mlflow.log_input(eval_dataset, context=context)

            logger.debug(f"Logged evaluation dataset '{dataset_name}' to MLFlow (digest: {eval_dataset.digest})")

        except Exception as e:
            logger.warning(f"Failed to log evaluation dataset to MLFlow: {e}")

    def log_model(
        self,
        model: nn.Module,
        artifact_path: str = "model",
        registered_model_name: str | None = None,
        input_example: Any | None = None,
    ) -> None:
        """Log a PyTorch model to MLFlow Model Registry.

        The model is logged from a CPU copy without Accelerate's mixed-precision
        forward wrapper or the ``torch.compile`` wrapper, so the logged model is
        the plain module in full precision and the training model is left untouched.

        Args:
            model: PyTorch model to log
            artifact_path: Path within artifacts to store the model
            registered_model_name: Optional name to register in model registry
            input_example: Optional example input for signature inference (used
                to create an explicit tensor-based signature)
        """
        import copy
        import tempfile

        try:
            import mlflow.pytorch
            from accelerate.utils import extract_model_from_parallel
            from mlflow.models.signature import ModelSignature
            from mlflow.types.schema import Schema, TensorSpec

            clean_model = extract_model_from_parallel(copy.deepcopy(model), keep_fp32_wrapper=False, keep_torch_compile=False).cpu().eval()

            # Create explicit signature from input example shape and model config
            signature = None
            if input_example is not None:
                try:
                    import numpy as np

                    from instanovo.constants import MAX_SEQUENCE_LENGTH

                    # input_example is expected to be a numpy array (spectra)
                    if isinstance(input_example, np.ndarray):
                        # Create tensor spec from shape: (batch, peaks, features)
                        input_schema = Schema(
                            [
                                TensorSpec(
                                    np.dtype("float32"),
                                    (-1,) + input_example.shape[1:],
                                    "spectra",
                                )
                            ]
                        )

                        # Try to get vocab_size and max_length from model
                        vocab_size = -1
                        max_length = MAX_SEQUENCE_LENGTH  # Default from constants

                        if hasattr(clean_model, "vocab_size"):
                            vocab_size = clean_model.vocab_size
                        elif hasattr(clean_model, "head") and hasattr(clean_model.head, "out_features"):
                            vocab_size = clean_model.head.out_features
                        elif hasattr(clean_model, "config"):
                            vocab_size = getattr(clean_model.config, "vocab_size", -1)

                        # Output is token logits: (batch, max_length, vocab_size)
                        output_schema = Schema(
                            [
                                TensorSpec(
                                    np.dtype("float32"),
                                    (-1, max_length, vocab_size),
                                    "logits",
                                )
                            ]
                        )
                        signature = ModelSignature(inputs=input_schema, outputs=output_schema)
                        logger.debug(f"Created model signature: input={input_example.shape}, output=(-1, {max_length}, {vocab_size})")
                except Exception as e:
                    logger.debug(f"Could not create model signature: {e}")

            # Log the clean model with explicit signature
            mlflow.pytorch.log_model(
                clean_model,
                name=artifact_path,
                registered_model_name=registered_model_name,
                signature=signature,
            )

            if registered_model_name:
                logger.info(f"Model registered to MLFlow Model Registry: {registered_model_name}")
            else:
                logger.info(f"Model logged to MLFlow: {artifact_path}")

        except Exception as e:
            # Fall back to logging state_dict as artifact
            logger.warning(f"Could not log full model via mlflow.pytorch.log_model: {e!r}")
            logger.info("Falling back to logging state_dict as artifact")

            try:
                import torch

                with tempfile.TemporaryDirectory() as tmpdir:
                    temp_model_path = os.path.join(tmpdir, "model_state_dict.pt")
                    torch.save(model.state_dict(), temp_model_path)
                    self._mlflow.log_artifact(temp_model_path, artifact_path=artifact_path)

                logger.info(f"Model state_dict logged to MLFlow: {artifact_path}/model_state_dict.pt")

                if registered_model_name:
                    logger.warning(f"Model registry '{registered_model_name}' requires a full model. State_dict logged as artifact instead.")
            except Exception as fallback_error:
                logger.warning(f"Failed to log model to MLFlow: {fallback_error}")

    def _local_dataset_source(self, source_name: str) -> Any:
        """Wrap ``source_name`` in a ``LocalArtifactDatasetSource``.

        Passing a bare string to ``mlflow.data.from_pandas(source=...)``
        triggers MLflow's source-registry resolver which prints
        ``UserWarning: The specified dataset source can be interpreted in
        multiple ways: LocalArtifactDatasetSource, LocalArtifactDatasetSource.``
        on every call. Building the source object ourselves picks the
        intended type up front and silences the warning.
        """
        # mlflow creates the artifact dataset source classes at import time.
        from mlflow.data.sources import LocalArtifactDatasetSource  # ty: ignore[missing-module-member]

        return LocalArtifactDatasetSource(source_name)

    def log_mlflow_evaluation(
        self,
        data: pl.DataFrame,
        dataset_name: str,
        context: str,
        step: int | None = None,
        targets_col: str = "target",
        predictions_col: str = "prediction",
        confidence_col: str | None = "confidence",
        delta_mass_col: str = "delta_mass_ppm",
        peptide_metrics: Any | None = None,
        log_artifacts: bool = True,
    ) -> dict[str, Any] | None:
        """Log an MLflow EvaluationDataset and a bundle of diagnostic artifacts.

        Specifically: registers ``data`` as an ``mlflow.data`` dataset for
        lineage, then builds and logs diagnostic artifacts (confidence
        histogram, peptide PR curve, top-error CSV, delta-mass distribution).

        ``data`` is a polars frame. Its target and prediction columns may hold
        strings or token lists, each is joined into one string. Only the
        dataset registration converts it to pandas, as MLflow requires.

        This function does NOT log scalar metrics. The trainer logs validation
        metrics directly under ``eval/...`` and the predictor under
        ``predict/...``, emitting a parallel ``mlflow_eval.<context>.peptide_*``
        series would duplicate those.
        """
        required_columns = {targets_col, predictions_col}
        missing = required_columns - set(data.columns)
        if missing:
            logger.warning(f"Skipping MLFlow evaluate for '{dataset_name}'; missing columns: {sorted(missing)}")
            return None

        eval_df = data.with_columns(
            pl.Series(column, [_to_peptide_string(value) for value in data[column].to_list()], dtype=pl.String)
            for column in (targets_col, predictions_col)
        )

        self.log_evaluation_dataset(
            data=eval_df,
            targets=targets_col,
            predictions=predictions_col,
            dataset_name=dataset_name,
            context=context,
        )

        try:
            if not log_artifacts:
                logger.info(f"MLFlow evaluation dataset logged for '{dataset_name}' ({len(eval_df):,} rows); artifacts skipped")
                return {"artifacts": {}}

            # Build diagnostic artifacts (PR curve, confidence histogram,
            # delta-mass plot, top-error CSV) into a temp dir and log each
            # via mlflow.log_artifact. We used to do this through
            # mlflow.models.evaluate(custom_artifacts=...) but that API
            # requires extra_metrics whenever model_type=None, and we
            # already dropped extra_metrics in 213b7d8eb because every
            # metric it produced was a duplicate of eval/* / predict/*
            # logged elsewhere. Calling the artifact builder directly
            # bypasses the evaluate-API constraints and keeps the
            # artifacts on the run.
            artifacts: dict[str, str] = {}
            with tempfile.TemporaryDirectory(prefix="instanovo-mlflow-eval-") as artifacts_dir:
                self._build_eval_artifacts(
                    eval_df=eval_df,
                    artifacts_dir=artifacts_dir,
                    targets_col=targets_col,
                    predictions_col=predictions_col,
                    confidence_col=confidence_col,
                    delta_mass_col=delta_mass_col,
                    peptide_metrics=peptide_metrics,
                    out=artifacts,
                )
                for name, path in artifacts.items():
                    self._mlflow.log_artifact(path)
                    artifacts[name] = os.path.basename(path)

            logger.info(f"MLFlow evaluation logged for dataset '{dataset_name}' ({len(eval_df):,} rows)")
            return {"artifacts": artifacts}
        except Exception as e:
            logger.warning(f"MLFlow evaluate failed for '{dataset_name}': {e}")
            return None

    def _build_eval_artifacts(
        self,
        eval_df: pl.DataFrame,
        artifacts_dir: str,
        targets_col: str,
        predictions_col: str,
        confidence_col: str | None,
        delta_mass_col: str,
        peptide_metrics: Any | None,
        out: dict[str, str],
    ) -> None:
        """Build the diagnostic artifact files into ``artifacts_dir`` and record their paths in ``out``."""
        from matplotlib.figure import Figure

        # Confidence distribution
        if confidence_col and confidence_col in eval_df.columns:
            confidence = _numeric_values(eval_df[confidence_col])
            confidence_series = confidence.drop_nulls().drop_nans()
            if len(confidence_series) > 0:
                fig = Figure(figsize=(8, 4))
                ax = fig.subplots()
                ax.hist(confidence_series.to_numpy(), bins=40)
                ax.set_title("Prediction Confidence Distribution")
                ax.set_xlabel("confidence")
                ax.set_ylabel("count")
                confidence_path = os.path.join(artifacts_dir, "confidence_histogram.png")
                fig.savefig(confidence_path, bbox_inches="tight")
                out["confidence_histogram"] = confidence_path

                # The curve needs the run's own matching rule, without a Metrics object there is no
                # faithful way to say which predictions are correct, so the curve is left out.
                if confidence_series.n_unique() > 1 and peptide_metrics is None:
                    logger.debug("No peptide metrics given, skipping the peptide PR curve.")
                elif confidence_series.n_unique() > 1 and peptide_metrics is not None:
                    thresholds = np.linspace(cast(float, confidence_series.min()), cast(float, confidence_series.max()), num=20)
                    recalls: list[float] = []
                    precisions: list[float] = []
                    preds = eval_df[predictions_col].cast(pl.String).fill_null("").to_list()
                    targs = eval_df[targets_col].cast(pl.String).fill_null("").to_list()
                    # One confidence per row, NaN where a row has none. `confidence_series` drops
                    # those rows and so doesn't line up with the predictions, a threshold never keeps
                    # a NaN, as in compute_precision_recall.
                    conf = confidence.fill_null(float("nan")).to_numpy()
                    for threshold in thresholds:
                        _, _, pep_recall, pep_prec = peptide_metrics.compute_precision_recall(
                            targs,
                            preds,
                            conf.tolist(),
                            float(threshold),
                        )
                        recalls.append(float(pep_recall))
                        precisions.append(float(pep_prec))

                    fig = Figure(figsize=(6, 6))
                    ax = fig.subplots()
                    ax.plot(recalls, precisions, marker="o", linewidth=1)
                    ax.set_title("Peptide PR Curve (confidence thresholds)")
                    ax.set_xlabel("peptide_recall")
                    ax.set_ylabel("peptide_precision")
                    pr_path = os.path.join(artifacts_dir, "peptide_pr_curve.png")
                    fig.savefig(pr_path, bbox_inches="tight")
                    out["peptide_pr_curve"] = pr_path

        # Delta mass diagnostics
        if delta_mass_col in eval_df.columns:
            delta_mass_ppm = _numeric_values(eval_df[delta_mass_col]).drop_nulls().drop_nans()
            if len(delta_mass_ppm) > 0:
                fig = Figure(figsize=(8, 4))
                ax = fig.subplots()
                ax.hist(delta_mass_ppm.to_numpy(), bins=80)
                ax.set_title("Delta Mass Distribution (ppm)")
                ax.set_xlabel("delta_mass_ppm")
                ax.set_ylabel("count")
                delta_mass_path = os.path.join(artifacts_dir, "delta_mass_distribution.png")
                fig.savefig(delta_mass_path, bbox_inches="tight")
                out["delta_mass_distribution"] = delta_mass_path

        # Top error samples
        mismatch_df = eval_df.filter(pl.col(predictions_col).ne_missing(pl.col(targets_col))).head(100)
        if mismatch_df.height > 0:
            mismatch_path = os.path.join(artifacts_dir, "top_error_samples.csv")
            mismatch_df.write_csv(mismatch_path)
            out["top_error_samples"] = mismatch_path

    def log_evaluation_tables(self, tables: Mapping[str, pl.DataFrame], prefix: str, step: int | None = None) -> None:
        """Log evaluation tables and their scalar summaries.

        Each table goes to `evaluation/<prefix>_<name>.csv`, overwritten on every call. The scalars
        are those of `evaluation_scalars`, an undefined one is not logged.

        Args:
            tables: Tables from `instanovo.utils.evaluation_tables`, keyed by name.
            prefix: The metric prefix, e.g. `predict` or `eval`.
            step: The step to log the scalars at.
        """
        for tag, value in evaluation_scalars(tables, prefix).items():
            self.log_scalar(tag, value, step)
        for name, table in tables.items():
            self.log_text(f"evaluation/{prefix}_{name}.csv", table.write_csv())

    def log_calibration_plot(self, table: pl.DataFrame | None, prefix: str) -> None:
        """Log the plot of a calibration table as `figures/<prefix>_calibration.png`.

        Args:
            table: A table from `instanovo.utils.evaluation_tables.calibration`, None, or one
                without rows, logs nothing.
            prefix: The prefix of the figure name, e.g. `predict` or `eval`.
        """
        if table is not None and table.height > 0:
            self.log_figure(f"{prefix}_calibration", plot_calibration(table))

    def log_figure(
        self,
        tag: str,
        figure: Figure,
        step: int | None = None,
        close: bool = True,
    ) -> None:
        """Log a matplotlib figure to MLFlow.

        InstaNovo draws its figures without pyplot, so that no GUI backend is involved: on a machine with a display,
        pyplot's default Tk backend could abort the process at exit with `Tcl_AsyncDelete`. `close` closes a figure
        pyplot made.
        """
        try:
            # MLFlow can log figures directly
            self._mlflow.log_figure(
                figure,
                f"figures/{tag}_step_{step}.png" if step else f"figures/{tag}.png",
            )
        except Exception as e:
            logger.warning(f"Failed to log figure to MLFlow: {e}")

        pyplot = sys.modules.get("matplotlib.pyplot")
        if close and pyplot is not None:
            pyplot.close(figure)

    def log_substitutions(self, table: pl.DataFrame, prefix: str, step: int | None = None) -> None:
        """Log a residue substitution table, its per-residue precision and recall, and its confusion rates.

        The tables go to `evaluation/<prefix>_residue_substitutions.csv` and
        `evaluation/<prefix>_residue_precision_recall.csv`, overwritten on every call. The rates of
        `confusion_rates` are scalars named `<prefix>/substitutions/<name>`, and
        `<prefix>/substitutions/<group>_<name>` per group.

        Args:
            table: A table from `Metrics.substitution_table`.
            prefix: The metric prefix, e.g. `predict` or `eval`.
            step: The step to log the scalars at.
        """
        for group in table["group"].unique(maintain_order=True):
            for name, rate in confusion_rates(table, group).items():
                self.log_scalar(metric_key(prefix, name, None if group == OVERALL_GROUP else group, evaluation="substitutions"), rate, step)
        self.log_text(f"evaluation/{prefix}_residue_substitutions.csv", table.write_csv())
        self.log_text(f"evaluation/{prefix}_residue_precision_recall.csv", residue_precision_recall(table).write_csv())

    def log_substitution_heatmap(self, table: pl.DataFrame | None, prefix: str) -> None:
        """Log the heatmap of a residue substitution table as `figures/<prefix>_residue_substitutions.png`.

        Args:
            table: A table from `Metrics.substitution_table`, None, or one with no substitution,
                logs nothing.
            prefix: The prefix of the figure name, e.g. `predict` or `eval`.
        """
        figure = substitution_heatmap(table) if table is not None else None
        if figure is not None:
            self.log_figure(f"{prefix}_residue_substitutions", figure)

    def log_train_residue_counts(self, counts: pl.DataFrame) -> None:
        """Log the training spectra and peptides per residue as `evaluation/train_residue_counts.csv`.

        Args:
            counts: A table from `residue_training_counts`.
        """
        self.log_text("evaluation/train_residue_counts.csv", counts.write_csv())

    def log_recall_vs_training(self, precision_recall: pl.DataFrame, counts: pl.DataFrame, prefix: str, step: int | None = None) -> pl.DataFrame:
        """Log each residue's recall against its training data, as a table and as scalars.

        The table of `recall_against_training` goes to `evaluation/<prefix>_recall_vs_training.csv`,
        overwritten on every call. The scalars of `recall_training_summary` are named
        `<prefix>/recall_vs_training/<name>`.

        Args:
            precision_recall: A table from `residue_precision_recall`.
            counts: A table from `residue_training_counts`.
            prefix: The metric prefix, e.g. `predict` or `eval`.
            step: The step to log the scalars at.

        Returns:
            The `recall_against_training` table, overall.
        """
        table = recall_against_training(precision_recall, counts)
        for name, value in recall_training_summary(table).items():
            self.log_scalar(metric_key(prefix, name, evaluation="recall_vs_training"), value, step)
        self.log_text(f"evaluation/{prefix}_recall_vs_training.csv", table.write_csv())
        return table

    def log_recall_vs_training_figure(self, table: pl.DataFrame | None, prefix: str, suppressed: Collection[str] = ()) -> None:
        """Log the plot of a `recall_against_training` table as `figures/<prefix>_recall_vs_training.png`.

        Args:
            table: A table from `recall_against_training`, None, or an empty one, logs nothing.
            prefix: The prefix of the figure name, e.g. `predict` or `eval`.
            suppressed: The residues suppressed at decoding, drawn in their own colour.
        """
        figure = recall_vs_training_figure(table, suppressed) if table is not None else None
        if figure is not None:
            self.log_figure(f"{prefix}_recall_vs_training", figure)

    def close(self, status: str = "FINISHED") -> None:
        """End the MLFlow run.

        Args:
            status: The status the run ends with, one of `RUN_STATUSES`. `run_status` gives it for an exception.
        """
        if status not in RUN_STATUSES:
            raise ValueError(f"MLflow run status must be one of {RUN_STATUSES}, got {status!r}")
        self._mlflow.end_run(status=status)
        if self._ephemeral_tracking_dir is not None:
            _close_mlflow_database(self._ephemeral_tracking_uri)
            self._ephemeral_tracking_dir.cleanup()
            self._ephemeral_tracking_dir = None
        logger.info(f"MLFlow run ended: {self.run_id} ({status})")

    def _check_nan(self, tag: str, value: float, step: int | None) -> None:
        """Check for NaN values and raise an error if detected."""
        if math.isnan(value):
            error_msg = (
                f"NaN value detected when logging metric '{tag}' at step {step}. "
                f"This indicates a serious training problem (e.g., exploding gradients, division by zero). "
                f"Stopping training to prevent further issues.\n\n"
                f"Traceback showing where this NaN value originated:\n"
            )
            stack_trace = traceback.format_stack()
            relevant_frames = stack_trace[:-1][-6:]
            error_msg += "".join(relevant_frames)
            raise ValueError(error_msg)

    def _flatten_params(self, params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        """Flatten nested parameter dictionaries."""
        flat: dict[str, Any] = {}
        for key, value in params.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flat.update(self._flatten_params(value, full_key))
            elif isinstance(value, (list, tuple)):
                flat[full_key] = str(value)
            elif isinstance(value, (int, float, str, bool)) or value is None:
                flat[full_key] = value
            else:
                flat[full_key] = str(value)
        return flat

    def _check_auth_config(self, tracking_uri: str) -> None:
        """Check if authentication is configured for remote MLFlow server.

        Args:
            tracking_uri: The MLFlow tracking URI
        """
        has_username = bool(os.environ.get("MLFLOW_TRACKING_USERNAME"))
        has_password = bool(os.environ.get("MLFLOW_TRACKING_PASSWORD"))
        has_token = bool(os.environ.get("MLFLOW_TRACKING_TOKEN"))

        if not (has_token or (has_username and has_password)):
            logger.warning(
                f"Remote MLFlow server detected ({_mask_uri_userinfo(tracking_uri)}) but no authentication configured. "
                f"Set MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD, "
                f"or MLFLOW_TRACKING_TOKEN in your environment or .env file. "
                f"See: https://mlflow.org/docs/latest/auth/index.html"
            )

    def _handle_auth_error(self, error: Exception, tracking_uri: str | None) -> None:
        """Log helpful error message for authentication failures.

        Args:
            error: The exception that was raised
            tracking_uri: The MLFlow tracking URI
        """
        error_str = str(error)
        if "401" in error_str or "not authenticated" in error_str.lower():
            logger.error(
                f"MLFlow authentication failed for {_mask_uri_userinfo(tracking_uri) if tracking_uri else tracking_uri}. "
                f"Please set one of the following in your environment or .env file:\n"
                f"  - MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD (for basic auth)\n"
                f"  - MLFLOW_TRACKING_TOKEN (for token-based auth)\n"
                f"See: https://mlflow.org/docs/latest/auth/index.html"
            )


AICHOR_MANIFEST_DIR = Path("aichor_manifests")
# Each AIchor manifest names itself, relative to aichor_manifests/, in this spec.env variable.
MANIFEST_ENV_VAR = "INSTANOVO_MANIFEST"


def started_manifest(manifest_dir: Path = AICHOR_MANIFEST_DIR) -> Path | None:
    """Return the AIchor manifest that started this run, or None when it can't be told.

    The manifest is the file that ``INSTANOVO_MANIFEST`` names. When the variable is unset, it is
    known only if ``manifest_dir`` holds exactly one manifest.
    """
    name = os.environ.get(MANIFEST_ENV_VAR)
    if name:
        path = manifest_dir / name
        if path.is_file():
            return path
        logger.warning(f"{MANIFEST_ENV_VAR}={name} names no file under {manifest_dir}/, so no manifest is logged.")
        return None
    manifests = sorted(p for p in manifest_dir.rglob("*") if p.suffix in (".yaml", ".yml")) if manifest_dir.is_dir() else []
    if len(manifests) == 1:
        return manifests[0]
    if manifests:
        logger.info(f"{len(manifests)} manifests under {manifest_dir}/ and {MANIFEST_ENV_VAR} is unset, so no manifest is logged.")
    return None


def log_started_manifest(tracker: MLFlowTracker, manifest_dir: Path = AICHOR_MANIFEST_DIR) -> None:
    """Log the AIchor manifest that started this run: its path as a parameter and its text as an artifact."""
    path = started_manifest(manifest_dir)
    if path is None:
        return
    tracker.log_param("aichor_manifest", path.relative_to(manifest_dir).as_posix())
    tracker.log_text("configs/manifest.yaml", path.read_text(encoding="utf-8"))


def _coerce_tags(raw: Any) -> dict[str, str] | None:
    """Coerce a config-supplied ``tags`` value to ``dict[str, str]``.

    Accepts ``None``, a plain ``dict``, or an ``OmegaConf.DictConfig``
    mapping. Raises ``TypeError`` for legacy list-style configs so the user
    gets a clear migration message instead of silent tag mangling.
    """
    if raw is None:
        return None
    if isinstance(raw, DictConfig):
        from omegaconf import OmegaConf

        raw = OmegaConf.to_container(raw, resolve=True)
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, (list, tuple)):
        raise TypeError(
            "tags must be a mapping (e.g. `tags: {variant: default}`), not a list. The legacy `tags: [foo, bar]` form is no longer supported."
        )
    raise TypeError(f"tags must be a mapping, got {type(raw).__name__}")


def create_tracker(
    config: DictConfig | dict[str, Any],
    run_name: str,
) -> MLFlowTracker:
    """Create an MLFlow experiment tracker.

    Args:
        config: Configuration dictionary or DictConfig
        run_name: Name for the experiment run

    Returns:
        An MLFlowTracker instance

    Config options:
        mlflow_tracking_uri: MLFlow server URI. Defaults to
            ``sqlite:///mlflow.db`` (local SQLite database) when unset.
            - Use ``ephemeral`` for a temporary local backend (useful in tests)
        mlflow_experiment_name: MLFlow experiment name
        mlflow_workspace: Optional MLFlow workspace (lowercase). The
            experiment will be created inside this workspace.
        mlflow_log_system_metrics: Whether to log system metrics
        tags: Optional mapping of tag name -> value applied to the run.
            Configure as a YAML mapping, e.g. ``tags: {variant: default}``.
            See the module docstring for the params vs tags distinction.

    Example:
        tracker = create_tracker(config, run_name="my_run")
        tracker.log_scalar("loss", 0.5, step=100)
        tracker.close()
    """
    tracking_uri = config.get("mlflow_tracking_uri", None)
    experiment_name = config.get("mlflow_experiment_name", None)
    workspace = config.get("mlflow_workspace", None)
    log_system_metrics = config.get("mlflow_log_system_metrics", True)
    tags = _coerce_tags(config.get("tags", None))

    # Default experiment name to current git branch when not overridden
    if experiment_name is None or (isinstance(experiment_name, str) and experiment_name.strip() == ""):
        experiment_name = get_current_git_branch() or run_name

    if isinstance(workspace, str):
        workspace = workspace.strip().lower() or None

    # MLFLOW_WORKSPACE overrides the config, matching MLFLOW_TRACKING_URI.
    env_workspace = os.environ.get("MLFLOW_WORKSPACE")
    if env_workspace and env_workspace.strip():
        workspace = env_workspace.strip().lower()

    return MLFlowTracker(
        run_name=run_name,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        workspace=workspace,
        tags=tags,
        log_system_metrics=log_system_metrics,
    )
