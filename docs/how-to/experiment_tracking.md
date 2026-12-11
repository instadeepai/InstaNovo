# Experiment Tracking

InstaNovo uses MLFlow for experiment tracking, providing comprehensive tracking of metrics, parameters, artifacts, datasets, and models.

## Quick Start

MLFlow tracking is enabled by default. Configure it in your config file:

```yaml
# MLFlow configuration (optional)
mlflow_tracking_uri: "http://localhost:5000"  # Or leave empty for local sqlite:///mlflow.db
mlflow_experiment_name: "my_experiment"
mlflow_workspace: "instanovo"  # Optional: scope the experiment to this MLflow workspace
tags:                          # Optional: descriptive metadata for filtering in the UI
  variant: default
```

!!! note "Filesystem backend removed"
    The legacy MLflow filesystem backend (`./mlruns`) is
    [deprecated upstream](https://github.com/mlflow/mlflow/issues/18534)
    and is no longer supported by InstaNovo. When `mlflow_tracking_uri` is
    unset, InstaNovo now defaults to a local SQLite database
    (`sqlite:///mlflow.db`). For shared/team use, point at an MLflow server.

## Configuration Options

| Option | Description | Default |
|--------|-------------|---------|
| `mlflow_enabled` | Enable or disable all MLFlow tracking | `True` |
| `mlflow_tracking_uri` | MLFlow server URI | Local `sqlite:///mlflow.db` |
| `mlflow_experiment_name` | Experiment name | Current git branch, or run name |
| `mlflow_workspace` | Optional MLflow workspace (lowercase) the experiment is created inside. Applied via `mlflow.set_workspace` before `set_experiment`. | None |
| `mlflow_log_system_metrics` | Log GPU/CPU/memory usage | `True` |
| `mlflow_log_datasets` | Log dataset metadata | `True` |
| `mlflow_register_model` | `False` to disable, `True` to register as run name, or a string to register under that name | `False` |
| `mlflow_log_checkpoints` | Log checkpoints as artifacts | `True` |
| `mlflow_log_evaluations` | Log evaluation results | `True` |
| `mlflow_eval_log_artifacts` | Log evaluation diagnostic plots/tables via `mlflow.models.evaluate`, and the precision–coverage curves | `True` |
| `tags` | Mapping of run tags (see [Params vs Tags](#params-vs-tags)) | None |

To disable MLFlow tracking entirely:

```yaml
mlflow_enabled: False
```

Or from the command line:

```bash
instanovo transformer train mlflow_enabled=False
```

## MLFlow Setup

### Local MLFlow Server

For local development, you can run MLFlow in several ways:

#### Option 1: Local SQLite database (simplest, no server)

By default, MLFlow writes to a local SQLite database (`sqlite:///mlflow.db`)
in the current working directory. Artifacts are written next to it under
`./mlartifacts`. No server required:

```yaml
# In your config - leave mlflow_tracking_uri empty or omit it
mlflow_tracking_uri: null
```

To view experiments, start the MLFlow UI pointing at the same database:

```bash
# Start the UI against the local SQLite store
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Or specify a custom port
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Then open http://localhost:5000 in your browser.

#### Option 2: Local MLFlow server with SQLite backend

For concurrent access and a richer UI (recommended when iterating from
multiple processes):

```bash
# Start MLFlow server with SQLite backend
mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlartifacts \
    --host 0.0.0.0 \
    --port 5000
```

Configure InstaNovo to use this server:

```yaml
mlflow_tracking_uri: "http://localhost:5000"
```

Or via environment variable:

```bash
export MLFLOW_TRACKING_URI="http://localhost:5000"
```

#### Option 3: Docker-based MLFlow server

For a more production-like local setup:

```bash
# Run MLFlow in Docker
docker run -d \
    --name mlflow \
    -p 5000:5000 \
    -v $(pwd)/mlflow-data:/mlflow-data \
    ghcr.io/mlflow/mlflow:latest \
    mlflow server \
    --backend-store-uri sqlite:////mlflow-data/mlflow.db \
    --default-artifact-root /mlflow-data/artifacts \
    --host 0.0.0.0
```

#### Option 4: Docker Compose with PostgreSQL

For a full-featured local setup with PostgreSQL:

```yaml
# docker-compose.yml
version: '3.8'
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:latest
    ports:
      - "5000:5000"
    environment:
      - MLFLOW_BACKEND_STORE_URI=postgresql://mlflow:mlflow@db:5432/mlflow
      - MLFLOW_DEFAULT_ARTIFACT_ROOT=/mlflow-artifacts
    volumes:
      - ./mlflow-artifacts:/mlflow-artifacts
    command: mlflow server --host 0.0.0.0
    depends_on:
      - db

  db:
    image: postgres:15
    environment:
      - POSTGRES_USER=mlflow
      - POSTGRES_PASSWORD=mlflow
      - POSTGRES_DB=mlflow
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  postgres_data:
```

Start with:

```bash
docker-compose up -d
```

### Remote MLFlow Server

For team collaboration, configure a remote MLFlow server:

```yaml
mlflow_tracking_uri: "http://mlflow.your-company.com:5000"
```

Or set via environment variable:

```bash
export MLFLOW_TRACKING_URI="http://mlflow.your-company.com:5000"
```

### Workspaces

Newer self-hosted MLflow deployments scope experiments to *workspaces*. Set
`mlflow_workspace` to the (lowercase) workspace name and InstaNovo will call
`mlflow.set_workspace(...)` before creating the experiment, so the experiment
lives inside that workspace:

```yaml
mlflow_tracking_uri: "https://mlflow.your-company.com"
mlflow_workspace: "instanovo"
mlflow_experiment_name: "my_experiment"
```

If the account lacks permission for the workspace, the server replies
`403 Permission denied` and InstaNovo fails fast — fix the credentials or
workspace selection. (Earlier versions fell back to a local `./mlruns`
filesystem store, that backend is no longer supported.)

See [MLflow workspaces](https://mlflow.org/docs/latest/self-hosting/workspaces/)
for the server-side feature.

### Authentication

When using a remote MLFlow server with authentication enabled, you need to provide credentials. Add these to your `.env` file or set as environment variables:

**Basic Authentication (username/password):**

```bash
# .env file
MLFLOW_TRACKING_URI=https://mlflow.your-company.com
MLFLOW_TRACKING_USERNAME=your-username
MLFLOW_TRACKING_PASSWORD=your-password
```

**Token-based Authentication:**

```bash
# .env file
MLFLOW_TRACKING_URI=https://mlflow.your-company.com
MLFLOW_TRACKING_TOKEN=your-api-token
```

The credentials are automatically loaded from your `.env` file via `python-dotenv`. Make sure your `.env` file is in the project root and is not committed to version control.

**Per-user personal access tokens from environment variables:**

Some hosted-CI platforms inject a separate MLflow personal access token
(PAT) per user as an env var named after the commit author's email.
InstaNovo supports this pattern so that each run is attributed to the
colleague who submitted it. The expected variable name is the local part
of `VCS_AUTHOR_EMAIL`, uppercased, with `.` and `-` replaced by `_`, then
suffixed with `__MLFLOW_TOKEN`:

| Author email | Env var |
|--------------|---------|
| `alice@example.com` | `ALICE__MLFLOW_TOKEN` |
| `bob@example.com`   | `BOB__MLFLOW_TOKEN`   |
| `a-b.c-d@example.com` | `A_B_C_D__MLFLOW_TOKEN` |

The MLflow server uses HTTP basic auth and treats the PAT as the
*password*, with the user's full email as the *username*. At tracker
startup, InstaNovo reads `VCS_AUTHOR_EMAIL` if set, resolves the matching
`{NAME}__MLFLOW_TOKEN`, and installs:

  - `MLFLOW_TRACKING_USERNAME` = `VCS_AUTHOR_EMAIL` (e.g. `alice@example.com`)
  - `MLFLOW_TRACKING_PASSWORD` = the PAT

— overwriting any shared service-account basic-auth credentials the
platform may also have injected. Any pre-existing `MLFLOW_TRACKING_TOKEN`
(bearer) is cleared so basic auth wins cleanly. The mechanism is a no-op
when `VCS_AUTHOR_EMAIL` isn't set (i.e. running locally), in which case
whatever you've put in your local `.env` is used as-is.

If your runs log auth failures on a platform that injects per-user
tokens, check that your `{NAME}__MLFLOW_TOKEN` variable is configured for
your account.

!!! warning "Security"
    Never commit credentials to version control. Use the `.env.template` file as a reference and create your own `.env` file locally.

For more details, see the [MLFlow Authentication documentation](https://mlflow.org/docs/latest/auth/index.html).

### System Metrics Tracking

When `mlflow_log_system_metrics: True`, InstaNovo tracks:

- **GPU metrics**: Utilization, memory usage, temperature
- **CPU metrics**: Utilization per core
- **Memory metrics**: RAM usage, swap usage
- **Disk metrics**: I/O rates

This requires the `psutil` package (included with MLFlow).

### Dataset Tracking

When `mlflow_log_datasets: True`, InstaNovo provides comprehensive dataset tracking following [MLFlow's dataset management best practices](https://mlflow.org/docs/latest/ml/dataset/):

**Features:**

- **Dataset versioning**: Each dataset is versioned using a unique digest for reproducibility
- **Quality monitoring**: Automatic logging of dataset quality metrics (row count, missing values, memory usage)
- **Full lineage**: Source paths are tracked for complete data provenance
- **Grouped validation**: Multiple validation datasets are tracked separately by group

**What gets logged:**

| Metric | Description |
|--------|-------------|
| `dataset.training.total_samples` | Number of training samples |
| `dataset.training.columns` | Number of columns |
| `dataset.validation.total_samples` | Number of validation samples |
| `dataset.validation.columns` | Number of columns |

**Evaluation datasets:**

When `mlflow_log_evaluations: True`, evaluation datasets with predictions are logged for each validation group. These can be used with MLFlow's evaluate framework for additional analysis.

### Model Registry

When `mlflow_register_model` is set, the best model checkpoint is registered in MLFlow's Model Registry. This enables:

- Model versioning
- Stage transitions (Staging → Production)
- Model lineage tracking

**Configuration options:**

```yaml
# Use a custom model name
mlflow_register_model: "instanovo-phospho"

# Use run_name as the model name
mlflow_register_model: True

# Disable model registration (default)
mlflow_register_model: False
```

Models are registered when a new best checkpoint is saved (based on `checkpoint_metric`).

**Why is `mlflow_register_model` `False` by default?**

The Model Registry is meant to be a curated catalog of release-candidate
models — not a dump of every training run. Leaving registration opt-in:

- **Keeps the registry signal-to-noise high.** Most runs are experiments,
  sweeps, or debugging. A registry that contains all of them stops being
  useful for downstream consumers who pick a `Staging` → `Production`
  version.
- **Avoids version collisions.** The default registered name is `run_name`.
  With shared run names (`run_name: instanovo`) every training run would
  stack a new version under the same registered model and you'd lose track
  of which version was deliberate.
- **Avoids artifact-store cost.** Registration uploads the full model (plus
  signature inference) to the artifact backend. Free for the local SQLite
  store, but noticeable on S3-backed dev/prod servers when iterating.
- **Avoids permission failures.** On workspaces-enabled MLflow servers,
  model-registry writes can require an extra permission beyond plain
  experiment logging. A default-on flag would break runs for accounts that
  only have experiment write access.

The intended pattern: leave it `False` while iterating, then set it
explicitly (`mlflow_register_model: "instanovo-phospho"`) on the run you
want to publish.

### Checkpoint Logging

When `mlflow_log_checkpoints: True`, model checkpoints are saved as MLFlow artifacts, enabling:

- Checkpoint comparison across runs
- Easy model restoration
- Artifact versioning

### Evaluation Logging

When `mlflow_log_evaluations: True`, validation results are logged including:

- Per-dataset metrics (aa_er, aa_prec, aa_recall, pep_recall, pep_prec and the rest of the [metric table](#metrics), see [Evaluation Metrics](../reference/metrics.md))
- Prediction samples for analysis
- Evaluation datasets as MLFlow datasets
- MLflow evaluation diagnostics (confidence histogram, peptide PR curve, error table, delta-mass distribution)

For `instanovo transformer predict --evaluation` runs (non-denovo mode), MLflow tracking is also enabled and logs:

- Global evaluation metrics (`predict/*`)
- MLflow evaluate outputs for full dataset and per-group datasets (when grouped input is used)
- Dataset lineage for evaluation input and generated prediction/target tables

Example:

```bash
instanovo transformer predict \
  --evaluation \
  --config-name pipeline \
  mlflow_enabled=True \
  mlflow_log_evaluations=True \
  mlflow_eval_log_artifacts=True
```

## Params vs Tags

MLflow exposes two run-level key/value stores that are easy to confuse:

- **Params** (`mlflow.log_param` / `log_params` / `log_hparams`) are the
  inputs that *produced* the run — hyperparameters, dataset paths, seeds,
  model config. They are logged once per key and immutable afterwards. Use
  them when the value is something you'd vary to reproduce the experiment.
  InstaNovo logs all scalar config values as params automatically.
- **Tags** (`mlflow.set_tags`, configured via the `tags:` config key) are
  free, descriptive metadata for filtering and grouping in the MLflow UI —
  variant labels, owners, ticket IDs, "this is the run we shipped", etc.
  They are mutable and ad-hoc.

See [this Stack Overflow answer](https://stackoverflow.com/a/72499899) for
the canonical short summary.

Configure tags as a YAML mapping:

```yaml
tags:
  variant: default
  owner: alice
  ticket: AB-1234
```

The legacy `tags: [foo, bar]` list form is no longer supported and will
raise a `TypeError` at startup with a migration hint — switch to a mapping.

## What Gets Logged

### Metrics

| Category | Metrics |
|----------|---------|
| Training | `train/loss_raw`, `train/loss_smooth` |
| Validation | `eval/valid_loss`, `eval/aa_er`, `eval/aa_prec`, `eval/aa_recall`, `eval/pep_recall`, `eval/pep_prec`, `eval/pep_precision_recall_auc`, `eval/pep_precision_coverage_auc`, `eval/aa_precision_coverage_auc`, `eval/pep_recall_at_0.010_fdr`, `eval/pep_recall_at_0.050_fdr`, `eval/pep_prec_at_0.50_coverage`, `eval/pep_prec_at_0.90_coverage`, `eval/pep_recall_group_mean` (with validation groups), `eval/no_prediction_rate`, `eval/precursor_match_rate`, `eval/ece` |
| Validation, per group | `eval_<group>/<metric>` for every validation metric but `valid_loss`, one MLflow section per group |
| Prediction (with targets) | `predict/aa_er`, `predict/aa_prec`, `predict/aa_recall`, `predict/pep_recall`, `predict/pep_prec`, `predict/pep_precision_recall_auc`, `predict/pep_precision_coverage_auc`, `predict/aa_precision_coverage_auc`, `predict/pep_recall_at_<fdr>_fdr` (each FDR in `filter_fdr_threshold`), `predict/pep_prec_at_<c>_coverage` (each coverage in `report_precision_at_coverage`), `predict/no_prediction_rate`, `predict/precursor_match_rate`, and with beams `predict/pep_recall_top_1`, `_3`, `_5` |
| Prediction, per group | `predict_<group>/<metric>` for every metric in the results file, one MLflow section per group |
| Extra evaluations | `eval/<evaluation>.<metric>`, `predict/<evaluation>.<metric>`, and per group in the group's section, e.g. `eval_<group>/identity.pep_recall_il` |
| Optimizer | `optim/lr`, `optim/epoch` |
| Gradients | `optim/grad_norm`, `optim/grad_clipped_frac`, `optim/grad_nonfinite_frac` |
| Throughput | `train/spectra_per_s`, `train/s_per_step`, `train/data_wait_frac` |
| GPU memory | `train/peak_gpu_memory_gib` |
| Dataset | `dataset.training.total_samples`, `dataset.validation.total_samples` |

Every metric is computed once over the whole set (or group), not averaged over batches, so a
validation number equals the same metric from a prediction run over the same spectra. A metric with
nothing to count (e.g. an AUC over fewer than two distinct confidences) is NaN and is not logged. See
[Evaluation Metrics](../reference/metrics.md) for the definitions.

#### Training health

Gradient, throughput and memory metrics are logged every `metrics_logging_steps` steps. Each value covers the steps since the previous log, not the run so far.

| Metric | Description |
|--------|-------------|
| `optim/grad_norm` | Mean total gradient norm before clipping, over the optimizer steps whose norm is finite |
| `optim/grad_clipped_frac` | Fraction of optimizer steps whose gradient norm exceeded `gradient_clip_val` and was clipped |
| `optim/grad_nonfinite_frac` | Fraction of optimizer steps with an infinite or NaN gradient norm. With fp16 mixed precision, the loss scaler skips these steps. |
| `train/spectra_per_s` | Spectra trained on per second, summed over all processes |
| `train/s_per_step` | Seconds per optimizer step. With `grad_accumulation` above 1, one optimizer step spans that many batches. |
| `train/data_wait_frac` | Fraction of step time spent waiting for the next batch from the data loader. Near 0, the model is the bottleneck, near 1, the input pipeline is. |
| `train/peak_gpu_memory_gib` | Peak GPU memory allocated by PyTorch (`torch.cuda.max_memory_allocated`), the maximum over processes. Not logged on CPU. |

Time spent in validation, checkpointing and logging is left out of the throughput metrics.

### Parameters

| Parameter | Description |
|-----------|-------------|
| `started_by` | User who started the run (from local git config or platform-supplied env vars) |
| `git.commit_message` | Git commit message — logged only when the platform supplies `VCS_COMMIT_MESSAGE`/`VCS_SHA` |
| `aichor.experiment_url` | Link back to the originating job — logged only when running on InstaDeep's internal AIchor platform |

### Provenance Parameters

Training and evaluation runs also log, once at the start, what is needed to trace a result to what produced it. MLflow parameters can't change once logged, so a key is never logged twice, values are cut to 500 characters.

| Parameter | Runs | Description |
|-----------|------|-------------|
| `checkpoint.{role}.sha256` | Training, evaluation | SHA-256 of a loaded checkpoint file. A checkpoint directory is hashed as one line per file, holding its relative path and SHA-256, in path order |
| `checkpoint.{role}.residue_set_sha256` | Training, evaluation | SHA-256 of the residue set the checkpoint embeds: one `name mass` line per residue, in checkpoint order |
| `checkpoint.{role}.model_id` | Evaluation | The checkpoint's ID in `models.json`, when it was loaded by ID |
| `model.num_parameters` | Training, evaluation | Number of model parameters |
| `model.vocab_size` | Training, evaluation | Size of the model's vocabulary, special tokens included |
| `model.residue_set_sha256` | Training, evaluation | SHA-256 of the model's residue set, computed as for a checkpoint |
| `env.gpu_type` | Training, evaluation | Names of the visible GPUs, or `none` |
| `env.gpu_count` | Training, evaluation | Number of visible GPUs |
| `env.torch_version`, `env.cuda_version` | Training, evaluation | PyTorch version, and the CUDA version PyTorch was built with (`none` without CUDA) |
| `env.num_processes` | Training, evaluation | Number of processes Accelerate runs |
| `env.mixed_precision` | Training, evaluation | Accelerate's mixed-precision mode: `no`, `fp16` or `bf16` |
| `git.dirty` | Training, evaluation | `true` when tracked files differ from the checked-out commit. Logged only when InstaNovo runs from a Git checkout |
| `data.{split}.rows_read` | Training, evaluation | Rows read for the split |
| `data.{split}.dropped.{check}` | Training, evaluation | Rows a data check drops from the split. A row is counted under the first check that drops it |
| `data.training.precursor_mass_mismatches` | Training | Training rows whose label does not match the precursor mass, when `dataset.validate_precursor_mass` is set. These rows are not dropped |

The checkpoint `{role}` is `resume` for the checkpoint `resume_checkpoint_path` names in training, and `transformer` or `instanovoplus` in evaluation. The `{split}` is `training` and `validation` in training, and `evaluation` in evaluation.

The data checks, in the order they run:

| Check | Drops rows whose |
|-------|------------------|
| `c_terminal_modification` | label has a C-terminal modification |
| `ambiguous_residue` | label uses an ambiguous amino acid code the vocabulary lacks, such as `B` or `X` |
| `unsupported_residue` | label uses another residue the vocabulary lacks |
| `misplaced_n_terminal_modification` | label has an N-terminal modification after the first residue (training only, evaluation stops instead) |
| `charge_out_of_range` | precursor charge is missing or not between 1 and `max_charge` (in evaluation, this check runs first) |

The data checks run when `dataset.perform_data_checks` is set in training, and on every evaluation run. Training counts them over the rows read, before `train_subset` and `valid_subset` sample from them.

### Hyperparameters

All scalar configuration values (int, float, string) are logged as hyperparameters, including:

- Model architecture settings
- Training parameters (learning rate, batch size, etc.)

### Artifacts

- Model checkpoints (when `mlflow_log_checkpoints: True`)
- Best model weights
- Prediction runs with targets: the precision–coverage curves of every group, as
  `precision_coverage/precision_coverage_curves.csv` and `figures/precision_coverage.png` (see
  [Evaluation Metrics](../reference/metrics.md#precision-coverage-curves)), unless
  `mlflow_eval_log_artifacts: False`
- Training: the same curves, overall and per validation group, from the validation the best checkpoint
  follows (or the last one without a checkpoint metric), once at the end of training, as
  `precision_coverage/eval_precision_coverage_curves.csv` and `figures/eval_precision_coverage.png`,
  unless `mlflow_eval_log_artifacts: False`. The AUCs are logged at every validation.
- Evaluation tables (recall by length and by charge, calibration, refinement flips) at
  `evaluation/<prefix>_<name>.csv`, and the calibration plot at `figures/<prefix>_calibration.png`:
  once per prediction run, and in training overwritten at each validation, with the plot drawn once at
  the end (see [Evaluation Metrics](../reference/metrics.md#evaluation-tables))

## Troubleshooting

### MLFlow Connection Issues

If MLFlow can't connect to the tracking server:

1. Check the server is running: `curl http://localhost:5000/health`
2. Verify `MLFLOW_TRACKING_URI` environment variable
3. Check network/firewall settings

### MLFlow Authentication Errors

If you see `401 Unauthorized` or "not authenticated" errors:

1. Ensure credentials are set in your `.env` file:
   ```bash
   MLFLOW_TRACKING_USERNAME=your-username
   MLFLOW_TRACKING_PASSWORD=your-password
   ```
2. Or use token-based authentication:
   ```bash
   MLFLOW_TRACKING_TOKEN=your-api-token
   ```
3. Verify the `.env` file is in your project root
4. Check that `python-dotenv` is loading the `.env` file (it's called automatically in `trainer.py`)

### System Metrics Not Logging

1. Install psutil: `pip install psutil`
2. Ensure `mlflow_log_system_metrics: True`
3. Check GPU drivers are installed for GPU metrics
