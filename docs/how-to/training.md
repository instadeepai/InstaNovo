# How-to: Train InstaNovo Models

This guide explains how to train your own InstaNovo and InstaNovo+ models.

If you want to adapt a pretrained InstaNovo checkpoint to a new domain, residue
vocabulary, or application-specific dataset, see the
[fine-tuning guide](./fine_tuning.md).

## Preparing your data

Before you can start training, you need to have your data in a format that InstaNovo can understand. The easiest way to do this is to use the `SpectrumDataFrame`. See the [how-to guide on using custom datasets](./using_custom_datasets.md) for more details.

### Checking against InstaNovo's validation and test peptides

InstaNovo's [peptide registry](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-data/blob/instanovo-v1.3.0/peptide_registry.parquet)
assigns every peptide in its training corpus to a train, validation or test split. The default dataset config
(`instanovo/configs/dataset/v1.3.0.yaml`) checks the training peptides against it before training starts,
comparing them without modifications and with I read as L:

```yaml
peptide_registry: hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet
peptide_registry_unregistered: warn
```

- If any training peptide is one the registry puts in a validation or test split, training doesn't start. The
  error names examples to remove from the training set, so results on those sets stay comparable with the
  published ones.
- Training peptides missing from the registry are logged as a warning. With
  `peptide_registry_unregistered: error`, training doesn't start instead.
- The dataset config pins the commit of the registry its training data was split with. Only that file is
  downloaded, and then cached.

To train on your own data without the check, set `dataset.peptide_registry=null`, or leave `peptide_registry` out
of your own dataset config. With the check, your training peptides must also be in the registry, or each run warns
about them.

### Leaving out training rows

To train without some rows of the corpus, for example the rows a label-cleaning step flagged, list them instead of
rewriting the files. A list is a Parquet file with two columns: `corpus_file`, the training file, and `row`, the
row's 0-based position in that file as stored. Give one list or several:

```yaml
exclude_rows_path:
  - s3://bucket/cleaning/removal_list.parquet
  - s3://bucket/cleaning/cap100.parquet
```

- A listed file matches a loaded one by its path, or else by its file name, which must then be unique.
- The rows are left out before anything is shuffled across shards (`preshuffle_shards`), so the positions always
  refer to the files as stored. A list therefore fits only the corpus files it was built on.
- It needs `lazy_loading: true`. A listed file that isn't loaded, or a position past its end, stops training.
- Each list's path, sha256 and length, and the number of rows left out, are logged with the run's parameters
  (`dataset.exclude_rows.*`).

A list can record the training files it was built on: each file's name, row count and size, in the list's Parquet
metadata. `instanovo.utils.training_files.write_list` writes a list that way. Before training, each file a list
names is checked against the file in use. If its row count or size differs, the corpus was rebuilt or reshuffled,
the positions would point at other spectra, and training stops. `dataset.exclude_rows_allow_other_files=true` turns
that into a warning. A list that records no files is used with a warning. The check reads only file sizes and
Parquet footers, so it is quick even for a large corpus.

## Data checks

Before training starts, InstaNovo checks the training and validation labels. Each check drops the rows it
rejects and logs how many, unless noted otherwise. `dataset.perform_data_checks=False` turns them all off.

| Check | What happens |
|---|---|
| A residue the vocabulary doesn't have (after `residue_remapping`) | The row is dropped. Ambiguous codes (B, J, X, Z) are named in the log. |
| An N-terminal modification after the first residue: a standalone tag between two residues, as in `PEP-[UNIMOD:1]TIDE` or `PEP[UNIMOD:1][UNIMOD:385]TIDE`. (`PEP[UNIMOD:1]TIDE` is fine: a tag directly after a residue modifies that residue.) | Set by `dataset.misplaced_n_terminal_modifications`: `drop` (the default) drops the row, `raise` stops training before it starts and names up to five such labels. |
| A C-terminal modification: a tag after the last residue, as in `PEPTIDEK-(+21.981943)`, `PEPTIDEK-[UNIMOD:30]` or `PEPTIDE-[UNIMOD:1]` | The row is dropped, and up to five such labels are named. No vocabulary has C-terminal tokens, so these can't be learned. |
| A precursor charge outside 1 to `max_charge` | The row is dropped. |
| `dataset.validate_precursor_mass=True` | Reports how many training labels match their precursor mass within `model.precursor_tolerance_ppm`. Nothing is dropped. |

**Why misplaced N-terminal modifications are dropped:** InstaNovo only ever predicts an N-terminal
modification at the N-terminus, so a label with one mid-sequence can't be learned, and ProForma can't
write it faithfully either. Use `raise` to find and fix such labels in your own data rather than lose
the rows silently:

```bash
instanovo transformer train dataset.misplaced_n_terminal_modifications=raise
```

**In evaluation** (`instanovo predict --evaluation`), a label with an N-terminal modification after the
first residue, or with no residue at all, always stops the run while the data loads, naming up to five
such labels. Its predictions couldn't be scored or written faithfully, so there is no `drop` option.

A label with a C-terminal modification is dropped from evaluation instead, with a warning naming up to
five of them. No checkpoint can predict a C-terminal modification, so these targets can't be scored.

## Training InstaNovo (Transformer)

The InstaNovo transformer model is the base model that performs the initial _de novo_ sequencing.

To train the transformer model, you use the `instanovo transformer train` command. The training process is configured using a YAML file. The default configuration file is `instanovo/configs/instanovo.yaml`.

The training configs `instanovo.yaml`, `instanovoplus.yaml` and `instanovoplus_distill.yaml` take the settings
they share, such as the learning rate, batch size, logging and checkpointing, from `instanovo/configs/train_base.yaml`
and set only what differs. A config's `defaults` list names what it inherits, a value set in the config itself
replaces the inherited one. The trainers have no defaults of their own for these settings: a config that leaves
out one they read stops with a `KeyError` naming it.

To start training with the default configuration, you would run:

```bash
instanovo transformer train
```

You will likely want to customize the training configuration, such as the paths to your training and validation data. You can do this by creating a dataset config file under `instanovo/configs/dataset/` and selecting it, or by overriding specific values from the command line using Hydra syntax.

For example, to use a specific dataset config and override the learning rate:

```bash
instanovo transformer train dataset=my_dataset learning_rate=1e-4
```

A dataset config that inherits `base`, as `my_dataset` would, starts with no
[peptide registry](#checking-against-instanovos-validation-and-test-peptides) and no
[list of rows to leave out](#leaving-out-training-rows). The default dataset config, `v1.3.0`, sets both for the
v1.3.0 training data. If you keep it and override only the paths on the command line, clear both:

```bash
instanovo transformer train \
  dataset.train_path='/path/to/train/*.parquet' \
  dataset.valid_path='/path/to/valid/*.parquet' \
  dataset.exclude_rows_path=null \
  dataset.peptide_registry=null
```

The exclusion list holds positions in the v1.3.0 training files, so it fits no other data: without
`dataset.exclude_rows_path=null`, training stops with a `FileNotFoundError` that names it. Keep
`dataset.peptide_registry` if you want the check described above.

The [configuration reference](../reference/configuration.md#training) lists every training, model and dataset setting
with its default.

To see all the available options for the training command, run:

```bash
instanovo transformer train --help
```

The model architecture is set in [`instanovo/configs/model/instanovo_base.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/model/instanovo_base.yaml).
Each release's `instanovo_base_v<version>.yaml` inherits it and sets only what differs, `min_intensity`, `v1.3.0` is
the default. Editing `instanovo_base.yaml` changes every release. To customize the architecture, override its keys from the command line (e.g.
`model.dim_model=512`), or add a model config that inherits one of them and sets what differs, as
`instanovo_8M.yaml` does, and select it with `model=<name>`.

### Precision

`precision` sets the floating-point precision of training and prediction:
- `fp16`, the default: mixed precision with 16-bit floats,
- `bf16`: mixed precision with bfloat16, which needs an NVIDIA Ampere or newer GPU and falls back to `fp16` on older ones,
- `fp32`: full precision.

Mixed precision needs CUDA, so on a CPU or Apple silicon everything runs in fp32. The released checkpoints were trained in fp16.

```bash
instanovo transformer train precision=bf16
```

## Training InstaNovo+ (Diffusion)

The InstaNovo+ diffusion model can be used in two ways:

- **On its own**, predicting a peptide for each spectrum from scratch.
- **To refine** the predictions of the InstaNovo transformer, or of another model.

The same trained model does both, see [Running only InstaNovo+](predicting.md#running-only-instanovo-diffusion).

Training the diffusion model is similar to training the transformer model. You use the `instanovo diffusion train` command, and the configuration is managed through a YAML file (default: [`instanovo/configs/instanovoplus.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/instanovoplus.yaml)).

To start training the diffusion model, you would run:

```bash
instanovo diffusion train
```

Again, you can customize the configuration by providing your own YAML file or by overriding values from the command line.

To see all the available options, run:

```bash
instanovo diffusion train --help
```

The model architecture is set in `instanovo/configs/model/instanovoplus_base.yaml`, each release's
`instanovoplus_base_v<version>.yaml` inherits it and sets only `min_intensity`, the same value as the transformer
of that release. Customize it the same way as the
transformer's. Its output head is sized from the residue config, so the residues and the architecture are set
independently.

### Distilling InstaNovo+ to 20 diffusion steps

InstaNovo+ is trained in two stages, and the released checkpoints come from the second:

1. `instanovoplus.yaml` trains the model on a 200-step noise schedule.
2. `instanovoplus_distill.yaml` fine-tunes the best stage-1 checkpoint on a 20-step schedule. Refinement
   samples one reverse pass per step, so the 20-step model is about ten times cheaper to run.

```bash
instanovo diffusion train --config-name instanovoplus
instanovo diffusion train --config-name instanovoplus_distill \
    resume_checkpoint_path=checkpoints/instanovoplus-base/model_best.ckpt
```

Stage 2 is fine-tuning, not teacher–student distillation. When the checkpoint's `time_steps` differs from the
config's, loading it drops the stored noise schedule and the model rebuilds it for 20 steps. Use the same model,
dataset and residue configs for both stages. `resume_checkpoint_path` is required: without a stage-1 checkpoint
stage 2 would train a 20-step model from random weights.

Inference assumes a 20-step model: refinement starts at step 15 and scores confidence at steps 3, 8, 13 and 18.
A checkpoint that wasn't distilled refines with almost no noise.

## Reproducing a released model

Each released model has a training recipe, named after its version:

| Recipe | Model | Dataset | Residues |
| --- | --- | --- | --- |
| `instanovo_v1.2.0` | `instanovo_base_v1.2.0` | `v1.2.0` | `v1.2.0` (30) |
| `instanovo_v1.3.0` | `instanovo_base_v1.3.0` | `v1.3.0` | `v1.3.0` (100) |
| `instanovoplus_v1.2.0` → `instanovoplus_distill_v1.2.0` | `instanovoplus_base_v1.2.0` | `v1.2.0` | `v1.2.0` (30) |
| `instanovoplus_v1.3.0` → `instanovoplus_distill_v1.3.0` | `instanovoplus_base_v1.3.0` | `v1.3.0` | `v1.3.0` (100) |

- The v1.2.0 transformer recipe produced both `instanovo-v1.1.0` (step 1,600,000) and `instanovo-v1.2.0`
  (step 2,399,999).
- The InstaNovo+ checkpoint of release 1.2.x is `instanovoplus-v1.1.0`. Its recipes are named after the
  release, like the dataset and residue configs.
- The versioned recipes take their other settings from `instanovo.yaml`, `instanovoplus.yaml` and
  `instanovoplus_distill.yaml`, which select the latest version.

The Makefile runs them, both InstaNovo+ stages included:

```bash
make train_instanovo_v1.3.0
make train_instanovoplus_v1.3.0   # 200 steps, then distils the best checkpoint to 20
```

Set `ARGS` for extra overrides in every stage, `CHECKPOINT_DIR` for where the checkpoints go, and `INSTANOVO`
to launch on several GPUs:

```bash
make train_instanovoplus_v1.3.0 ARGS="num_workers=4" \
    INSTANOVO="accelerate launch --config_file my_accelerate.yaml instanovo/cli.py"
```

`training_steps` and `warmup_iters` count steps per process, so on several GPUs divide them by the number of
GPUs to train on the same number of spectra.

After training, the v1.3.0 targets re-derive the residues inference suppresses for the new checkpoint. They
predict the published validation subsets with nothing suppressed, measure each residue's recall and precision, and rewrite the
`suppression` option: `low_recall.yaml` for the transformer and `low_recall_instanovoplus.yaml` for
InstaNovo+. A modified residue, N-terminal group or non-standard amino acid such as selenocysteine is
suppressed when its predictions are mostly wrong (precision below 0.10) or it is mostly missed (recall below
0.10), and allowed when its recall is clearly above 0.10. Each test is one-sided at 90% confidence, so the
amount of evidence decides, a residue with too little evidence either way keeps its previous setting. I and L
count as different residues, and the 20 standard amino acids are never suppressed. Review the
printed changes and the per-residue report written next to the checkpoint before committing the new list.
The validation subsets are the published v1.3.0 validation sets, which `make download_v1.3.0_data` puts under
`$INSTANOVO_DATA_DIR` (see [Training v1.3.0 from the public data](#training-v130-from-the-public-data)).
To re-derive it for another checkpoint, or with other data or another threshold:

```bash
make suppression_instanovo_v1.3.0 CHECKPOINT=path/to/model.ckpt \
    SUPPRESSION_EVAL_DATA='path/to/held_out/*.parquet' SUPPRESSION_THRESHOLD=0.10
```

### The three v1.3.0 transformer runs

`make train_instanovo_v1.3.0` trains the transformer recipe three times, with seeds 101, 102 and 103, into
`checkpoints/instanovo-v1.3.0-seed<seed>`. The runs differ only in the seed, which sets the initial weights, the
dropout and the order of the training files. Each run is one member of the v1.3.0 ensemble, and the best of them
on validation is the default model. Runs that share a seed start from the same weights and read the same files in
the same order, so they make poor ensemble members.

Like any training run, each run keeps two checkpoints: its final weights, `model_latest.ckpt`, and
`model_best.ckpt`. After training, the weights are chosen on the validation subsets:

1. For each run, score `model_latest.ckpt` and `model_best.ckpt`.
2. Every run ships the kind of weights that scores best overall. For the released runs, that is the final weights.
3. The run that scores best is the default model. `V130_DEFAULT_SEED` names it, and the suppressed residues are
   derived from it (`make suppression_instanovo_v1.3.0`, which reads its `model_latest.ckpt`, or `CHECKPOINT=...`
   for other weights).

The released runs also kept [averaged weights](#averaged-weights): an EMA copy of every checkpoint, and one checkpoint
per 100,000 steps to average. On validation, these scored within 0.1 points of the final weights, so the recipe
doesn't keep them. To keep them anyway, at about 19 GB per run:

```bash
make train_instanovo_v1.3.0 ARGS="ema_decay=0.9999 keep_model_every_interval=True"
```

To train fewer runs, or another seed:

```bash
make train_instanovo_v1.3.0 SEEDS=101          # one run, then the suppressed residues
make train_instanovo_v1.3.0_seed SEED=104      # one more run, nothing else
```

### Training v1.3.0 from the public data

The `v1.3.0` dataset config reads InstaDeepAI's internal storage. The same data is published in the Hugging Face dataset [`InstaDeepAI/InstaNovo-data`](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-data/tree/instanovo-v1.3.0), under the tag `instanovo-v1.3.0`:

| Path | Holds |
| --- | --- |
| `train/` | the 101,527,329 spectra v1.3.0 trained on, after the [cleaning](../reference/models.md#cleaning-the-130-training-data) |
| `excluded/` | the 67,428,456 spectra the cleaning removed |
| `validation/` | the six validation sets of `dataset/v1.3.0.yaml` |
| `test/` | the eight v1.3.0 test sets, the eight biological benchmark sets and nine-species v2 |
| `peptide_registry.parquet` | the [peptide registry](#checking-against-instanovos-validation-and-test-peptides) the data was split with |

Each split is its own config, so loading one downloads only that split. `train` is about 280 GB, `test` 3.6 GB and
`validation` 0.3 GB. With `streaming=True`, `load_dataset` reads the rows as you iterate instead of downloading the
split first, which is the way to look at `train`:

<!-- skip: next "reads from Hugging Face" -->
```python
from datasets import load_dataset

train = load_dataset("InstaDeepAI/InstaNovo-data", split="train", revision="instanovo-v1.3.0", streaming=True)
validation = load_dataset("InstaDeepAI/InstaNovo-data", "validation", split="validation", revision="instanovo-v1.3.0")
test = load_dataset("InstaDeepAI/InstaNovo-data", "test", split="test", revision="instanovo-v1.3.0")
```

The `uncleaned` config reads `train/` and `excluded/` together: all 168,955,785 spectra before the cleaning. Every
row names the corpus file and row it comes from (`corpus_file`, `row`). A row of `excluded/` also lists the
cleaning rules that removed it (`removed_by`).

To train, download the data, then select the `v1.3.0_public` dataset config, which reads the downloaded files:

```bash
make download_v1.3.0_data                     # about 280 GB, into ./data; set INSTANOVO_DATA_DIR to put it elsewhere
make train_instanovo_v1.3.0 ARGS="dataset=v1.3.0_public"
make train_instanovoplus_v1.3.0 ARGS="dataset=v1.3.0_public"
```

`make download_v1.3.0_data` downloads `train/` and `validation/`. `train/` holds only the rows v1.3.0 trained on,
so `dataset=v1.3.0_public` needs no list of rows to leave out.

`InstaDeepAI/InstaNovo-data` holds the data of every InstaNovo release from v1.3.0 on:
- each release has a tag (`instanovo-v1.3.0`, `instanovo-v1.4.0`), which is never moved once released,
- `main` holds the latest release, so a load without `revision=` changes when the next release lands. Pass the tag,
- each release is also pinned by commit hash next to its tag (`V130_DATA_COMMIT` in the Makefile, the commit in
  `peptide_registry` in `dataset/v1.3.0.yaml`), so a pinned download can't change.

Any dataset config can read files from a Hugging Face repository in place, with paths of the form `hf://datasets/<owner>/<name>@<revision>/<path>`, globs included.

Training drops some rows as it reads them: residues outside the vocabulary in `residues/v1.3.0.yaml`, charges outside 1 to 10, and peptides over 40 tokens. Those rows are kept in `train/`, so it matches what v1.3.0 read.

## Averaged weights

Both trainers can keep an exponential moving average (EMA) of the weights next to the trained ones. The weights
after any one step carry noise from the last few batches. An average over many steps smooths that noise out, and it
can score better on held-out spectra than the weights it was averaged from. Whether it does depends on the run.

The average is a second copy of the model. After each update it moves a small part of the way towards the current
weights:

```text
average = ema_decay × average + (1 − ema_decay) × current weights
```

With `ema_decay` 0.9999, each update moves the average 0.01% of the way. Recent steps count most, and older ones
fade out gradually: the last 10,000 updates make up about 63% of the average, and the last 46,000 about 99%. A decay
closer to 1 averages over more steps.

It is off by default. Turn it on with a decay, for example 0.9999:

```bash
instanovo transformer train ema_decay=0.9999
```

Training itself never reads the average, so the trained weights are the same with or without it. Every model
checkpoint gets a copy with the averaged weights, named `<checkpoint>_ema.ckpt`, which loads like any other
checkpoint, score both and keep the better one. The accelerator state stores the average as `ema_state.pt`, so a
resumed run continues it. `ema_update_interval` sets how many training steps pass between updates (default 1). With
an interval of 10, the same decay averages over 10 times as many steps.

## Experiment Tracking

InstaNovo uses MLFlow for experiment tracking to help you monitor training progress, compare experiments, and reproduce results. MLFlow tracking is enabled by default.

### Quick Setup

In your config file:

```yaml
mlflow_enabled: True  # Set to False to disable all MLFlow tracking
mlflow_tracking_uri: "http://localhost:5000"  # Optional: defaults to local sqlite:///mlflow.db
mlflow_experiment_name: "my_experiment"  # Optional: defaults to current git branch
mlflow_log_system_metrics: True
```

### Viewing Results

Start the MLFlow UI to view your experiments:

```bash
mlflow ui
```

Then open http://localhost:5000 in your browser.

For detailed information on experiment tracking configuration, including MLFlow Model Registry and system metrics tracking, see the [Experiment Tracking Guide](./experiment_tracking.md).
