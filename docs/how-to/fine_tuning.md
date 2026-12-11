# How-to: Fine-Tune InstaNovo

Fine-tuning adapts a pretrained InstaNovo transformer checkpoint to a new
experimental domain, residue vocabulary, instrument distribution, organism set,
or peptide class. It should start from a validated pretrained checkpoint and a
well-defined supervised dataset of matched spectra and peptide labels.

For general training mechanics, see [How-to: Train InstaNovo Models](./training.md).
This guide focuses on the decisions that are specific to fine-tuning.

## When to fine-tune

Fine-tuning is useful when the pretrained model is close to the target task but
needs additional adaptation. Typical examples include:

- adding or emphasizing post-translational modifications,
- adapting to a new sample type, instrument, fragmentation method, or organism
  group,
- improving performance on a curated dataset where high-confidence labels are
  available.

Fine-tuning is not a substitute for data. Very small datasets can be useful for
checking that a workflow is wired correctly, but they should be treated as proof
of concept runs. A reliable domain adaptation effort needs enough labelled
spectra to cover the target peptide space, charge states, precursor masses,
fragmentation patterns, instruments, organisms, and relevant PTMs.

[InstaNovo-P](https://github.com/instadeepai/InstaNovo-P) is a useful reference
example of a successful fine-tuning effort. The accompanying
paper in [Nature Communications 17, 9277 (2026)](https://www.nature.com/articles/s41467-026-75138-x)
describes a phosphorylation-specific model built from a pretrained InstaNovo
checkpoint. The InstaNovo-P repository documents a large phosphoproteomics
training set with 2.57 million phosphorylated PSMs from 29 PRIDE projects,
UNIMOD PTM notation, held-out evaluation, and gradual unfreezing.

For a small end-to-end proof-of-concept workflow, see the
[PXD059455 InstaNovo fine-tuning PR](https://github.com/Harper199751/fine_tuning_instanovo_Wenjing_right/pull/1).
That PR fine-tunes InstaNovo on a wastewater metaproteomics dataset, starting
from the official `instanovo-v1.2.0` checkpoint and following the same
fine-tuning principles described below. The dataset is small, so treat it as a
reproducibility example rather than evidence that the resulting checkpoint is a
broadly useful domain model.

## Prepare the dataset

Start from high-confidence peptide-spectrum matches and the corresponding MS/MS
peak lists. Keep the label source and spectrum source explicit, especially when
labels come from a search engine and spectra come from public raw or peak-list
files.

The training shards should be annotated `SpectrumDataFrame` files. At minimum,
each row needs:

- `sequence`: peptide sequence in the same residue notation used by the model,
- `precursor_mz`: precursor m/z,
- `precursor_charge`: precursor charge,
- `mz_array`: MS2 peak m/z values,
- `intensity_array`: MS2 peak intensities.

Use [UNIMOD notation](https://www.unimod.org/modifications_list.php) for PTMs,
matching the model's configured vocabulary. For example, oxidation of methionine
should be represented as `M[UNIMOD:35]`, carbamidomethylated cysteine as
`C[UNIMOD:4]`, and phosphorylation as `S[UNIMOD:21]`, `T[UNIMOD:21]`, or
`Y[UNIMOD:21]` when those residues are in the configured vocabulary. Do not train
on plain peptide labels if the spectra contain modifications that should be
learned or preserved.

Build train, validation, and test splits before training. Prefer split
boundaries that test generalization rather than memorization:

- raw file or experiment splits for dataset-specific workflows,
- project splits for multi-project datasets,
- homology-aware peptide splits when evaluating sequence generalization,
- separate external validation datasets when available.

Keep metadata such as raw file, scan number, spectrum ID, precursor mass error,
and label provenance when possible. These columns make it easier to audit
matching errors and compare baseline and fine-tuned predictions.

## Configure fine-tuning

The settings below, and the rest, are listed with their defaults in the
[configuration reference](../reference/configuration.md#training).

Use `resume_checkpoint_path` to initialize the model from a pretrained
checkpoint:

```yaml
resume_checkpoint_path: /path/to/instanovo-v1.2.0.ckpt
```

This is different from `resume_accelerator_state`, which resumes an interrupted
training job with optimizer, scheduler, and trainer state. For a new fine-tuning
run, use `resume_checkpoint_path`, only use `resume_accelerator_state` when
continuing the same run.

Loading `resume_checkpoint_path` is not strict, so a checkpoint can start a model
with a different vocabulary or layers it lacks. The trainer logs and records
what the checkpoint could not supply: `missing_state_keys` keep the model's
initialisation, `reinitialised_state_keys` hold fresh rows for residues the
checkpoint doesn't have, and `unexpected_state_keys` are checkpoint entries the
model ignores. Check them before trusting validation numbers from early steps.

Choose conservative optimization settings. Fine-tuning typically uses a lower
learning rate than training from scratch, validation before training, best
checkpoint selection, and enough training steps to revisit the dataset multiple
times:

```yaml
learning_rate: 5e-6
weight_decay: 1e-6
gradient_clip_val: 10.0
lr_scheduler: cosine
validate_before_training: true
checkpoint_metric: valid_loss
checkpoint_metric_mode: min
```

Compute training control values from the actual training split. In the current
trainer, `training_steps`, `validation_interval`, and `checkpoint_interval` are
trainer steps over dataloader batches. With `N` training spectra and
`train_batch_size = B`, use:

```text
steps_per_epoch = ceil(N / B)
training_steps = steps_per_epoch * target_epochs
```

`grad_accumulation` changes the effective batch size and optimizer update
frequency, but it does not change how many dataloader batches are needed to pass
over the training split. For example:

```yaml
train_batch_size: 16
grad_accumulation: 4
predict_batch_size: 64
training_steps: 312        # 6 * ceil(831 / 16)
validation_interval: 52    # ceil(831 / 16)
checkpoint_interval: 52
warmup_iters: 15
```

Avoid very short fixed-step runs as evidence of fine-tuning. If a run sees only
a small fraction of the training spectra, it is mainly a smoke test.

## Use gradual unfreezing

Gradual unfreezing reduces the risk of overwriting pretrained representations
too quickly. Start with the prediction head and sequence embeddings, then
unfreeze deeper parts of the model as validation loss stabilizes. InstaNovo-P is
an example of this pattern applied at scale for phosphoproteomics.

The current fine-tuning scheduler supports step- or epoch-based schedules. An
epoch-based schedule, such as the packaged one you select with
`+finetune=default`, turns epochs into steps with an estimate of the epoch
length: the unfiltered training set size divided by `train_batch_size` times
the number of processes. Spectra the data loader filters out make real epochs
shorter than that. A step-based schedule is easiest to make reproducible because
it does not depend on that estimate. A `finetune` block sets all three of
`unfreeze_format`, `verbose` and `unfreeze_schedule`:

```yaml
finetune:
  unfreeze_format: start_step
  verbose: true
  unfreeze_schedule:
    - start_step: 0
      params:
        - head.bias
        - head.weight
        - aa_embed.weight
    - start_step: 52
      params:
        - decoder.*
    - start_step: 104
      params:
        - "*"
```

Tune the phase boundaries to the dataset size. For a small proof-of-concept
dataset, unfreezing the decoder and then the full model after one or two passes
over the training split is often more informative than keeping almost the entire
model frozen for the whole run. For larger datasets, slower unfreezing can be
appropriate.

## Example config and command

The most reproducible pattern is to keep a project-specific config file under
version control and pass only paths or run-specific values on the command line.
Keep it in a directory of your own, for example `configs/my_finetune.yaml`. It
starts from the packaged `instanovo` config, which Hydra finds through
`hydra.searchpath`, and sets what differs.

A project config should include the data paths, pretrained checkpoint, training
schedule, and unfreezing schedule:

```yaml
defaults:
  - instanovo
  - _self_

hydra:
  searchpath:
    - pkg://instanovo.configs

dataset:
  train_path: /data/my_dataset/*train*.parquet
  valid_path: /data/my_dataset/*valid*.parquet
  exclude_rows_path: null # The default's list fits only the v1.3.0 training files.
  peptide_registry: null # Or keep it to check against InstaNovo's validation and test peptides.

resume_checkpoint_path: /models/instanovo-v1.2.0.ckpt
model_save_folder_path: /outputs/my_finetuned_model

train_batch_size: 16
grad_accumulation: 4
predict_batch_size: 64
learning_rate: 5e-6
weight_decay: 1e-6
warmup_iters: 15
training_steps: 312
validation_interval: 52
checkpoint_interval: 52
checkpoint_metric: valid_loss
checkpoint_metric_mode: min

finetune:
  unfreeze_format: start_step
  verbose: true
  unfreeze_schedule:
    - start_step: 0
      params:
        - head.bias
        - head.weight
        - aa_embed.weight
    - start_step: 52
      params:
        - decoder.*
    - start_step: 104
      params:
        - "*"
```

Then run training with that config:

```bash
instanovo transformer train \
  --config-path configs \
  --config-name my_finetune
```

`--config-path` is an absolute path or one relative to the current directory.

You can still override paths or other run-specific values from the command line,
but keep the fine-tuning schedule in YAML so it is easy to review and reproduce.

## Evaluate the result

Always evaluate the fine-tuned checkpoint against the original pretrained
checkpoint on the same held-out test split. Report both aggregate metrics and
the failure modes that matter for the target task.

Recommended checks include:

- amino-acid precision, amino-acid recall, and amino-acid error rate,
- peptide precision and peptide recall
  ([definitions](../reference/metrics.md), residue-level numbers from v1.2.0 and before aren't comparable with v1.3.0 and later),
- precursor-mass error filtering, such as the number of predictions within
  `20 ppm`,
- PTM-specific precision, recall, and localization metrics when fine-tuning for
  modifications,
- regression checks on unmodified peptides if the fine-tuning target adds PTMs,
- qualitative inspection for repeated-token predictions, invalid modification
  syntax, and obvious spectrum-label mismatches.

Keep the prediction CSVs, metric summaries, config, checkpoint hash, and dataset
metadata together. A fine-tuning run is only useful if another person can
identify exactly which data, labels, configuration, and checkpoint produced the
reported result.

## Common pitfalls

- Starting from a checkpoint path that does not actually load the pretrained
  model weights.
- Using plain peptide strings when the target task requires UNIMOD-annotated
  PTMs.
- Freezing nearly all parameters for the full run.
- Using a learning rate so small that the model cannot adapt.
- Training for a handful of batches and treating that as a completed
  fine-tuning experiment.
- Validating on spectra that are too similar to the training split.
- Reporting only fine-tuned metrics without comparing to the original
  pretrained checkpoint.
