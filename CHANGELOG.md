# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Greedy search never picks the padding token. A sequence with no residue left that fits the precursor mass ends with what it has, instead of taking padding and its score.
- A checkpoint download whose connection drops partway through, such as one that stops with `ChunkedEncodingError: Connection broken: ConnectionResetError(104, 'Connection reset by peer')`, picks up where it stopped. The bytes already written are kept and the rest is requested with a `Range` header, with the same backoff as the first request. A server that sends the whole file again is read from the start. The download fails, and leaves nothing in the cache, after six drops in a row that bring no new bytes, or when the server gives a different size for the file. A server that gives no size no longer fails the size check. Downloads read 1 MiB at a time instead of 1 KiB.

### Changed

- pandas is no longer a direct dependency. `MLFlowTracker.log_mlflow_evaluation` and `MLFlowTracker.log_evaluation_dataset` take a polars DataFrame and convert it to pandas only for MLflow, and the trainer writes `splits.csv` with polars. pandas stays installed, since MLflow requires it.

## [1.3.0] - 2026-12-10

The transformer is retrained on a cleaned corpus and ships with two more seeds that predict as an ensemble, and an alpha InstaNovo+ checkpoint ships beside it. Check these changes before upgrading from 1.2. Each is described in full below.

- Python 3.11 or newer is required.
- `instanovo predict` no longer refines with InstaNovo+ by default. Pass `--with-refinement` to turn it on.
- The decoders never predict the residues on the default `low_recall` suppression list, the ones the v1.3.0 transformer mostly gets wrong. The `suppression` config group picks another list.
- Configs set the precision as `precision: fp16`, `bf16` or `fp32`, instead of `fp16: True` or `False`.
- Tolerances are named after their unit. The decoders' `mass_tolerance`, a fraction, is now `precursor_tolerance_ppm`, and so is the model config's `precursor_mass_tol`.
- Residue-level metrics match a residue within 20 ppm instead of 0.1 Da, so `aa_*` numbers can be lower than 1.2's on the same predictions.
- Predictions write N-terminal modifications as one ProForma group, such as `[UNIMOD:5][UNIMOD:385]-PEPTIDEK`, and beam columns hold ProForma strings.
- Training and evaluation drop labels with a C-terminal modification.
- MLflow replaces TensorBoard and Neptune. Unused config keys, arguments and `instanovo.constants` names are removed.
- Dependency floors are higher, among them pyteomics 5.0, hydra-core 1.3.8 and MLflow 3.15.0.

### Added

- Added PTM precision and recall (`ptm` evaluation: `ptm_recall`, `ptm_prec`, and a table per modification), logged overall and per group in prediction runs and validation. A modified residue counts only when the prediction has the same residue with the same modification. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#modified-residues).
- Added peptide recall per distinct peptide (`per_peptide` evaluation: `pep_recall_per_peptide`, `n_peptides`, `top_peptide_share`), logged overall and per group in prediction runs and validation, so a few heavily repeated peptides cannot dominate a set's recall unnoticed. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#recall-per-peptide).
- Added sequence-identity peptide and residue precision and recall (`identity` evaluation: `pep_recall_strict`, `pep_recall_il` and the rest), logged overall and per group in prediction runs and validation. The mass-based metrics count residues of identical mass, such as I for L or deamidated N for D, as matches at any tolerance, these do not. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#sequence-identity).
- The v1.3.0 runs with seeds 101 and 103 are published as `instanovo-v1.3.0-seed101` and `instanovo-v1.3.0-seed103`, and `instanovo-v1.3.0-seed102` is another name for `instanovo-v1.3.0`. With `instanovo-v1.3.0` (seed 102) they predict as a three-seed ensemble, the most accurate way to predict with v1.3.0. See [The v1.3.0 ensemble](https://instadeepai.github.io/InstaNovo/how-to/predicting/#the-v130-ensemble).
- Transformer prediction can combine several checkpoints of one recipe as an ensemble: `ensemble_models` in the inference config lists the checkpoints that decode with `instanovo_model`, and per spectrum the answer most of them give wins. The `ensemble_agreement` column counts the checkpoints that gave it. See [Ensemble of checkpoints](https://instadeepai.github.io/InstaNovo/how-to/predicting/#ensemble-of-checkpoints).
- Prediction runs with targets report what the spectra can tell apart: `cleavage_coverage`, `fully_determined_rate` and `pep_recall_up_to_ambiguity` (peptide recall when a prediction no observed b or y fragment distinguishes from the label counts as right), overall and per group. `fragment_tolerance_ppm` (20) sets the fragment tolerance. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#what-the-spectra-can-tell-apart).
- Training and evaluation runs record how residues were matched (`Metrics.settings()`: matching rule, tolerances, `prefix_only`) as MLflow parameters, and prediction runs add them to the grouped results file, so a residue-level number can be traced to the rule that produced it.
- Validation with groups reports `pep_recall_group_mean`, peptide recall averaged over groups with each group weighted equally, which `checkpoint_metric` can select on.
- Prediction runs and validation report peptide recall at 1% as well as 5% FDR, and peptide precision at 50% and 90% coverage (`pep_prec_at_0.50_coverage`, `pep_prec_at_0.90_coverage`), overall and per group. `filter_fdr_threshold` takes a list of FDRs (default `[0.01, 0.05]`), and `report_precision_at_coverage` sets the coverages.
- Spiked-in calibration standards (the 40 PROCAL peptides spiked into every ProteomeTools pool, the Biognosys iRT peptides and the other JPT retention-time and quality-control peptides) are held out of training and validation and evaluated as a test group of their own. The peptide registry labels them `test`.
- Added MLflow experiment tracking for training and evaluation runs. It replaces TensorBoard and Neptune, see Removed.
- Added Polars extension types for spectrum data frames, registered when `instanovo` is imported.
- Added explicit names for the ambiguous amino acid codes that can appear in labels.
- `SpectrumDataFrame` writes mzML and mzXML files with `write_mzml` and `write_mzxml`, and checks that every spectrum is well formed with `validate_data`.
- A `cu130` extra for development installs with uv, for Blackwell GPUs (B200, RTX 50 series). It needs NVIDIA driver 580 or newer.
- When an NVIDIA driver is loaded but PyTorch can't use the GPU, InstaNovo logs why (the driver version and the PyTorch build's CUDA version, or the GPU's compute capability the build has no kernels for) before falling back to the CPU.
- Evaluation reports a residue substitution table: which residue is predicted for which, by name, with insertions and deletions, from the same alignment as `aa_recall`. Prediction writes it beside the results file and logs it to MLflow with a heatmap and per-residue precision and recall, training logs it at each validation, overwritten in place, with the rates of I/L, K/Q and F/oxidised M confusions as scalars. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#residue-substitutions).
- Training counts the training spectra and peptides that carry each residue, logs them and stores them in the checkpoint. With them, training and prediction runs report each residue's recall against its training data: a table, the rank correlation and the residues clearly above or below the trend as scalars, and one plot at the end. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#recall-against-training-data).
- `InstaNovo.load`, `InstaNovoPlus.load` and their `from_pretrained` take `strict` (default `True`). A checkpoint whose keys don't match the model raises `IncompleteCheckpointError` naming them, so prediction and evaluation refuse it, with `strict=False` the model loads and lists them in `missing_state_keys` and `unexpected_state_keys`. The trainer records what `resume_checkpoint_path` could not supply in `missing_state_keys`, `unexpected_state_keys` and `reinitialised_state_keys`.
- Added the precision-coverage AUC as ProteoBench computes it, close to Casanovo's, at peptide and residue level (`pep_precision_coverage_auc`, `aa_precision_coverage_auc`). Prediction runs report it overall and per group and save the curves as a table and a plot, training logs it at each validation. The existing peptide precision–recall AUC is renamed from `auc` to `pep_precision_recall_auc` (`predict/pep_precision_recall_auc`, `<group>_pep_precision_recall_auc`, `Metrics.calc_pep_precision_recall_auc`, `calc_auc` still works), so the two AUCs cannot be mistaken for each other. Its value is unchanged: the area under precision against recall, sampled at 21 points, at most the peptide recall. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#precision-coverage-curves).
- Evaluation reports peptide and residue recall by peptide length and by precursor charge, a calibration table of peptide precision against confidence with its expected calibration error (`ece`), and, in InstaNovo+ refinement runs, how often refinement turns a wrong prediction right or a right one wrong. Prediction writes the tables beside the results file and logs them to MLflow with one calibration plot, training logs them at each validation, overwritten in place, with `ece` as a scalar, and plots calibration once at the end. Training also logs the precision–coverage curves and their plot once at the end, from the validation the best checkpoint follows. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#evaluation-tables).
- Validation during training logs `pep_prec`, `pep_precision_recall_auc`, the precision-coverage AUCs and `pep_recall_at_0.050_fdr` per group as well as overall. Training and prediction runs report `no_prediction_rate` and `precursor_match_rate`, and prediction runs that decode with beams report `pep_recall_top_1`, `pep_recall_top_3` and `pep_recall_top_5`, overall and per group. Prediction runs log every per-group metric to MLflow, not only to the results file. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/#decoding).
- Training logs gradient norm and clipping (`optim/grad_norm`, `optim/grad_clipped_frac`, `optim/grad_nonfinite_frac`), throughput over the logging window (`train/spectra_per_s`, `train/s_per_step`, `train/data_wait_frac`) and peak GPU memory (`train/peak_gpu_memory_gib`) to MLflow.
- A [configuration reference](https://instadeepai.github.io/InstaNovo/reference/configuration/) lists every training and inference setting with its default, unit and description. It is generated from the comments in the configs.
- Training and evaluation runs log provenance parameters to MLflow: the SHA-256 and residue-set hash of each loaded checkpoint, and its `models.json` ID, the model's parameter count and vocabulary size, the GPUs, CUDA and PyTorch versions, process count and mixed-precision mode, the rows read and the rows each data check drops, and whether the Git working tree was dirty. See [Experiment Tracking](https://instadeepai.github.io/InstaNovo/how-to/experiment_tracking/).
- `SpectrumDataFrame.count_rows` counts the rows that satisfy a Polars expression, file by file in lazy mode.
- Python 3.14 is supported.
- The v1.3.0 residue set, `residues/v1.3.0.yaml`, has 100 residues: the 20 standard amino acids, selenocysteine, and 79 modified residues and N-terminal modifications, listed with their UNIMOD names and masses in the [modifications reference](https://instadeepai.github.io/InstaNovo/reference/modifications/). `residues/v1.2.0.yaml` holds the 30 residues of v1.2.0. Prediction uses each checkpoint's own residue set.
- A `suppression` config group sets the residues the decoders never predict (`suppressed_residues`). `low_recall`, the default, lists the residues the v1.3.0 transformer mostly gets wrong on the validation set, with precision or recall below 10%, and those with too few examples to judge. `new_in_v1_3_0` lists the residues v1.2.0 does not have, and `suppression=none` turns suppression off. Residues a checkpoint does not have are skipped, so v1.2.0 checkpoints decode as before. See [Suppressed Residues](https://instadeepai.github.io/InstaNovo/reference/modifications/#suppressed-residues).
- Training checks its peptides against InstaNovo's peptide registry, which assigns every peptide of InstaNovo's data to train, validation or test. `dataset.peptide_registry` names the registry file, as an `hf://datasets/...`, `s3://` or local path, and null skips the check. `dataset/v1.3.0.yaml` pins the registry the v1.3.0 data was split with. Training stops when a training peptide is a validation or test peptide, compared without modifications and with I read as L. `dataset.peptide_registry_unregistered` decides whether training peptides missing from the registry warn (the default) or stop training, and the environment variable `INSTANOVO_PEPTIDE_REGISTRY_UNREGISTERED` overrides it.
- `dataset.exclude_rows_path` leaves listed training rows out without rewriting the data. It takes one Parquet list, or several, with the columns `corpus_file` and `row`, the 0-based position of the row in that training file as stored, from a local, `s3://` or `hf://datasets/...` path. A list that records the training files it was built on is checked against the files in use, and training stops when they differ. `dataset.exclude_rows_allow_other_files: True` warns instead. `SpectrumDataFrame` takes the same rows as `exclude_rows`. See [Leaving out training rows](https://instadeepai.github.io/InstaNovo/how-to/training/#leaving-out-training-rows).
- The v1.3.0 transformer can be retrained from its data on Hugging Face, in the dataset `InstaDeepAI/InstaNovo-data` at the tag `instanovo-v1.3.0`. It holds the training rows, the rows the cleaning removed with the rules that removed each one, the validation and test sets, and the peptide registry. Retention times are in seconds for every source. `make download_v1.3.0_data` downloads the training and validation sets, about 280 GB, and `dataset=v1.3.0_public` trains on the copy under `INSTANOVO_DATA_DIR`. `dataset/v1.3.0.yaml` reads the registry from the same commit. `SpectrumDataFrame` expands `hf://datasets/...` globs. See [Training](https://instadeepai.github.io/InstaNovo/how-to/training/#training-v130-from-the-public-data).
- Training can keep an exponential moving average of the weights, for the transformer and InstaNovo+. With `ema_decay` set, for example to `0.9999`, every checkpoint except `model_best.ckpt` gets a copy, `<name>_ema.ckpt`, that holds the averaged weights and loads like any checkpoint. `ema_update_interval` (default 1) sets the steps between updates. The average is saved with the accelerator state, so a resumed run continues it. EMA is off by default and never changes the weights training uses. See [Averaged weights](https://instadeepai.github.io/InstaNovo/how-to/training/#averaged-weights).
- Prediction output has a `confidence` column, `exp(log_probs)`, the probability of the predicted sequence.
- Greedy, beam and knapsack beam search decode from a key/value cache, so each step runs only the newest residue through the decoder. It works with every existing checkpoint, and `use_kv_cache: False` turns it off. Predictions are the same up to floating-point rounding. On a laptop GPU, five-beam prediction at the default precision ran about 7 times faster. Models with `use_flash_attention` decode without the cache. See [Decoding speed](https://instadeepai.github.io/InstaNovo/how-to/predicting/#decoding-speed).
- `inference/nine_species_v2.yaml` scores a checkpoint on ProteoBench's public nine-species v2 benchmark. It reads the MGF that `make download_nine_species_v2` downloads and remaps the benchmark's mass-offset spellings. Run `instanovo predict --config-name nine_species_v2`. See [Benchmarking on nine-species v2](https://instadeepai.github.io/InstaNovo/how-to/predicting/#benchmarking-on-nine-species-v2).
- A `models.json` entry can carry a `note`, which `from_pretrained` logs as a warning when it loads that checkpoint. `instanovo-v1.0.0` warns that its cysteine predictions are unreliable.

### Changed

- The registry scripts read and write the peptide registry in `InstaDeepAI/InstaNovo-data` and keep its `training_releases` column. `finalize_registry.py` adds the release to `training_releases` of the peptides training keeps and no longer labels the others `reserved`, and `check_registry_agreement.py` refuses a registry with a split other than `train`, `validation` and `test`.
- `instanovo predict`, `instanovo transformer predict` and `instanovo diffusion predict` predict with the v1.3.0 checkpoints by default (`inference/v1.3.0.yaml`). `--config-name v1.2.0` predicts with v1.2.0. The v1.3.0 InstaNovo+ ships as an alpha, `instanovoplus-v1.3.0-alpha`: a checkpoint from part-way through its distillation to 20 diffusion steps.
- `instanovo predict` no longer refines with InstaNovo+ by default. The v1.3.0 InstaNovo+ checkpoint is an alpha release, while a better checkpoint is still training. `--with-refinement`, `refine=true` or a config that sets `refine` turns it on, as does giving an InstaNovo+ model when nothing sets `refine`. `instanovo diffusion predict` still refines the predictions in `refinement_path` by default. See [Making predictions](https://instadeepai.github.io/InstaNovo/how-to/predicting/#basic-prediction).
- Prediction is seeded by default (`seed: 42`), so running it again on the same data gives the same InstaNovo+ predictions. InstaNovo+ samples at every diffusion step, so unseeded runs gave different InstaNovo+ and refined predictions each time. The transformer's predictions never varied. Pass `seed=null` for unseeded runs. A different batch size or number of GPUs still changes the InstaNovo+ samples.
- MLflow metric names put each validation or prediction group in its own section, and an extra evaluation's metrics in the section of the set they describe. MLflow groups charts by the part of a name before the first `/`, so a group's metrics used to be mixed in with the whole set's, and each extra evaluation had a section of its own. A group's metrics now carry the whole set's names. Dashboards and queries that read the old names need the new ones:

  | Before | After |
  |---|---|
  | `eval/<group>_<metric>` | `eval_<group>/<metric>` |
  | `eval/<group>_ece` | `eval_<group>/ece` |
  | `eval/<evaluation>/<metric>`, such as `eval/identity/pep_recall_il` | `eval/<evaluation>.<metric>`, such as `eval/identity.pep_recall_il` |
  | `eval/<evaluation>/<group>_<metric>` | `eval_<group>/<evaluation>.<metric>` |
  | `eval/substitutions/<name>`, `eval/substitutions/<group>_<name>` | `eval/substitutions.<name>`, `eval_<group>/substitutions.<name>` |
  | `eval/recall_vs_training/<metric>` | `eval/recall_vs_training.<metric>` |
  | `predict/fragment/<metric>`, `predict/fragment/<group>_<metric>` | `predict/fragment.<metric>`, `predict_<group>/fragment.<metric>` |

  Prediction runs follow the same rules with `predict` in place of `eval`. The whole set's core metrics, such as `eval/pep_recall`, and the `train/` and `optim/` metrics keep their names. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/).
- Beam search, knapsack beam search and greedy search stop running the model on a spectrum once all its beams have finished. They used to score every spectrum of a batch until the last one finished. The predictions are the same. With 5 beams, 20,000 nine-species spectra took 186 s instead of 300 s in full precision on one GPU. Reported by [@sword-nan](https://github.com/sword-nan) in [issue 144](https://github.com/instadeepai/InstaNovo/issues/144).
- `aa_prec` and `aa_recall` count each residue's match at most once. When a prediction repeats a residue next to an error, the matching from both ends could match the same target residue twice, so a peptide such as `SNMTCF` predicted as `SGGMTCCF` scored all 6 residues as right instead of 5. On about 100,000 test predictions of a v1.3.0 candidate model no value changes, since beam search rarely returns such a prediction.
- Transformer training keeps the checkpoint with the highest `pep_recall_group_mean` as `model_best.ckpt`, instead of the lowest validation loss, which stops following peptide recall late in training. Set `checkpoint_metric: valid_loss` and `checkpoint_metric_mode: min` for the old behaviour. A validation with no value for the metric is never the best.
- The `[TRAIN]` console line reports seconds per step, spectra per second and the data-wait share over the steps since the previous line, instead of averages since training started, and estimates the time left from that window's rate and the steps still to run, so the estimate is also right after resuming.
- The v1.3.0 transformer recipe trains three runs, with seeds 101, 102 and 103. `make train_instanovo_v1.3.0` trains one run per seed in `SEEDS` into `checkpoints/instanovo-v1.3.0-seed<seed>`, and `make train_instanovo_v1.3.0_seed SEED=<seed>` trains one. Each run is a member of the v1.3.0 ensemble, and the best on validation is the default model: seed 102, with its final weights, ships as `instanovo-v1.3.0`. Like any training run, each run keeps its final weights, `model_latest.ckpt`, and `model_best.ckpt`. `make suppression_instanovo_v1.3.0` reads the default run's `model_latest.ckpt`.
- The inference configs are named after their release. `inference/default.yaml` is now `inference/v1.2.0.yaml`, and `inference/v1.3.0.yaml` predicts with the v1.3.0 checkpoints, changing only the model ids. `instanovo predict` uses the latest released version's config. Replace `--config-name default` with `--config-name v1.2.0` or `v1.3.0`.
- InstaNovo+ refinement runs always write the predictions they refined, as `unrefined_predictions` (`instanovoplus_unrefined_predictions` in a combined run), not only when `refine_all` is off.
- Residue-level metrics judge a residue by its relative mass error: a predicted residue matches when it is within 20 ppm of the target's mass, instead of 0.1 Da. At 0.1 Da, swaps such as K for Q (284 ppm apart) and F for oxidised M (224 ppm) counted as correct. The cumulative window that keeps the two sequences aligned stays at 0.5 Da. Both thresholds and their units are configurable (`residue_ind_mass_threshold`, `residue_ind_mass_units`, `residue_cum_mass_threshold`, `residue_cum_mass_units`), see the residue matching tolerance reference. Casanovo and casanovoutils keep 0.1 Da, so set `residue_ind_mass_threshold=0.1 residue_ind_mass_units=da` to compare with their numbers ("Comparing with Casanovo" in the metrics reference).
- `SpectrumDataFrame.to_dataset(in_memory=False)` memory-maps data that is already in memory from a temporary Arrow file under `TMPDIR`, instead of building the dataset in RAM through pandas. Prediction uses it, which cuts the peak memory of loading a large input several-fold.
- More arguments, attributes and constants that hold a tolerance are named after its unit, as the config keys are. `SpectrumDataFrame.validate_precursor_mass` takes `tolerance_ppm` instead of `tolerance`, `Knapsack.get_feasible_masses` takes `tolerance_da` instead of `tolerance`, and `centroid` takes `max_gap_da` instead of `max_gap`. `meets_precursor_mass` and the decoders' mass-filtering methods take `tolerance_da` instead of `mass_target_delta`, a tolerance in Da despite its name. The InstaNovo+ predictors' `precursor_tolerance` attribute is now `precursor_tolerance_ppm`, and `MODIFICATION_MASS_TOLERANCE` and `RESIDUE_MASS_CHANGE_TOLERANCE` end in `_DA`. Code that passes these arguments by keyword must use the new names.
- The decoders' precursor tolerance is set in the inference config as `precursor_tolerance_ppm`, and the decoders' `mass_tolerance` argument, a fraction, is now `precursor_tolerance_ppm`, in ppm. Decoding also allows the isotopes `isotope_error_range` allows, instead of always one. The defaults are now 20 ppm and up to two ¹³C isotopes (`isotope_error_range: [0, 2]`), instead of 50 ppm and one. Training validation decodes with the model config's `precursor_tolerance_ppm` and `isotope_error_range`.
- Renamed tolerance keys and arguments after their unit. The model config's `precursor_mass_tol` is now `precursor_tolerance_ppm`, and `remove_precursor_tol` is now `remove_precursor_tol_da`, as is the matching argument and attribute of `TransformerDataProcessor` and `DiffusionDataProcessor`. `Metrics.matches_precursor`'s `prec_tol` argument is now `precursor_tolerance_ppm`. Checkpoints saved with the old key names still load: their config is read under the new names. Training configs that set the old keys must be updated.
- The training and inference configs set the precision as `precision: fp16`, `bf16` or `fp32`, instead of `fp16: True` or `False`. Replace `fp16=True` with `precision=fp16` and `fp16=False` with `precision=fp32`. A command-line override of `fp16` stops with Hydra's `Could not override 'fp16'`, and a config that still sets `fp16` stops with a `ValueError` naming `precision`. `bf16` needs an Ampere or newer GPU and falls back to `fp16` with a warning on older ones. Without CUDA the run is fp32.
- InstaNovo+ model configs use the transformer's names for its size. `dim` is now `dim_model`, `nheads` is now `n_head`, and `layers` is now `decoder_layers`. `encoder_layers` is always set: it used to default to `layers`. InstaNovo+ checkpoints saved with the old names still load, with `layers` setting both depths unless the checkpoint gives `encoder_layers`. Configs and command-line overrides that set the old keys, such as `model.dim=512`, must be updated. Fine-tuning InstaNovo+ on a new residue set initialises the new residues' embedding rows for the model's width, instead of always for a width of 768.
- Residue-level metrics are not comparable with v1.2.0 and before. `aa_prec` and `aa_recall` now match residues from both ends of a peptide. v1.2.0 and before matched from the N-terminus only, so a single wrong residue or N-terminal modification voided every residue after it. For the same predictions, both are higher than in v1.2.0: by 3.6 to 8.4 percentage points on ProteoBench's nine-species v2 benchmark, depending on the decoding. `Metrics(..., prefix_only=True)` reproduces the old numbers. Matching from both ends leaves the peptide-level metrics and `aa_er` unchanged. The 20 ppm per-residue threshold lowers the peptide-level metrics slightly: on ProteoBench, 72.80% of peptides match at 0.1 Da and 72.78% at 20 ppm. See [Evaluation Metrics](https://instadeepai.github.io/InstaNovo/reference/metrics/).
- Profile-mode MS2 spectra are centroided before prediction. A spectrum counts as profile mode when it has at least 20 points and more than half of them lie within 0.05 Da of the previous point, centroided spectra pass through unchanged. On three profile-mode evaluation sets this raised a v1.3.0 candidate model's peptide recall by 4.3 to 6.2 percentage points. Set `centroid_profile_spectra: False` in the inference config to turn it off.
- `precursor_mz` is now read from the selected ion rather than the centre of the isolation window, which moves the reported precursor for every spectrum whose window is not centred on it.
- mzML retention times are converted to seconds, honouring the unit given in the file.
- `DiffusionDecoder.decode` names its per-beam log probabilities `predictions_log_probability_beam_{i}`, as the beam search decoders do, and no longer returns `prediction_token_log_probabilities` or `prediction_token_log_probabilities_beam_{i}`, which held only `None`. InstaNovo+ scores whole sequences only, so its `token_log_probs` output column stays empty.
- Training, inference and the fine-tuning scheduler read the keys the training, inference, model and fine-tuning configs declare without a fallback in the code, so a config that lacks one stops with a `KeyError` naming it instead of running with a value from the code. The settings that only some configs set, such as the data loading, checkpointing and MLflow settings, moved to `train_base.yaml` and `inference/base.yaml`, so every config has them. A `finetune` block written in a config must set `unfreeze_format` and `verbose` as well as `unfreeze_schedule`, and `instanovoplus_distill` takes `enable_verbose_logging: False` from `train_base.yaml`.
- Validation metrics are computed over the whole validation set, as prediction runs compute them, instead of averaging per-batch values. Training curves of `aa_er`, `aa_prec`, `aa_recall`, `pep_recall` and `pep_prec` therefore shift slightly from those of earlier runs. `valid_loss` is still the mean of the per-batch losses. `checkpoint_metric` can name any overall validation metric.
- Raised dependency floors, including accelerate 1.15.0, datasets 5.0.1, hydra-core 1.3.8, MLflow 3.15.0 and pyteomics 5.0.
- InstaNovo requires typer 0.29.3 or newer. Since 0.26, typer bundles its own copy of Click, so the CLI keeps working once Click 9 removes helpers that older typer releases import.
- `pip install "instanovo[cu126]"` alone no longer gives a CUDA 12.6 PyTorch. With pip, the extras don't choose a PyTorch build: PyPI's PyTorch 2.13 on Linux is built for CUDA 13.0 and needs NVIDIA driver 580 or newer. The installation guide says which PyTorch to install first for older drivers, older GPUs and CPU-only machines, with driver 580 or newer, `pip install "instanovo[cu130]"` is enough.
- Trainer subclasses return named results. `setup_data_processors` returns `TrainValid(train=..., valid=...)`, `get_predictions` returns `Predictions(predictions=..., targets=...)`, `load_datasets` returns `LoadedDatasets` and `build_dataloaders` a `TrainValid`. They are frozen, keyword-only dataclasses that can't be unpacked by position, so training and validation, or predictions and targets, can't be swapped.
- InstaNovo now requires matchms 1.0. It reads and writes MGF files exactly as before. Installs no longer pull in `sparsestack`, and `networkx` is no longer held below 3.5.
- Training configs are versioned after the release they reproduce. `dataset/default.yaml` is replaced by `dataset/v1.2.0.yaml` and `dataset/v1.3.0.yaml`, and `residues/default.yaml` by `residues/v1.2.0.yaml`. `residues/pride_extended.yaml` is removed. `model/instanovo_base_v1.2.0.yaml`, `instanovo_base_v1.3.0.yaml`, `instanovoplus_base_v1.2.0.yaml` and `instanovoplus_base_v1.3.0.yaml` change the shared `instanovo_base.yaml` and `instanovoplus_base.yaml` only in `min_intensity`: 0.01 for v1.2.0 and 1e-6 for v1.3.0, for both models. The recipes `instanovo_v1.2.0`, `instanovo_v1.3.0`, `instanovoplus_v1.2.0` and `instanovoplus_v1.3.0`, with their `instanovoplus_distill_*` stages, reproduce each released model, and so do `make train_instanovo_v1.2.0`, `train_instanovo_v1.3.0`, `train_instanovoplus_v1.2.0` and `train_instanovoplus_v1.3.0`. `instanovo transformer train` and `instanovo diffusion train` train with the v1.3.0 data, residues and model settings. Replace `dataset=default` with `dataset=v1.2.0` or `dataset=v1.3.0`, and `residues=default` with `residues=v1.2.0`.
- InstaNovo+ sizes its residue embedding and output head from the residue set, and a `model.vocab_size` that disagrees stops training. `instanovoplus_distill.yaml` requires `resume_checkpoint_path`, the checkpoint of the first stage, instead of training a 20-step model from random weights.
- The shipped training dataset configs read their files under `INSTANOVO_DATA_ROOT` (default `/data`) instead of fixed mount points. Set it to the folder that holds the data.
- Fine-tuning on a residue set that differs from the checkpoint's keeps the trained rows of every shared residue. `residue_conflict_resolution` defaults to `name`. It moves each shared residue's embedding and output rows to that residue's index in the new set, and only residues the checkpoint lacks get fresh rows. The old default, `delete`, reinitialised both layers. `partial`, which kept rows by position, is removed, use `name` instead. A checkpoint with the same residues in another order now has its rows remapped. Before, it loaded unchanged and each moved residue used another residue's weights.
- The inference configs read labels with the residue remapping the v1.3.0 training data used (`inference/residue_remapping/v1.3.0.yaml`), so evaluation reads a mass-delta spelling such as `R(+0.984016)` as the token the model predicts. A label whose remapped token is missing from the model's residue set is dropped as an unsupported residue, where it used to fail at encoding.
- InstaNovo+ prediction and refinement honour `suppressed_residues`, and keep N-terminal modifications at the first position as the transformer decoders do (`disable_terminal_residues_anywhere`, on by default).
- Training drops labels that place an N-terminal modification after the first residue, and logs how many it dropped with examples. Set `dataset.misplaced_n_terminal_modifications: raise` to stop training instead. Evaluation stops before predicting when a label has such a modification, or has no residue at all, and names up to five of them.
- Labels that spell a standalone N-terminal modification as a mass delta or formula, such as `[+25.979265]-` or `(+25.98)`, are read as the vocabulary's one token of that mass. The mass must match within half the last decimal place written, and at least 2 mDa. Masses that match no single token stay as written.
- Annotated data (`is_annotated=True`) treats a label of `None`, `nan`, `NaN`, `<NA>` or `null`, a blank label, or a label that is only `_` or `.` wrappers as missing. Loading stops with the number of such rows, as it does for a null label. Before, the text was read as a peptide.
- Predictors return Polars DataFrames. `predict()` of `TransformerPredictor`, `DiffusionPredictor` and `CombinedPredictor` returns a `polars.DataFrame` instead of a pandas one, and `postprocess_predictions` and `calculate_metrics` take one. Call `.to_pandas()` on the result to get the old type. The files written are unchanged.
- S3 paths take their endpoint from `AWS_ENDPOINT_URL` instead of `S3_ENDPOINT`. The credentials still come from `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Rename `S3_ENDPOINT` to `AWS_ENDPOINT_URL`.
- InstaNovo requires PyTorch 2.13 or newer, below 2.15, on every platform, macOS included, which was held below 2.8. The `cu124` extra is removed, install `instanovo[cu126]` or `instanovo[cu130]` instead.
- InstaNovo requires polars 1.36.1 or newer, the first release with the extension type base class its data types build on.
- mzML and mzXML files are read a batch of spectra at a time, and the peak arrays stay as the parser returns them, so loading or converting a large file no longer holds it in memory twice.
- Knapsack beam search builds its knapsack chart as a vectorised closure, on the GPU when there is one. On a laptop GPU, a 1,000 Da chart for a 133-residue vocabulary took 173 s and now takes about 1 s.
- Knapsack beam search checks which residues can still reach the precursor mass with a table of gaps between reachable masses, one byte per chart entry, built once per device. Before, each step gathered every chart row in the mass window, a temporary tensor of 0.5 to 2.3 GB at a five-beam batch on a 133-residue vocabulary. On an RTX 5060 Ti that check took 4 to 17 ms a step and now takes 0.3 to 1.2 ms, with a temporary tensor of about 1 MB. The allowed residues are the same.
- The code is type checked with [ty](https://github.com/astral-sh/ty) instead of mypy, in pre-commit and CI, including the notebooks. `SpectrumDataFrame.to_polars(return_lazy=False)` and `to_dataset(in_memory=True)` are typed to return a `DataFrame` and a `Dataset`. The InstaNovo-P notebook uses the current data loading and decoding API.

### Removed

- `TransformerDataProcessor` and `DiffusionDataProcessor` no longer take `return_str`. A batch's `peptides` are always encoded residue indices. To get the peptide strings back, decode them: `["".join(residue_set.decode(peptide)) for peptide in batch["peptides"]]`. The tutorials show how.
- The encoder output reduction `full`, which no decoder implemented, is no longer accepted: `encoder_output_reduction` is `mean`, `max` or `sum`, and a run that saves encoder outputs with any other value stops with a `ValueError` before decoding.
- Removed the fallback peptide metrics in `MLFlowTracker`, which matched residues by position under the real metric names. Without a `Metrics` object the MLflow evaluation now leaves out the peptide precision–recall curve.
- Removed support for Python 3.10, which reached end of life in October 2026. The minimum is now Python 3.11.
- Removed the unused `signalrcore`, `gsutil` and `boto3` dependencies. `s3fs` brings the `botocore` it needs. Without a `boto3` requirement of its own, pip on Python 3.11 and 3.12 no longer fails to find versions that fit together.
- Removed the unimplemented `SpectrumDataFrame.load_pointnovo`, `write_pointnovo` and `export_predictions`, which only raised `NotImplementedError`.
- Removed the `strict` argument of `SpectrumDataFrame.concatenate`, which had no effect.
- Removed the `save_beams` inference key, which had no effect. Beam columns are written whenever `num_beams` is above 1.
- Removed methods nothing called: `InstaNovo.idx_to_aa` and `batch_idx_to_aa`, `InstaNovoPlus.prepare_fine_tuning`, `MLFlowTracker.log_evaluation`, `AccelerateDeNovoTrainer.prepare_batch` and `convert_interval_to_steps`, `TrainingState.unstep_epoch`, and `Timer.get_rate_str` and `get_step_time_str`. `InstaNovo.idx_to_aa` read an attribute the model does not have, so it could not run.
- Removed `instanovo.constants.SHUFFLE_BUFFER_SIZE`, `shuffle_buffer_size` in the training config sets the buffer size.
- Removed `MSColumns`, `MS_TYPES`, `DATASETS_COLUMNS`, `DIFFUSION_BASE_STEPS` and `PRECURSOR_DIM` from `instanovo.constants`. The Polars extension types in `instanovo.types.polars` replace the first three: `MzArray`, `IntensityArray`, `PrecursorMz`, `PrecursorCharge`, `PrecursorMass` and `RetentionTime`, each with its column name as `COLUMN_NAME`. Nothing read the other two.
- Removed the `jiwer` dependency. The residue error rate (`aa_er`) is computed directly on the token lists with `rapidfuzz`, which jiwer used underneath, and gives the same values.
- Removed the `use_legacy_format` argument of `InstaNovoPlus.save`. `InstaNovoPlus.load` still reads checkpoints in the legacy folder format.
- Removed TensorBoard and Neptune logging. MLflow is the only experiment tracker. `tb_summarywriter` and `use_neptune` are gone, `tensorboard_logging_steps` is now `metrics_logging_steps`, and `tags` is a mapping of labels, such as `variant: default`, instead of a list. The `tensorboard` and `neptune` dependencies are removed.
- Removed configuration keys that nothing read: `blacklist`, `diffusion_s`, `epochs`, `validation_axis_type`, `save_weights_only`, `data_type`, `use_basic_logging`, `n_preds`, `pred_refine_col`, `pred_col`, `pred_tok_col`, `instanovo_id_col`, `instanovoplus_id_col`, `instanovo_predictions_path` and `instanovo_preds_path`. Remove any overrides that set them. InstaNovo+ refinement reads its input from `refinement_path`.
- Removed the convolutional peak encoder (`conv_peak_encoder`), which failed on any input. A checkpoint whose config turns it on raises `ValueError` when loaded.

### Fixed

- Training on Apple silicon with `mps=true` or `device=mps` works. It stopped at start-up with `Key 'force_fp32' is not in struct`, because selecting MPS set `force_fp32`, an inference setting a training config doesn't have.
- Unfreeze schedules given in epochs (`start_epoch` or `duration_epochs`), such as the packaged schedule selected with `+finetune=default`, work. Training used to stop at start-up with `steps_per_epoch must be specified for epoch-based scheduling`, because the trainer never gave the scheduler the epoch length. It now passes its estimate, the unfiltered training set size divided by `train_batch_size` times the number of processes, which the start-up log also reports. The comment in `finetune/default.yaml` said to select it with `finetune=default`, it needs `+finetune=default`.
- Training on your own data with the default dataset config and only `dataset.train_path` and `dataset.valid_path` overridden stopped with a bare `FileNotFoundError` for `exclude_train_rows.parquet`, the v1.3.0 list of training rows to leave out. A missing list now stops training with a message that names `dataset.exclude_rows_path` and says to set it to null. The training and fine-tuning guides show both settings to clear for your own data, `dataset.exclude_rows_path` and `dataset.peptide_registry`, where they mentioned only the registry.
- `--config-path` takes an absolute path, or one relative to the current directory. The commands read every path relative to the installed `instanovo/utils/` directory, so an absolute path stopped with `config_path in initialize() must be relative` and a relative one rarely named the directory meant. A relative path that isn't a directory under the current one is still read from `instanovo/utils/`, so `../configs` keeps naming the packaged configs. The fine-tuning guide's example project config starts from the packaged `instanovo` config through `hydra.searchpath`, where it had no defaults list.
- Evaluation and training no longer abort at exit with `Tcl_AsyncDelete: async handler deleted by the wrong thread` on a machine with a display, after the results were written. InstaNovo drew its figures (calibration, precision against coverage, residue substitutions, recall against training data and the evaluation histograms) through pyplot, which used the display's Tk backend, and a Tk figure freed by another thread, such as a logging thread, broke Tk. The figures are now drawn without pyplot, so no GUI backend is involved, and `MPLBACKEND=Agg` is no longer needed.
- The getting-started notebook prepares spectra as `instanovo predict` does. It built `TransformerDataProcessor` with the processor's defaults, so with v1.3.0 it dropped peaks below 1% of the most intense one where the checkpoint keeps them down to 1e-6. It now reads the peak filter from the checkpoint's config and leaves out spectrum_utils. Its InstaNovo+ processor does the same and, like the command, passes the transformer's predictions without an end token.
- Beam search and knapsack beam search drop a beam that has no candidate left. They used to keep it alive with a PAD token, so it held its slot until `max_length` and could be reported although it never finished, sometimes with a token log probability of 0 in place of one of its residues. Decoding now stops once every beam has finished or been dropped. On 185 nine-species spectra with 10 beams and the knapsack, 30 reported beams were such unfinished beams, none of them a top-1 prediction, and prediction took 2.6 s instead of 4.2 s. Reported by [@sword-nan](https://github.com/sword-nan) in [issue 144](https://github.com/instadeepai/InstaNovo/issues/144).
- Runs no longer start with matplotlib's `generated new fontManager` line. InstaNovo's logging hides matplotlib's INFO messages, its warnings still show.
- A file with a column the column map renames onto a column it already has, such as `Scan number` next to `scan_number`, loads. The renamed column fills the existing column's missing values, where loading used to stop with `DuplicateError`. Where both hold a value, the existing column keeps its own, and a warning counts the rows that differ.
- On AIchor, a checkpoint kept for every interval (`keep_model_every_interval`, `keep_accelerator_every_interval`) is deleted from the pod's local disk once it is uploaded. The bucket keeps them all. Before, they piled up on the pod until it ran out of its 50 GiB and was evicted: nine checkpoints of a 492M-parameter model are enough. All processes now finish writing an accelerator state before it is uploaded, so the upload no longer misses a process's random state.
- The metrics that compare residues by name read a label in a remapped spelling as the vocabulary token it maps to, as the mass-based metrics already did. With the remapping `M(+15.99)` → `M[UNIMOD:35]`, a label `PEM(+15.99)K` and a prediction `PEM[UNIMOD:35]K` counted as a match for peptide recall but as an error for `compute_aa_er`, the same-residue (identity) metrics and the PTM metrics, and as two peptides for the per-peptide recall. `ResidueSet.remap` gives a token list in the vocabulary's spelling. Prediction and training were not affected: they score targets decoded from the encoded peptides, which are already in the vocabulary's spelling.
- Prediction loads data with 4 DataLoader workers by default instead of 16, and never with more workers than the CPUs it may run on. On Windows and macOS every worker is a new Python process that imports PyTorch again. On Windows, 16 workers took 6.8 GB more memory than none and could stop prediction with a `MemoryError`, 4 took 0.7 GB more. On a GPU, prediction with 4 workers is as fast as with 16. Set `num_workers` in the inference config to change it. Reported by [@41ison](https://github.com/41ison) in [issue 143](https://github.com/instadeepai/InstaNovo/issues/143).
- A cached pretrained checkpoint that fails to load is deleted and downloaded again only when its size differs from the server's. A complete download that fails to load, for instance because a newer PyTorch refuses something in it, is kept and the error raised, where every load used to delete it and download it again only to fail the same way. Reported by [@41ison](https://github.com/41ison) in [issue 143](https://github.com/instadeepai/InstaNovo/issues/143).
- Training no longer logs polars' deprecation warning for `is_in` when it counts the rows the label checks drop.
- `eval/train_loss` is the mean training loss over the epoch's batches. The summed loss was divided by one less than the batch count, so it read high, and an epoch of one batch divided by zero.
- `get_git_branch` returns `None` when GitPython is not installed, as `get_user` does, instead of raising a `NameError`.
- InstaNovo+ distillation (stage 2, `instanovoplus_distill*.yaml`) starts again. Its config set `validation_interval` and `checkpoint_interval` to 0.25, which the trainer read as a step count, so stage 2 stopped at start-up with `ValueError: Unknown format code 'd'`. It now validates and checkpoints every 100,000 steps, as stage 1 does, and training refuses an interval that isn't a positive whole number of steps, naming the setting.
- Training and prediction runs end their MLflow run with the status of how they ended: FINISHED when they complete, FAILED on an error, and KILLED when SIGTERM or Ctrl-C stops them. A run that crashed was marked FINISHED, and one whose job a scheduler cancelled stayed RUNNING.
- InstaNovo+ trains in the mixed precision its config sets. Its training step ran outside the autocast, so it trained in float32 whatever `mixed_precision` said. In fp16 a step is about 2.4 times faster on one H100, with the same loss.
- Spectra without a precursor charge are skipped with a message that says so. A charge left out, empty or written as 0 reads as missing in MGF, mzML and mzXML files. An mzML charge of 0 used to stop loading with a `TypeError`, and an mzXML precursor without attributes failed to read. Prediction reports the spectra without a charge apart from those with a charge outside 1 to `max_charge`, and says that DIA data, which has no precursor charges, is not supported. `validate_data` reports a missing charge and a negative one as separate checks. [Use Your Own Datasets](https://instadeepai.github.io/InstaNovo/how-to/using_custom_datasets/#what-each-spectrum-needs) lists what each spectrum needs. Reported by [@vtsiamis88](https://github.com/vtsiamis88) in [issue 118](https://github.com/instadeepai/InstaNovo/issues/118).
- Training validates and saves a checkpoint at its last step, also when `training_steps` isn't a multiple of `validation_interval` or `checkpoint_interval`. Such a run used to stop without either, so its last steps were never validated and its final weights never saved.
- With InstaNovo+ refinement, `log_probs` and `confidence` are the transformer's log probability of the reported sequence, refined or not. They were InstaNovo+'s own probability, close to 1 for almost every spectrum, which made FDR filtering of refined output fail. InstaNovo+'s probability stays in `instanovoplus_prediction_log_probability`.
- `SpectrumDataFrame.write_csv` output loads back with `load_csv`, or as an input file. `load_csv` parses `mz_array` and `intensity_array` from the lists `write_csv` writes (`[100.5, 200.25]`), before, it could not load any spectra.
- `str()` of a `SpectrumDataFrame` works again: it failed on polars 2, which removed the `glimpse` argument it used, and for any frame built from a DataFrame.
- `Metrics.calc_pep_precision_recall_auc` (and `calc_auc`) accepts confidences as an array as well as a list, it used to crash on an array. With no finite confidence it returns NaN.
- The MLflow evaluation's peptide precision–recall curve is drawn when some rows have no confidence, it was silently left out.
- `SpectrumDataFrame.to_polars(return_lazy=False)` on lazily read non-parquet input keeps each spectrum's `source_file`, instead of replacing it with the path of a temporary parquet file.
- Decoding a model trained with flash attention encodes the spectra as training did: padded peaks take the learned padding embedding instead of being masked out. The decoders' first step ran the masked encoder and decoder.
- Peptide and amino-acid precision are NaN, not 1.0, when no prediction is kept, for example in a group with no predictions or above a threshold that keeps none. Training validation averages them with `np.nanmean`.
- The v1.3.0 residue masses match UNIMOD: phosphorylation (`S`, `T`, `Y` `[UNIMOD:21]`) was 0.000331 Da light, from a rounded 79.966, and formylation on serine (`S[UNIMOD:122]`) 0.000005 Da light. A test now checks every v1.3.0 token against UNIMOD's `delta_mono_mass`. The v1.2.0 masses are unchanged, so its released checkpoint keeps the masses it was trained with.
- `InstaNovo.load` and `from_pretrained` return the config as a `DictConfig` for released checkpoints too. `instanovo-v1.2.0` and earlier store it as a plain dict, which `load` returned unchanged unless the config was overridden, so `config.n_peaks` failed on them.
- Recall at a given FDR no longer reports 0 with a NaN threshold when some spectra have no confidence (a row without a prediction): those spectra count in the recall denominator and are left out of the ranking.
- `instanovo transformer …` and `instanovo diffusion …` work with typer 0.29, which a fresh install resolves: they stopped with `Invalid value for 'ctx'` because the main command's context parameter wasn't annotated `typer.Context`.
- An mzML file named `.mzXML`, or an mzXML file named `.mzML`, is read by its content, with a warning, instead of failing with `KeyError: 'msLevel'` or reading no spectra.
- For MGF input, `scan_number` is read from `SCANS`, when it holds a scan number, range or list, or from the `TITLE`, instead of being the spectrum's position in the file. A spectrum name in `SCANS`, as some ProteomeTools-derived files have, gives no scan number.
- Labels with a C-terminal modification, such as `PEPTIDEK-(+21.981943)`, are recognised as such. Training drops them with their own message, and evaluation drops them with a warning instead of stopping and calling them misplaced N-terminal modifications.
- Five configuration keys were read from a level no configuration declared them at, so they were silently ignored. `compile_model` was among them and never took effect, costing about a quarter of training throughput. For InstaNovo+ it compiles the transition model, which the loss and the decoder call.
- `perform_data_checks` is read from the dataset configuration, where it is declared, so setting it has an effect.
- Runs are seeded from the `seed` in the configuration.
- Wheels now contain every Hydra configuration group and `py.typed`, so an installed package can start its CLI and ships its type information.
- The knapsack window is masked to each row's own span instead of a shared one.
- The trainer loads checkpoints written by 1.1.0 and 1.2.0.
- Model keys are saved and loaded without the prefix that `torch.compile` adds, so a compiled run's checkpoint loads in an uncompiled one.
- The training shuffle buffer is filled from one shard at a time, instead of opening every shard at once.
- Downloads that time out or are rate limited are retried, and an error page is no longer cached as if it were a checkpoint.
- DataLoader workers start with `fork` on Linux, which was lost when the default changed.
- The 8M model is built with the six layers its configuration asks for.
- Filtering log sections no longer blanks the per-group evaluation results.
- mzXML retention times are read in seconds, like mzML and MGF ones, they were stored in minutes.
- Adjacent N-terminal tags in any order, such as `[UNIMOD:385][UNIMOD:5]-PEPTIDEK`, tokenize as the vocabulary's composite token. In the reversed order they were two tokens, so a correct prediction scored as a wrong peptide and a training label had two N-terminal tokens.
- `InstaNovoPlus.save` writes the checkpoint format the trainer writes, so `InstaNovoPlus.load` reads what it saves. With `temp_dir` set outside AIchor, the file is moved to the requested path instead of staying in `temp_dir`, under AIchor, or when the path is an `s3://` URI, it is uploaded to S3.
- The sanity validation (`num_sanity_val_steps`) and the validation before training (`validate_before_training`) run in evaluation mode, without dropout, as later validations do, so a run's first validation metrics compare with the rest.
- With lazily loaded training data and no `preshuffle_shards`, the training stream leaves out the rows `filter_rows` drops. That includes the validation peptides `valid_subset_of_train` holds out, which training used to see.
- Gradual unfreezing during fine-tuning (`finetune`) freezes and unfreezes the model's own parameters. It used to act on a copy of the weights, so every layer trained from the first step.
- Training a transformer with `use_flash_attention: True` works. Its encoder passed m/z and intensity to the peak encoder as two arguments and failed.
- Beam search and knapsack beam search rank a beam that reaches the precursor mass with its last residue among the beams that match the precursor. For a beam that never finished, the match was judged one residue early, so such a beam ranked below beams that miss the precursor.
- `suppressed_residues` applies to beam search and knapsack beam search, not only to greedy decoding. A decoder no longer empties the list it is given, so a second decoder built from the same config also suppresses those residues.
- InstaNovo+ log probabilities are never positive, so `confidence` is never above 1. Rounding in the score of very confident predictions could make it slightly positive.
- Predictions write valid ProForma. Several N-terminal modifications form one group closed by one hyphen, `[UNIMOD:5][UNIMOD:385]-PEPTIDEK`. Before, the hyphen followed the first one, which ProForma parsers reject. Beam columns (`predictions_beam_<k>`, and the per-model columns of combined runs) are ProForma strings too, with the tokens in `*_tokenised` columns. A prediction made only of N-terminal modifications is reported as no prediction.
- In a grouped results file (`result_file_path`), InstaNovo+ runs record `instanovo_plus_model`, `refine` and `refine_all`, instead of the transformer's model and beam settings.
- Appending to the results file keeps the earlier rows as written. They were read back and rewritten on each run, losing digits each time.
- `SpectrumDataFrame[i]` returns the right row for lazily loaded, unshuffled Parquet shards. Rows after the first shard came from the wrong position.
- `SpectrumDataFrame.sample_subset` on Parquet-backed data draws each file's rows from one seeded generator. Files of the same size used to get the same rows, `seed=0` was ignored, and NumPy's global random state was reseeded.
- `instanovo transformer predict` creates the directory of an `output_path` set in the config, as the other predict commands do.
- InstaNovo+ scales its refinement schedule to the model's diffusion time steps. Refinement started at step 15 and scored sequences at steps 3, 8, 13 and 18 whatever `time_steps` the model had, so a 200-step model refined from step 15 of 200 and barely changed the transformer's prediction. A 200-step model now starts at step 150 and scores at steps 30, 80, 130 and 180. 20-step models, every released one included, decode as before. `DiffusionDecoder.decode` refuses a `start_step` or `eval_steps` outside the model's schedule.
- `instanovo predict --with-refinement` runs InstaNovo+ in eval mode. It refined with the model's dropout on, which added noise to every refinement, and on Apple silicon it stopped with `scaled_dot_product_attention for MPS does not support dropout`.

### Security

- Stopped trusting the compromised eMudhra emSign certificate authority.
- Upgraded 23 packages carrying open security advisories.
- The lockfile has OpenTelemetry 1.45.2, which MLflow installs with InstaNovo, clearing a denial of service in its `traceparent` parsing (GHSA-mf5v-w3w3-f6cg). The development and documentation tools soupsieve, Tornado and wcmatch are upgraded past their advisories too, except soupsieve on Python 3.11.0 to 3.11.4, which its fixed releases don't support.
- InstaNovo+ checkpoints, and the checkpoint, accelerator state and averaged weights that training resumes from, are loaded with `weights_only=True`. Loading them can no longer run code a file carries. Reported by [@alokito](https://github.com/alokito) in [issue 139](https://github.com/instadeepai/InstaNovo/issues/139).
- PyTorch 2.13 is the minimum, which clears the open PyTorch security advisories, among them the `torch.load` remote code execution in the PyTorch 2.4 the `cu124` extra pinned.

## [1.2.2] - 2025-12-05

### Fixed

- Corrected the PyPI publishing workflow's package version.

## [1.2.1] - 2025-12-05

### Fixed

- Corrected release CI and made documentation publication tolerate skipped upstream jobs.

## [1.2.0] - 2025-12-05

### Added

- Added multi-GPU training and prediction through Accelerate.
- Added fine-tuning configuration and support for the smaller InstaNovo+ model.
- Added configurable presets for local and Aichor Accelerate environments.

### Changed

- Reworked transformer and diffusion training and prediction around shared trainer and predictor components.
- Improved beam-search and knapsack decoding performance and added negative-mass support to knapsack decoding.
- Reorganized the command-line interface, configuration hierarchy, documentation, and continuous-integration workflows.

### Fixed

- Predictions write an N-terminal modification followed by a hyphen, as ProForma requires: `[UNIMOD:5]-GEEEEDDDSLSK` instead of `[UNIMOD:5]GEEEEDDDSLSK`, which ProForma parsers reject. Reported by [@aukeheerdink](https://github.com/aukeheerdink) in [issue 114](https://github.com/instadeepai/InstaNovo/issues/114).

## [1.1.4] - 2025-06-13

### Fixed

- Fixed diffusion sampling and model-checkpoint downloads.

## [1.1.3] - 2025-06-10

### Added

- Added the `instanovoplus-v1.1.0` checkpoint and an InstaNovo-P notebook.
- Added multi-sample diffusion prediction with configurable refinement controls.
- Added named validation-data groups and optional source-file and spectrum-ID columns in spectrum data frames.
- Added configurable S3 upload and temporary-download handling.

### Changed

- Updated inference defaults and model performance documentation for the new checkpoints.

## [1.1.2] - 2025-05-14

### Added

- Added the InstaNovo-P phosphoproteomics checkpoint and inference configuration.
- Added automatic device selection and an InstaNovo v0.1-versus-v1.1 comparison notebook.

### Changed

- Restored documentation builds and test coverage reporting.

## [1.1.1] - 2025-03-31

### Added

- Added sample spectra and updated the getting-started notebook with diffusion usage.

### Fixed

- Automatically select the diffusion device when loading models and use an independent spectrum-data-frame instance for diffusion.

## [1.1.0] - 2025-03-28

### Added

- Added the InstaNovo+ diffusion model, including training, prediction, refinement, and pipeline configurations.
- Added a unified command-line interface and model checkpoint loading and saving support.
- Added dataset presets for Massive-KB, Extended Massive-KB, nine-species, and phosphoproteomics data.
- Added an InstaNovo logo, CLI reference graphics, DOI metadata, and expanded documentation.

### Changed

- Updated the core data handling, decoding, model training, and prediction workflows for the v1.1 model family.

## [1.0.1] - 2025-01-21

### Added

- Added model metadata, charge validation, and updated notebooks and inference configuration.

### Fixed

- Prevented a division-by-zero error when predicting on small sample files.
- Improved scaled-dot-product-attention handling and data conversion coverage.

## [1.0.0] - 2024-10-09

### Added

- Added the InstaNovo v1.0 model code, packaged configuration presets, and model download utilities.
- Added greedy decoding, configurable inference, comprehensive unit and integration tests, and multi-platform notebook testing.
- Added `pyproject.toml`-based packaging and locked dependency sets.

### Changed

- Restructured model training, prediction, spectrum-data processing, and command-line utilities for the v1.0 release.

### Removed

- Removed the earlier diffusion-model implementation from the v1.0 codebase.

## [0.1.7] - 2024-03-06

### Added

- Added integration tests, a documentation site, CodeQL analysis, Dependabot, and multi-version test workflows.
- Added input-file type checks and support for MGF metadata.

### Fixed

- Fixed diffusion and transformer data loading for current schemas, single-example inputs, and de novo error handling.
- Updated the benchmark location and documentation links.

## [0.1.6] - 2023-10-10

### Added

- Added spectrum conversion utilities and a diffusion example to the getting-started notebook.
- Added diffusion-confidence scoring based on loss and returned log-probabilities from the diffusion decoder.

### Changed

- Switched MGF parsing to matchms and renamed the diffusion data module to `dataset`.
- Improved beam search and diffusion inference handling.

### Fixed

- Handled missing charge information, unlabeled MGF input, and source-type edge cases.

## [0.1.5] - 2023-09-27

### Added

- Added the InstaNovo+ diffusion model and its prediction command with logging.

### Fixed

- Corrected package dependencies, release workflow configuration, and notebook installation instructions.

## [0.1.4] - 2023-09-19

### Added

- Added a getting-started notebook and Colab link.
- Added checkpoint configuration support for transformer prediction and training.

## [0.1.3] - 2023-09-02

### Changed

- Updated project URLs and README hyperlinks.

## [0.1.2] - 2023-09-01

### Added

- Added package long-description metadata for PyPI.

## [0.1.1] - 2023-09-01

### Fixed

- Corrected declarative setuptools requirements configuration for package builds.

## [0.1.0] - 2023-09-01

### Added

- Initial public release of InstaNovo with PyPI publishing automation.

[unreleased]: https://github.com/instadeepai/InstaNovo/compare/1.2.2...HEAD
[Unreleased]: https://github.com/instadeepai/InstaNovo/compare/1.3.0...HEAD
[1.3.0]: https://github.com/instadeepai/InstaNovo/compare/1.2.2...1.3.0
[1.2.2]: https://github.com/instadeepai/InstaNovo/compare/1.2.1...1.2.2
[1.2.1]: https://github.com/instadeepai/InstaNovo/compare/1.2.0...1.2.1
[1.2.0]: https://github.com/instadeepai/InstaNovo/compare/1.1.4...1.2.0
[1.1.4]: https://github.com/instadeepai/InstaNovo/compare/1.1.3...1.1.4
[1.1.3]: https://github.com/instadeepai/InstaNovo/compare/1.1.2...1.1.3
[1.1.2]: https://github.com/instadeepai/InstaNovo/compare/1.1.1...1.1.2
[1.1.1]: https://github.com/instadeepai/InstaNovo/compare/1.1.0...1.1.1
[1.1.0]: https://github.com/instadeepai/InstaNovo/compare/1.0.1...1.1.0
[1.0.1]: https://github.com/instadeepai/InstaNovo/compare/1.0.0...1.0.1
[1.0.0]: https://github.com/instadeepai/InstaNovo/compare/0.1.7...1.0.0
[0.1.7]: https://github.com/instadeepai/InstaNovo/compare/0.1.6...0.1.7
[0.1.6]: https://github.com/instadeepai/InstaNovo/compare/0.1.5...0.1.6
[0.1.5]: https://github.com/instadeepai/InstaNovo/compare/0.1.4...0.1.5
[0.1.4]: https://github.com/instadeepai/InstaNovo/compare/0.1.3...0.1.4
[0.1.3]: https://github.com/instadeepai/InstaNovo/compare/0.1.2...0.1.3
[0.1.2]: https://github.com/instadeepai/InstaNovo/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/instadeepai/InstaNovo/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/instadeepai/InstaNovo/releases/tag/0.1.0
