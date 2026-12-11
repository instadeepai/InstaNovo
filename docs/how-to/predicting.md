# How-to: Make Predictions with InstaNovo

This guide covers various ways to make predictions with InstaNovo, including using different models and customizing the prediction process.

## Basic Prediction

The most straightforward way to make predictions is to use the `instanovo predict` command. It runs the InstaNovo transformer model:

```bash
instanovo predict --data-path /path/to/your/spectra.mgf --output-path predictions.csv
```

The output looks like this:

```bash
experiment_name,scan_number,spectrum_id,spectrum_index,precursor_mz,precursor_charge,prediction_id,predictions,log_probs,token_log_probs,group,predictions_beam_0,predictions_log_probability_beam_0,predictions_token_log_probabilities_beam_0,predictions_beam_1,predictions_log_probability_beam_1,predictions_token_log_probabilities_beam_1,predictions_beam_2,predictions_log_probability_beam_2,predictions_token_log_probabilities_beam_2,predictions_beam_3,predictions_log_probability_beam_3,predictions_token_log_probabilities_beam_3,predictions_beam_4,predictions_log_probability_beam_4,predictions_token_log_probabilities_beam_4,predictions_tokenised,confidence,predictions_tokenised_beam_0,predictions_tokenised_beam_1,predictions_tokenised_beam_2,predictions_tokenised_beam_3,predictions_tokenised_beam_4,delta_mass_ppm
spectra,,spectra:0,0,451.25348,2,0,LAHYNKR,-0.07148321717977524,"[-0.04463768005371094, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",no_group,LAHYNKR,-0.07148321717977524,"[-0.04463768005371094, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",IAHYNKR,-3.1839351654052734,"[-3.161825180053711, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",IAHYNRK,-5.721196174621582,"[-0.367561012506485, -0.020902469754219055, -0.0009064141195267439, -0.009590976871550083, -0.1663452833890915, -0.1791720986366272, -4.976079940795898]",IAHYGGKR,-7.591390132904053,"[-1.9894698858261108, -0.005237548612058163, -8.439661905867979e-05, -0.000387831823900342, -0.00022754464589525014, -5.570357799530029, -0.009952091611921787, -0.007329833693802357]",IAHYGKGR,-8.635114669799805,"[-3.162950277328491, -0.011802486144006252, -0.00021145492792129517, -0.0005284343496896327, -0.0010718321427702904, -0.22285711765289307, -5.220889568328857, -0.007329833693802357]","L, A, H, Y, N, K, R",0.9310119024691329,"L, A, H, Y, N, K, R","I, A, H, Y, N, K, R","I, A, H, Y, N, R, K","I, A, H, Y, G, G, K, R","I, A, H, Y, G, K, G, R",0.6781111138830191
```

This output CSV file contains several columns. Here are some of the most important ones:

| Column | Description |
|---|---|
| `scan_number` | The scan number of the spectrum in the input file. |
| `precursor_mz` | The mass-to-charge ratio of the precursor ion. |
| `precursor_charge` | The charge of the precursor ion. |
| `predictions` | The best predicted peptide sequence. |
| `log_probs` | The log probability of the prediction. Higher (less negative) values indicate greater model confidence in the predicted output. |
| `confidence` | The same score as a probability, `exp(log_probs)`, between 0 and 1. |
| `delta_mass_ppm` | How far the predicted peptide's mass is from the precursor mass, in ppm. |

Add `--with-refinement` to have the InstaNovo+ diffusion model refine the transformer's predictions:

```bash
instanovo predict --data-path /path/to/your/spectra.mgf --output-path predictions.csv --with-refinement
```

!!! warning "From v1.3.0, `instanovo predict` does not refine by default"

    Up to v1.2.2, `instanovo predict` refined the transformer's predictions with InstaNovo+ by default. From v1.3.0
    it runs only the InstaNovo transformer, unless you add `--with-refinement`. The v1.3.0 InstaNovo+ checkpoint is
    an alpha release, while a better checkpoint is still training.

    The output changes with it. Without refinement, the columns carry no `instanovo_` or `instanovoplus_` prefix,
    and `predictions` holds the transformer's prediction. A script that reads `instanovo_predictions` or
    `instanovoplus_predictions` needs `--with-refinement` to get the same file as before.

With refinement, the output adds the transformer's prediction as `instanovo_predictions` and InstaNovo+'s as
`instanovoplus_predictions`, and `predictions` holds the final one.

For a full description of the output, see the [prediction output reference](../reference/prediction_output.md).

## Evaluation

To evaluate InstaNovo performance on an annotated dataset (a dataset which has a column with the ground truth sequence):

```bash
instanovo predict --evaluation --data-path ./sample_data/spectra.mgf --output-path predictions.csv
```

Which results in the following output:

```bash
experiment_name,scan_number,spectrum_id,spectrum_index,precursor_mz,precursor_charge,prediction_id,predictions,targets,log_probs,token_log_probs,group,predictions_beam_0,predictions_log_probability_beam_0,predictions_token_log_probabilities_beam_0,predictions_beam_1,predictions_log_probability_beam_1,predictions_token_log_probabilities_beam_1,predictions_beam_2,predictions_log_probability_beam_2,predictions_token_log_probabilities_beam_2,predictions_beam_3,predictions_log_probability_beam_3,predictions_token_log_probabilities_beam_3,predictions_beam_4,predictions_log_probability_beam_4,predictions_token_log_probabilities_beam_4,predictions_tokenised,confidence,predictions_tokenised_beam_0,predictions_tokenised_beam_1,predictions_tokenised_beam_2,predictions_tokenised_beam_3,predictions_tokenised_beam_4,delta_mass_ppm
spectra,,spectra:0,0,451.25348,2,0,LAHYNKR,IAHYNKR,-0.07148321717977524,"[-0.04463768005371094, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",no_group,LAHYNKR,-0.07148321717977524,"[-0.04463768005371094, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",IAHYNKR,-3.1839351654052734,"[-3.161825180053711, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",IAHYNRK,-5.721196174621582,"[-0.367561012506485, -0.020902469754219055, -0.0009064141195267439, -0.009590976871550083, -0.1663452833890915, -0.1791720986366272, -4.976079940795898]",IAHYGGKR,-7.591390132904053,"[-1.9894698858261108, -0.005237548612058163, -8.439661905867979e-05, -0.000387831823900342, -0.00022754464589525014, -5.570357799530029, -0.009952091611921787, -0.007329833693802357]",IAHYGKGR,-8.635114669799805,"[-3.162950277328491, -0.011802486144006252, -0.00021145492792129517, -0.0005284343496896327, -0.0010718321427702904, -0.22285711765289307, -5.220889568328857, -0.007329833693802357]","L, A, H, Y, N, K, R",0.9310119024691329,"L, A, H, Y, N, K, R","I, A, H, Y, N, K, R","I, A, H, Y, N, R, K","I, A, H, Y, G, G, K, R","I, A, H, Y, G, K, G, R",0.6781111138830191
```

Note that the `--evaluation` flag includes the `targets` column in the output, which contains the
ground truth peptide sequence. Metrics will be calculated and displayed in the console.

### Benchmarking on nine-species v2

The nine-species v2 ("balanced") set is the benchmark of [ProteoBench](https://proteobench.readthedocs.io/)'s
[de novo module (DDA-HCD)](https://proteobench.cubimed.rub.de/denovo_DDA_HCD): the nine-species data as
reprocessed by Wen and Noble ([Scientific Data, 2024](https://www.nature.com/articles/s41597-024-04068-4)),
779,879 annotated spectra in one public MGF (2.6 GB to download, 6.4 GB unpacked).

Download the MGF into `$INSTANOVO_DATA_DIR` (default `./data`), it is unpacked as it arrives, and nothing is
written until the disk has room for it:

```bash
make download_nine_species_v2
```

The target is a wrapper. Where there is no `make`, on Windows for instance, call the module itself:

```bash
python -m instanovo.scripts.download_nine_species_v2
```

Then evaluate a checkpoint on it with the `nine_species_v2` inference config, which reads that file and maps the
mass offsets of its `SEQ=` annotations (`M+15.995`, `C+57.021`, `+42.011`, ...) onto InstaNovo's residues:

```bash
instanovo predict --config-name nine_species_v2 --output-path nine_species_v2_predictions.csv
```

It starts from the v1.3.0 release config, so it predicts with `instanovo-v1.3.0` over five beams. Any setting can be
overridden as usual, e.g. `instanovo_model=instanovo-v1.2.0` to score v1.2.0, or `subset=0.01` to predict on a 1%
sample (the whole file is still read first).

For published results on this set, see
[InstaNovo v1.2.2 on the ProteoBench de novo benchmark](https://zenodo.org/records/23291085). The record holds the
predictions of InstaNovo v1.2.2 in seven modes (greedy, beam search and knapsack beam search, each with and without
InstaNovo+ refinement, plus InstaNovo+ on its own), their ProteoBench scores, and the scripts that regenerate its
figures and tables.

### Command-line arguments

InstaNovo provides several command-line arguments for common prediction parameters:

- `--data-path`: Path to your spectral data. It can be a single file (`.mgf`, `.mzml`, `.mzxml`, `.ipc`) or a directory. You can also use glob patterns (e.g., `./experiment/*.mgf`).
- `--output-path`: Path to the output CSV file.
- `--instanovo-model`: The InstaNovo model to use. You can specify a model ID (e.g., `instanovo-v1.3.0`) or a path to a checkpoint file (`.ckpt`). Repeat it to predict with an ensemble, see [Ensemble of checkpoints](#ensemble-of-checkpoints).
- `--instanovo-plus-model`: The InstaNovo+ model to use. You can specify a model ID (e.g., `instanovoplus-v1.3.0-alpha`) or a path to a checkpoint file (`.ckpt`). It must have the same residues as the transformer: `instanovoplus-v1.3.0-alpha` refines `instanovo-v1.3.0`, and `instanovoplus-v1.1.0` refines `instanovo-v1.2.0` and `instanovo-v1.1.0`.
- `--denovo`: Use this flag for _de novo_ prediction on unannotated data.
- `--evaluation`: Use this flag to evaluate the model on annotated data.
- `--with-refinement` / `--no-refinement`: Whether InstaNovo+ refines the transformer's predictions. Without the flag, `refine` in the config decides, set by a config file or an override such as `refine=true`. The release configs leave it unset, and then giving an InstaNovo+ model, with `--instanovo-plus-model` or `instanovo_plus_model=`, turns refinement on. Otherwise it is off.

Prediction and evaluation refuse a checkpoint whose parameters don't match the model's, for example one
missing its output head, and raise `IncompleteCheckpointError` naming the keys. Those parameters would
otherwise keep their random initialisation. In Python, `InstaNovo.load(path, strict=False)` (and the same
argument on `InstaNovoPlus.load` and `from_pretrained`) loads such a checkpoint anyway and lists the keys in
the model's `missing_state_keys` and `unexpected_state_keys`.

### Overriding configuration values

InstaNovo uses configuration files for more advanced settings, located in `instanovo/configs/inference/`. Each release has its own, named after it: `v1.2.0.yaml` for the v1.2.0 checkpoints, `v1.3.0.yaml` for v1.3.0, which sets only what changed since v1.2.0. `instanovo predict` uses the latest released one unless you choose another with `--config-name`, for example `--config-name v1.2.0`. The inference configs take the settings they share from `base.yaml` and set only what differs.

`base.yaml` holds the default of every setting the predictors read, so a config of your own that does not list it in its `defaults` stops with a `KeyError` naming the first setting it lacks.

You can override any value in the configuration file from the command line. For example, the release configs build 5 candidate peptides for each spectrum and report the best (see [Beam search](#beam-search)). To build only one, which is faster but less accurate, you would run:

```bash
instanovo predict --data-path ./sample_data/spectra.mgf --output-path predictions.csv num_beams=1
```

Note that there is no `--` prefix for configuration overrides.

The [configuration reference](../reference/configuration.md#inference) lists every inference setting with its default.

### Beam search

The model builds a peptide one residue at a time. At each step it gives every residue that could come next a
probability. The simplest way to use them is greedy decoding: take the most probable residue at each step and never
go back on it. This is fast, but a residue that looks best at one step can lead to a peptide that fits the spectrum
worse than another would have.

Beam search keeps several partial peptides, called beams, instead of one. At each step it extends every beam by one
residue, and keeps the extended peptides the model finds most probable overall, 5 of them with `num_beams: 5`. At the
end it reports the best complete peptide, preferring one whose mass matches the precursor (see
[Beam order](../reference/prediction_output.md#beam-order)). Greedy decoding is beam search with one beam
(`num_beams: 1`).

The release configs, `v1.2.0.yaml` and `v1.3.0.yaml`, decode with beam search over 5 beams (`num_beams: 5`). Keep it
when accuracy matters.

Greedy decoding (`num_beams=1`) is faster, so it suits a quick first look at a large dataset. `base.yaml` decodes
greedily, so a config of your own built on it does too unless it sets `num_beams`.

### Decoding speed

The transformer decodes one residue at a time. With `use_kv_cache: True` (the default), each step runs only the new residue through the decoder. It reuses two things already computed:
- the attention keys and values of the residues decoded so far,
- each spectrum's cross-attention keys and values, which are computed once per spectrum.

This applies to greedy, beam and knapsack beam search. Predictions are the same up to floating-point rounding, and beam search is several times faster. To decode without the cache, set:

```bash
instanovo transformer predict --data-path ./sample_data/spectra.mgf --output-path predictions.csv use_kv_cache=False
```

## Advanced Prediction Scenarios

### Running only InstaNovo (Transformer)

`instanovo predict` without refinement runs only the transformer. So does the `instanovo transformer predict` command:

```bash
instanovo transformer predict --data-path /path/to/your/spectra.mgf --output-path instanovo_predictions.csv
```

To see all available options for this command, run:

```bash
instanovo transformer predict --help
```

### Running only InstaNovo+ (Diffusion)

To run predictions using only the InstaNovo+ diffusion model, use the `instanovo diffusion predict` command. It can be used on its own, or to refine predictions you already have.

To predict peptides from scratch, without a starting sequence, turn refinement off:

```bash
instanovo diffusion predict --data-path /path/to/your/spectra.mgf --output-path instanovoplus_predictions.csv refine=False
```

To refine predictions from another model, pass them as `refinement_path`:

```bash
instanovo diffusion predict --data-path /path/to/your/spectra.mgf --output-path instanovoplus_predictions.csv refinement_path=instanovo_predictions.csv
```

Here, `instanovo_predictions.csv` is a CSV file containing the initial predictions. Refinement is on by default, so without `refine=False` the command needs a `refinement_path`.

To see all available options for this command, run:

```bash
instanovo diffusion predict --help
```

### Two-step prediction

You can also run the prediction in two separate steps:

1. **Run InstaNovo:**

    ```bash
    instanovo transformer predict --data-path ./sample_data/spectra.mgf --output-path instanovo_predictions.csv
    ```

2. **Run InstaNovo+ for refinement:**

    ```bash
    instanovo diffusion predict --data-path ./sample_data/spectra.mgf --output-path instanovoplus_predictions.csv refinement_path=instanovo_predictions.csv
    ```

This approach gives you more control over the process and allows you to inspect the intermediate predictions from the transformer model.

### Ensemble of checkpoints

Several transformer checkpoints of one recipe, trained with different seeds, can predict together. Each decodes
every spectrum, and the answer most of them give wins:

```bash
instanovo transformer predict --data-path ./sample_data/spectra.mgf --output-path ensemble_predictions.csv \
    --instanovo-model instanovo-v1.3.0-seed101 --instanovo-model instanovo-v1.3.0-seed102 \
    --instanovo-model instanovo-v1.3.0-seed103
```

Each `--instanovo-model` takes a model ID, as here, or the path to a checkpoint file. A config file can list them as
`instanovo_model` and `ensemble_models` instead, but not both ways at once.

- **The vote:** a tie goes first to an answer that fits the precursor mass (`precursor_tolerance_ppm` and
  `isotope_error_range`), then to the highest summed log probability. I and L count as one residue in the vote.
  A tie that remains after that goes to the earlier `--instanovo-model`, so the order of the checkpoints almost
  never changes a prediction.
- **The row:** each spectrum's row, beams and log probabilities included, comes from the checkpoint that gave the
  winning answer with the highest log probability.
- **Agreement:** the `ensemble_agreement` column counts the checkpoints that gave that answer, 0 when none gave
  one. Answers most checkpoints agree on are right more often, so it can be used to filter predictions with
  `log_probs`.
- **Cost:** decoding takes about as many times longer as there are checkpoints, and every checkpoint is held in
  memory.
- **Checkpoints that can't be combined:** every checkpoint must predict the same residues and process spectra
  with the same settings as the first `--instanovo-model`, otherwise prediction stops before it starts.

Repeated `--instanovo-model` flags also work with `instanovo predict`. With `--with-refinement`, InstaNovo+ refines the
ensemble's predictions and the column is called `instanovo_ensemble_agreement`.

#### The v1.3.0 ensemble

InstaNovo v1.3.0 was trained three times with the same recipe and data, with seeds 101, 102 and 103. The run with
seed 102 scored best on the validation spectra, so it became the default model, `instanovo-v1.3.0`. It is also
available as `instanovo-v1.3.0-seed102`. The other two are published as `instanovo-v1.3.0-seed101` and
`instanovo-v1.3.0-seed103`, so the three can predict as an ensemble:

```bash
instanovo predict --data-path ./sample_data/spectra.mgf --output-path ensemble_predictions.csv \
    --instanovo-model instanovo-v1.3.0-seed101 --instanovo-model instanovo-v1.3.0-seed102 \
    --instanovo-model instanovo-v1.3.0-seed103
```

The ensemble is the most accurate way to predict with v1.3.0. These numbers are on the eight v1.3.0 test sets, on the
spectra v1.2.0 can score too: the 523,569 of the 571,501 sampled test spectra whose labels v1.2.0's 30 residues can
spell.

| Peptide recall | Seed 102 alone | Three-seed ensemble | v1.2.0 |
|---|---|---|---|
| Beam search, 5 beams | 0.794 | 0.806 | 0.775 |
| Greedy decoding | 0.765 | 0.783 | 0.740 |
| Recall at 1% FDR, 5 beams | 0.266 | 0.297 | 0.320 |

v1.2.0 still keeps more peptides at 1% FDR. Decoding takes about three times as long as with one model, and all
three checkpoints are held in memory.

### Large inputs

Prediction loads the whole input into memory, then keeps a memory-mapped copy of it on disk while it runs, under `TMPDIR`. Make sure `TMPDIR` has room for a copy about the size of the input, and that it is on a disk rather than a RAM-backed tmpfs. See [Converting to a Hugging Face Dataset](../explanation/spectrum_data_frame.md#converting-to-a-hugging-face-dataset).
