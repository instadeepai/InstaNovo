# Reference: Prediction Output

When you run predictions with InstaNovo and specify an output path, a CSV file is generated. This document describes the columns in that file.

## Standard Columns

| Column                  | Description                                                    | Data Type    | Notes                                                                                                         |
| ----------------------- | -------------------------------------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------- |
| experiment_name         | Experiment name derived from input filename                    | String       | Based on the input file name (mgf, mzml, or mzxml)                                                            |
| scan_number             | Scan number of the MS/MS spectrum                              | Integer      | From the mzML/mzXML native ID (`scan=<n>`), or from the MGF `SCANS` (when it holds a scan number, range or list) or `TITLE`. Empty when the input states no scan number. |
| spectrum_id             | Unique spectrum identifier                                     | String       | `<experiment name>:<scan number>` (e.g., `yeast:17738`), or `<experiment name>:<spectrum_index>` when there is no scan number |
| spectrum_index          | 0-based position of the spectrum in the input file             | Integer      | For mzML, the spectrum's `index`. Use this to find spectra that have no scan number.                          |
| precursor_mz            | Precursor m/z (mass-to-charge ratio)                           | Float        | The observed m/z of the precursor ion                                                                         |
| precursor_charge        | Precursor charge state                                         | Integer      | Charge state of the precursor ion                                                                             |
| prediction_id           | Unique prediction identifier                                   | String       | Internal identifier for the prediction                                                                        |
| group                   | Data group identifier                                          | String       | Used when running predictions on grouped data                                                                 |
| targets                 | Target peptide sequence                                        | String       | Ground truth peptide sequence (only present if running in evaluation mode)                                     |
| predictions             | Best predicted peptide sequence                                | String       | The final predicted peptide sequence (from InstaNovo+ when using refinement)                                 |
| predictions_tokenised   | Best predicted peptide sequence (tokenised)                    | String       | The predicted sequence as comma-separated tokens                                                               |
| log_probs               | Log probability of the best predicted sequence                 | Float        | Natural logarithm of the sequence confidence. Higher is better. With refinement (`instanovo predict`), the transformer's log probability of the reported sequence, refined or not, so every row is on one scale and ranks for FDR filtering. |
| token_log_probs         | Log probability of each token in the best prediction           | List[Float]  | Natural logarithm of the confidence for each amino acid in the sequence. Empty when InstaNovo+ makes the prediction (with refinement, or `instanovo diffusion predict`), since it scores whole sequences only. |
| confidence              | Normalised confidence of the best predicted sequence           | Float        | Sequence probability in the range (0, 1], computed as `exp(log_probs)`. Higher is better.                     |
| delta_mass_ppm          | Mass difference between precursor and predicted peptide in ppm | Float        | The mass deviation in parts per million. Lower is better.                                                     |

## Transformer-Only Output (Without Refinement)

When running predictions **without refinement** (`instanovo predict` by default, or `instanovo transformer predict`), the output contains only the standard columns plus beam columns (without any prefix):

| Column                                    | Description                                                         | Data Type    | Notes                                             |
| ----------------------------------------- | ------------------------------------------------------------------- | ------------ | ------------------------------------------------- |
| predictions_beam_0-N                      | Predicted sequences from each beam                                  | String       | Beam search results when `num_beams > 1`, in the [beam order](#beam-order) |
| predictions_log_probability_beam_0-N      | Log probabilities from each beam                                    | Float        | Confidence scores for each beam                   |
| predictions_token_log_probabilities_beam_0-N | Token log probabilities from each beam                           | List[Float]  | Per-token confidence for each beam                |

In this mode, the `predictions` column contains the best prediction from the transformer model.

## InstaNovo (Transformer) Model Columns (With Refinement)

These columns are present when using the combined InstaNovo + InstaNovo+ pipeline with refinement.

| Column                                          | Description                                                         | Data Type    | Notes                                             |
| ----------------------------------------------- | ------------------------------------------------------------------- | ------------ | ------------------------------------------------- |
| instanovo_predictions                           | Predicted peptide sequence from InstaNovo                           | String       | The initial peptide sequence from the transformer  |
| instanovo_predictions_tokenised                 | Predicted peptide sequence from InstaNovo (tokenised)               | String       | The same sequence as comma-separated tokens        |
| instanovo_prediction_log_probability            | Log probability from InstaNovo                                      | Float        | Natural logarithm of the sequence confidence       |
| instanovo_prediction_token_log_probabilities    | Token log probabilities from InstaNovo                              | List[Float]  | Natural logarithm of the confidence for each token |
| instanovo_predictions_beam_0-N                  | Predicted sequences from each beam                                  | String       | Beam search results when `num_beams > 1`, in the [beam order](#beam-order) |
| instanovo_predictions_log_probability_beam_0-N  | Log probabilities from each beam                                    | Float        | Confidence scores for each beam                   |
| instanovo_predictions_token_log_probabilities_beam_0-N | Token log probabilities from each beam                        | List[Float]  | Per-token confidence for each beam                |
| instanovo_predictions_tokenised_beam_0-N        | Predicted sequences from each beam (tokenised)                      | String       | Each beam's sequence as comma-separated tokens    |

## InstaNovo+ (Diffusion) Model Columns

These columns are present when using the combined InstaNovo + InstaNovo+ pipeline with refinement enabled.

| Column                                              | Description                                                         | Data Type    | Notes                                             |
| --------------------------------------------------- | ------------------------------------------------------------------- | ------------ | ------------------------------------------------- |
| instanovoplus_predictions                           | Predicted peptide sequence from InstaNovo+                          | String       | The refined peptide sequence from the diffusion model |
| instanovoplus_predictions_tokenised                 | Predicted peptide sequence from InstaNovo+ (tokenised)              | String       | The same sequence as comma-separated tokens        |
| instanovoplus_prediction_log_probability            | Log probability from InstaNovo+                                     | Float        | InstaNovo+'s own log probability of its output. InstaNovo+ gives a high probability to many wrong predictions as well as right ones, so this score ranks predictions poorly: `log_probs` and `confidence` use the transformer's score instead |
| instanovoplus_prediction_token_log_probabilities    | Token log probabilities from InstaNovo+                             | List[Float]  | Always empty: InstaNovo+ scores whole sequences only |
| instanovoplus_unrefined_predictions                 | Unrefined predictions before diffusion                              | String       | The input sequence to the diffusion model (from InstaNovo) |
| instanovoplus_unrefined_predictions_tokenised       | Unrefined predictions before diffusion (tokenised)                  | String       | The same sequence as comma-separated tokens        |

**Note:** The diffusion model does not currently output beam-level predictions. Only the best prediction is returned.

## Beam Order

With beam search (`num_beams` greater than 1), the beams are not ordered by log probability alone. They are sorted by two keys:

1. **Precursor match**: beams whose sequence matches the precursor mass come first.
2. **Log probability**: within each group, beams are ordered by descending log probability.

A beam matches the precursor if the mass of its sequence plus water falls within `precursor_tolerance_ppm` (20 ppm by default) of the measured precursor mass, or of a mass up to *n* × 1.00335 Da lower, where *n* is the top of `isotope_error_range` (2 by default, as `isotope_error_range` is `[0, 2]`). Both are set in the inference config. `filter_precursor_ppm`, which filters the reported metrics and is used by the refinement check below, does not affect this tolerance.

This ordering has several consequences for interpreting the beam columns:

- `beam_0` is the highest-probability beam that matches the precursor, not necessarily the highest-probability beam overall. If no beam matches the precursor, `beam_0` is simply the highest-probability beam.
- A non-matching beam can have a higher log probability than `beam_0`. In this case, `predictions_log_probability_beam_1` is higher than `predictions_log_probability_beam_0`, and the margin `log_prob(beam_0) − log_prob(beam_1)` is negative. With refinement, these columns are prefixed with `instanovo_`.
- `predictions` and `log_probs` (or `instanovo_predictions` and `instanovo_prediction_log_probability` when refinement is enabled) always correspond to `beam_0`.
- The output does not include a per-beam precursor-match indicator. To rank beams by log probability alone, sort them by their log probabilities. To determine which beams match the precursor, calculate the mass of each sequence and compare it with the precursor mass.
- If the search finds fewer distinct sequences than `num_beams`, the remaining beam columns are empty and have a log probability of `-inf`.

Both beam search and knapsack beam search (`use_knapsack`) use this ordering. Greedy search (`num_beams: 1`) produces only one beam and does not write beam columns.

InstaNovo+ samples `num_beams` sequences per spectrum and reports the first sequence in this ordering as `instanovoplus_predictions`, with one exception.

When refinement is enabled and `refine_all` is disabled, InstaNovo+ also considers the unrefined InstaNovo prediction supplied to it. If that prediction matches the precursor mass and the first sampled sequence does not, the unrefined prediction is reported instead. This check uses `filter_precursor_ppm` (20 ppm by default) and `isotope_error_range`, not `precursor_tolerance_ppm`. When `refine_threshold` is set, this substitution occurs only if the refinement probability (the log probability InstaNovo gave the unrefined prediction) is also below the threshold and higher than the sampled sequence's log probability.

Consequently, `instanovoplus_predictions` does not always contain a sampled sequence. When it contains the unrefined prediction instead, `instanovoplus_prediction_log_probability` contains the refinement probability rather than a sampling log probability. The sequence that was refined is retained in `instanovoplus_unrefined_predictions`, allowing the two sequences to be distinguished.

## Ensemble Output

With `ensemble_models` set, the transformer columns of each spectrum come from the checkpoint whose answer won the
vote, see [Ensemble of checkpoints](../how-to/predicting.md#ensemble-of-checkpoints). One column is added:

| Column             | Description                                                     | Type    |
| ------------------ | --------------------------------------------------------------- | ------- |
| ensemble_agreement | Number of checkpoints whose top prediction is the chosen answer | Integer |

With refinement it is called `instanovo_ensemble_agreement`.

## Usage Notes

### With Refinement (`--with-refinement`)

- The `predictions` column contains the best prediction from the diffusion model (InstaNovo+).
- Use `log_probs` (or equivalently `confidence`) and `delta_mass_ppm` to filter for high-confidence predictions. With refinement, `log_probs` is the transformer's score of the sequence in `predictions`. Don't filter on `instanovoplus_prediction_log_probability`, which ranks predictions poorly.
- The `confidence` column provides the same score as `log_probs` but normalised to (0, 1] via `exp(log_probs)`, which can be easier to interpret or threshold on.
- Transformer columns are prefixed with `instanovo_`, diffusion columns with `instanovoplus_`.
- Beam search columns are only available for the transformer model (`instanovo_predictions_beam_*`).

### Without Refinement (default)

- The `predictions` column contains the best prediction from the transformer model (InstaNovo).
- Use `log_probs` (or equivalently `confidence`) and `delta_mass_ppm` to filter for high-confidence predictions.
- Beam search columns have no prefix (`predictions_beam_*`).
