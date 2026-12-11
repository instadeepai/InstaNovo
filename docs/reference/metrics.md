# Reference: Evaluation Metrics

When predictions are scored against known peptides (`instanovo predict --evaluation`, validation during
training, and the results CSV), InstaNovo reports the metrics below. They are computed by
`instanovo.utils.metrics.Metrics`.

Every metric is computed once over the whole set: residues and peptides are counted across all
spectra and divided once. Validation during training does the same over the whole validation set, so
a validation number equals the number a prediction run reports for the same predictions. Only
`valid_loss` is a mean of per-batch losses.

| Where | Overall | Per group |
|---|---|---|
| Validation during training (MLflow) | `eval/<metric>` | `eval_<group>/<metric>` |
| Prediction runs with targets (MLflow) | `predict/<metric>` | `predict_<group>/<metric>` |
| Results CSV of a grouped prediction run | | `<group>_<metric>` |

MLflow groups its charts into sections by the part of a name before the first `/`, so each validation or
prediction group gets its own section, with the same metric names as the whole set. A metric of one of the
[extra evaluations](#sequence-identity) carries the evaluation's name before a dot: `eval/identity.pep_recall_il`
overall, `eval_<group>/identity.pep_recall_il` per group.

A metric with nothing to count, such as an AUC over fewer than two distinct confidences or the
precursor-match rate of a group without predictions, is NaN. It is kept in the results CSV but not
logged to MLflow.

!!! warning "Residue-level metrics changed in v1.3.0"

    From release v1.3.0 on, residues are matched from both ends of a peptide (see
    [Matching residues](#matching-residues)). Versions v1.2.0 and before matched from the N-terminus
    only, so one wrong residue or modification voided every residue after it, even residues the model
    had predicted correctly. The residue-level metrics therefore undercounted correct residues.

    The change is in how predictions are scored, not in the predictions: the same predictions now get
    credit for every residue they got right. The new matching follows Casanovo's
    (`aa_match_prefix_suffix`), with a stricter per-residue threshold: 20 ppm, where Casanovo uses
    0.1 Da. See [Comparing with Casanovo](#comparing-with-casanovo).

    **`aa_prec` and `aa_recall` are therefore higher in v1.3.0 than in v1.2.0 and before for the same
    predictions, and are not comparable with numbers reported by those versions**, including those in
    papers, MLflow runs and older results files. To reproduce numbers comparable with v1.2.0, see
    [Comparing with v1.2.0 and before](#comparing-with-v120-and-before). Matching from both ends leaves
    the peptide-level metrics and `aa_er` unchanged. The 20 ppm threshold lowers the peptide-level metrics
    slightly: on ProteoBench, 72.80% of peptides match at 0.1 Da and 72.78% at 20 ppm.

## Precision and recall

Both are reported at the peptide and the residue level, and they answer different questions:

- **Precision: how reliable are the predictions you keep?** Of the predictions reported, the fraction
  that is correct. High precision means few false identifications. It matters when predictions are
  used as identifications, for example to infer proteins or to quantify, and when you filter by
  confidence or at a false discovery rate.
- **Recall: how much of the sample is identified?** Of all spectra (or all target residues), the
  fraction predicted correctly. High recall means few spectra missed. It matters for discovery, and
  for comparing models over the same spectra.

InstaNovo predicts a peptide for nearly every spectrum, so without a confidence threshold peptide
precision and recall are almost equal. They separate once you keep only confident predictions: raising
the threshold raises precision and lowers recall. The [precision–coverage curve](#precision-coverage-curves)
(`pep_precision_coverage_auc`) summarises that trade-off over all thresholds, and recall at a fixed FDR
(`pep_recall_at_0.050_fdr`) gives the recall you keep when you require 95% precision. To set that
threshold on your own data, see [Winnow](https://github.com/instadeepai/winnow).

### Labels are a proxy, not ground truth

No one knows for certain which peptide produced a spectrum. The labels InstaNovo is evaluated against
come from database search. A search engine matches each spectrum against the peptides of a protein
database and keeps the matches that pass a false discovery rate (FDR) threshold, usually 1%. These
labels are the best reference available, but they are not the truth:

- **Some labels are wrong.** At a 1% FDR, about one label in a hundred is expected to be wrong, and the
  FDR itself is only an estimate. A spectrum whose true peptide is not in the database can still be
  matched to the closest peptide that is. This happens for a sequence variant, an unexpected
  modification or a contaminant.
- **Some spectra fit more than one sequence.** Two answers can explain a spectrum about equally well:
  - sequences of equal mass, such as `GG` and `N`,
  - modification sites that the fragments cannot tell apart.

  The search engine reports one of them, and a de novo prediction may reasonably report the other.
  Residues are matched by mass, so residues of identical mass, such as I and L, or deamidated N and D,
  still count as correct. Residues of nearly the same mass, such as K and Q (284 ppm apart), count as
  wrong, because they differ by more than the 20 ppm per-residue tolerance (see
  [Matching residues](#matching-residues)). Alternatives of the same mass but different lengths, such
  as `GG` and `N` (both 114.043 Da), count as wrong at the peptide level. A peptide matches only when
  each of its residues pairs up with one residue of the prediction.
- **Only identified spectra are labelled.** An evaluation set holds only the spectra a database search
  identified, and these tend to be the better-quality ones. Many spectra in a typical run are never
  identified, so they are never evaluated.

This shapes how to read the numbers:

- **Precision is close to a lower bound.** A correct prediction scored against a wrong label counts as
  an error. So even the most confident predictions do not reach a precision of 1, and a measured FDR
  includes the labels' own error rate.
- **Recall is relative to the identified spectra,** not to every spectrum acquired. It describes the
  spectra a database search could already explain.
- **Comparisons are fairer than absolute values.** Models evaluated on the same labels face the same
  label errors. Even so, agreeing more with the search engine is not the same as being more correct. A
  model trained on labels from the same kind of search can learn its systematic choices, such as which
  of two equal-mass alternatives to report.

## Precision–coverage curves { #precision-coverage-curves }

A precision–coverage curve shows how precision changes as the confidence threshold is lowered. At each
threshold, keep all predictions with confidence at or above it. Precision is the fraction of retained
predictions that are correct. Coverage measures how much of the dataset those predictions represent.

| Level | Coverage | Confidence used for filtering |
|---|---|---|
| Peptide | Number of spectra with a retained prediction / total number of spectra | Peptide confidence |
| Residue | Number of predicted residues in retained peptides / total number of target residues | Confidence of the parent peptide |

Each distinct confidence score gives one point on the curve. Predictions with the same score enter
together, so their order has no effect. At the peptide level, maximum coverage is the fraction of
spectra with a prediction, which is close to 1 for InstaNovo. At the residue level, coverage can exceed
1 if predictions contain more residues in total than the targets.

### How the AUC is calculated

`pep_precision_coverage_auc` and `aa_precision_coverage_auc` measure the area under the peptide and
residue curves. InstaNovo follows [ProteoBench](https://proteobench.readthedocs.io/) and applies the
trapezoidal rule to every point, starting at the first observed coverage. The metrics are directly
comparable with ProteoBench's. At the residue level, each residue takes its peptide's confidence, the
convention ProteoBench uses for tools without per-residue scores.

Higher AUC means the model maintains higher precision over more coverage. The starting point matters.
For example, if all `n` spectra have correct predictions with distinct scores, precision is 1
throughout, but the first point is at coverage `1/n`, giving an AUC of `1 − 1/n`. A tie for the highest
score moves the first point to higher coverage.

[Casanovo's script](https://github.com/Noble-Lab/casanovo/blob/main/docs/faq.md#how-can-i-generate-a-precisioncoverage-curve)
also integrates peptide precision against coverage. It uses the number of spectra with a prediction as
its denominator and adds one point per prediction, including within ties. The two implementations give
similar values when nearly every spectrum has a prediction and ties are rare, as is typical for
InstaNovo. Noble-Lab's [casanovoutils](https://github.com/Noble-Lab/casanovoutils), which recent
Casanovo papers use, counts spectra without a prediction instead, at a score of −1.

### Choosing between coverage and recall

Use **`pep_precision_coverage_auc`** for comparisons with ProteoBench or Casanovo. For Casanovo, score with
its per-residue threshold, see [Comparing with Casanovo](#comparing-with-casanovo). At the peptide level,
coverage depends only on which spectra have a retained prediction. An incorrect reference label can
therefore change precision while leaving coverage unchanged.

Use **`pep_precision_recall_auc`** (called `auc` before v1.3.0) for comparisons with earlier InstaNovo
runs. This metric integrates peptide precision against **recall**, sampled at 21 confidence quantiles.
Because recall counts correct predictions, a label error can shift both axes. The curve ends at the
model's achieved peptide recall, which also bounds its area. The metric therefore reflects both
confidence ranking and the fraction of target peptides correctly predicted.

### Curve files and logging

A prediction run writes `<results file>_precision_coverage.csv` beside the results file, or beside the
predictions when there are no groups. The table contains `group` (`all` for the full dataset), `level`
(`pep` or `aa`), `threshold`, `coverage`, `precision`, and `recall`. Each exported curve contains at
most 500 points, evenly spaced in coverage. InstaNovo computes the AUC from **all points before
downsampling**.

MLflow logs the same table at `precision_coverage/precision_coverage_curves.csv` and a
precision–coverage plot with one line per group at `figures/precision_coverage.png`. During training,
InstaNovo logs both precision–coverage AUCs at each validation step, overall and per group, and omits
the curve files.

## Evaluation tables

Some results are tables rather than single numbers. Each has a `group` column: `all` for the whole
evaluation set, then one block per validation group. They are computed in
`instanovo.utils.evaluation_tables`.

### Recall by peptide length and by charge

`recall_by_length` has columns `group`, `length_bin`, `n`, `pep_recall` and `aa_recall`,
`recall_by_charge` has `charge` in place of `length_bin`. `n` counts spectra, and `pep_recall` and
`aa_recall` are defined as below, over the spectra of the bin. Length is the number of residues in the
target, not counting N-terminal modifications, in the bins `1-8`, `9-10`, `11-12`, `13-15`, `16-20`,
`21-25`, `26-30` and `31+`. Only bins with spectra appear. Models usually differ most on long peptides
and high charges.

### Calibration

A model is calibrated when its confidence is the probability that its prediction is right: of the
predictions with confidence 0.8, 80% match their target. `calibration` puts the predictions into ten
equal-width confidence bins, `[0, 0.1)`, `[0.1, 0.2)`, ..., `[0.9, 1]`, and has columns `group`,
`bin_lower`, `bin_upper`, `n` (predictions in the bin), `mean_confidence` and `pep_precision` (the
fraction of them that match). Spectra without a prediction are left out, and only bins with
predictions appear.

The **expected calibration error** (`ece`) summarises the table as the gap between confidence and
precision, averaged over all predictions:

```text
ECE = sum over bins b of (n_b / N) * |pep_precision_b - mean_confidence_b|
```

where `n_b` is the number of predictions in bin `b` and `N` the number in all bins. It is 0 for a calibrated
model and at most 1. With bins of 0.1 a model can be off by up to 0.05 within a bin and still score 0.
Calibration matters when a confidence threshold is used to control the false discovery rate.

### Refinement flips

In an InstaNovo+ refinement run, `refinement_flips` compares each spectrum's prediction before
refinement (the transformer's, or the one read from `refinement_path`) with the final prediction.
Columns: `group`, `n`, and the counts `wrong_to_right`, `right_to_wrong`, `right_to_right` and
`wrong_to_wrong`, where right means the peptide matches its target. The last two are the predictions
whose correctness refinement left unchanged. Two rates follow:

- `wrong_to_right_rate`: of the predictions wrong before refinement, the fraction refinement made
  right,
- `right_to_wrong_rate`: of the predictions right before refinement, the fraction it made wrong.

A rate is empty when no prediction was wrong (or right) before refinement. The table needs the
predictions before refinement in the output, which `save_all_predictions` (on by default) keeps.

### Where to find them

- **Results file.** When prediction writes the results file (`result_file_path`, in runs with groups),
  it writes each table beside it, as `<results>_recall_by_length.csv`, `<results>_recall_by_charge.csv`,
  `<results>_calibration.csv` and, in refinement runs, `<results>_refinement_flips.csv`, with a
  `run_name` column first. Rows are appended, as in the results file, which also gets `<group>_ece`.
- **MLflow, prediction.** Each table once, at `evaluation/predict_<name>.csv`, and a plot of precision
  against confidence, one line per group, at `figures/predict_calibration.png`.
- **MLflow, training.** At each validation, the tables except `refinement_flips` at
  `evaluation/eval_<name>.csv`, overwritten so they hold the latest validation. The calibration plot is
  drawn once, at the end of training, from the validation of the best checkpoint (the last validation
  when no `checkpoint_metric` is set), at `figures/eval_calibration.png`.
- **Scalars.** `ece`, overall and per group, at each validation (`eval/ece`, `eval_<group>/ece`) and once per
  prediction run (`predict/ece`, `predict_<group>/ece`), in refinement runs, `predict/refinement_wrong_to_right_rate` and
  `predict/refinement_right_to_wrong_rate`. A value that is undefined, such as the ECE of a group without
  predictions, is not logged.

## Peptide-level metrics

A prediction matches its target when both have the same number of residues and every residue matches
(as defined below).

| Metric | Definition |
|---|---|
| `pep_recall` | Matching predictions / all spectra |
| `pep_prec` | Matching predictions / spectra with a prediction, NaN when no spectrum has one |
| `pep_precision_coverage_auc` | Area under peptide precision against coverage, at every confidence threshold (see [Precision–coverage curves](#precision-coverage-curves)) |
| `pep_precision_recall_auc` | Area under peptide precision against peptide recall, sampled at 21 confidence quantiles, at most `pep_recall`. Called `auc` before v1.3.0 |
| `pep_recall_at_<fdr>_fdr` | Peptide recall at the confidence threshold where peptide precision reaches 1 − FDR. Validation reports FDRs of 0.01 and 0.05, prediction runs report each FDR in `filter_fdr_threshold` (`[0.01, 0.05]` by default, one number also works) |
| `pep_prec_at_<c>_coverage` | Peptide precision at the first confidence threshold that keeps at least a fraction `c` of all spectra, read off the precision–coverage curve, NaN (not logged) when the model predicts fewer than that. Validation reports `c` = 0.5 and 0.9, prediction runs each value in `report_precision_at_coverage` (`[0.5, 0.9]` by default) |
| `pep_recall_group_mean` | Validation only: the unweighted mean of the per-group `pep_recall`, so each group counts the same whatever its size, without validation groups, `pep_recall`. Training selects the best checkpoint on it by default (`checkpoint_metric: pep_recall_group_mean`, `checkpoint_metric_mode: max`) |
| `pep_recall_top_<k>` | Spectra whose target matches one of the first `k` beams / all spectra, for `k` = 1, 3 and 5 (see [Decoding](#decoding)) |

## Residue-level metrics

| Metric | Definition |
|---|---|
| `aa_prec` | Matched residues / residues in all predictions, NaN when there are no predictions |
| `aa_recall` | Matched residues / residues in all targets |
| `aa_precision_coverage_auc` | Area under residue precision against coverage, at every confidence threshold (see [Precision–coverage curves](#precision-coverage-curves)) |
| `aa_er` | Residue error rate: edits (substitutions, insertions and deletions) needed to turn each prediction into its target, summed over all spectra and divided by the total number of target tokens |

`aa_er` compares token sequences directly, `aa_prec` and `aa_recall` use the mass-based matching below.
A token is a residue together with its modification, such as `M[UNIMOD:35]`, or an N-terminal
modification on its own, such as `[UNIMOD:1]`. Tokens must match exactly, except that I and L count
as the same residue. So, unlike `aa_recall`, `aa_er` counts these as errors:

- a missing, extra or misplaced modification: a missing oxidation is one substitution, and a
  phosphorylation on the neighbouring residue is two,
- a missing N-terminal modification: one deletion, since it is a token of the target,
- a mass-equivalent alternative: K for Q is one substitution, and GG for N is two edits.

## Decoding

These describe what the decoder returned rather than how well it matches the labels.

| Metric | Definition | Reported in |
|---|---|---|
| `no_prediction_rate` | Spectra without a prediction / all spectra | Validation and prediction runs |
| `precursor_match_rate` | Predictions whose mass is within the precursor tolerance of the precursor / spectra with a prediction | Validation and prediction runs |
| `pep_recall_top_<k>` | Spectra whose target matches one of the first `k` beams / all spectra | Prediction runs that decode with beams (`num_beams` > 1) |

- **No prediction** is an empty sequence, as from a beam search that finished no beam. Prediction runs
  also report a prediction of N-terminal modifications without a residue as empty, so it counts too.
- **The precursor match** compares `delta_mass_ppm`, the prediction's mass error at the closest
  isotope that `isotope_error_range` allows, with the decoder's tolerance: `precursor_tolerance_ppm` in
  prediction runs and the model's `precursor_tolerance_ppm` in validation. A match is strictly within the
  tolerance, as the decoders apply it. Spectra without a prediction are left out, so read it beside
  `no_prediction_rate`. A rate below 1 means the decoder fell back to sequences outside the tolerance.
- **Recall over the top beams** counts a spectrum once any of its first `k` beams matches its target.
  `pep_recall_top_1` is the recall of the best beam, normally `pep_recall`. The gap between it and
  `pep_recall_top_5` is the recall a better reranking of the beams could still gain. Only values of `k`
  up to the number of beams are reported.

## Matching residues

Residues are matched by mass, not by name, in the way Novor and Casanovo do. So I and L match, and so do
two spellings of the same modification.

1. **From the N-terminus.** Both peptides are walked residue by residue, keeping their cumulative masses
   in step. When the two cumulative masses agree within 0.5 Da, the residues at that point are aligned,
   an aligned pair counts as a match if their own masses agree within 20 ppm of the predicted residue's
   mass. Before v1.3.0 this was 0.1 Da, see [Residue matching tolerance](residue_matching.md).
2. **From the C-terminus.** The residues from the C-terminus back to the first position the N-terminal
   pass did not match are walked the same way, from the other end.

The second pass is new in v1.3.0, v1.2.0 and before stopped after the first. A single mass error (a substitution, a missing or extra residue, or a
wrong N-terminal modification) used to shift every later cumulative mass and void all residues after it.
Now the residues on the far side of it are matched from the C-terminus:

| Target | Prediction | Matched residues, N-terminus only | Matched residues, both ends |
|---|---|---|---|
| `ABCDE` | `ACCDE` | 1 | 4 |
| `PEPTIDEK` | `GEPTIDEK` | 0 | 7 |
| `PEPTIDEK` | `PEPTDEK` | 4 | 7 |
| `[UNIMOD:5][UNIMOD:385]-PEPTIDEK` | `[UNIMOD:1]-PEPTIDEK` | 0 | 8 |

The second pass follows Casanovo's `aa_match_prefix_suffix`. A peptide still matches only if every
residue pairs up, which the N-terminal pass already finds, so the peptide-level metrics don't change.

Residues between two errors of different mass are not matched from either end: `PEPTIDEK` against
`GEPTIDEG` matches no residues.

Each residue matches at most once. When the prediction repeats a residue next to an error, both passes can
reach the same residue: in `SNMTCF` against `SGGMTCCF`, each pass matches the target `C` with a different
predicted `C`. It counts once, so 5 of the 6 target residues match.

## Residue substitutions

`aa_prec` and `aa_recall` say how many residues are right, not which residue was predicted for which.
Residues match by mass, so a swap between two residues of the same mass counts as correct there and doesn't
show at all: I for L, deamidated N (`N[UNIMOD:7]`) for D, and deamidated Q (`Q[UNIMOD:7]`) for E, which
have the same elemental composition. Swaps that are close in mass but not equal, such as K for Q (284 ppm
apart) and F for oxidised M (`M[UNIMOD:35]`, 224 ppm), fall outside the 20 ppm tolerance and count as wrong,
but `aa_prec` and `aa_recall` don't say which residue replaced which. The residue substitution table names
both kinds.

`Metrics.residue_substitutions(targets, predictions)` pairs residues with the same alignment as
`aa_recall` (both passes above) and counts each pair by token, so `I` predicted as `L` is its own entry.
A residue of a different mass breaks the cumulative mass, so the alignment leaves it unpaired. When the
only unpaired residues between two aligned pairs, or between a pair and an end of the peptide, are one
target and one predicted residue that don't match, they are counted as a substitution. Any other unpaired
residue is an insertion or a deletion, written with `-` on the missing side:

| Target | Prediction | Counted, besides the identical pairs |
|---|---|---|
| `PEPTIDEK` | `PEPTLDEK` | `I` → `L` |
| `PEPKA` | `PEPQA` | `K` → `Q` |
| `PEPTIDEK` | `PEPWIDEK` | `T` → `W` |
| `PEPTIDEK` | `PEPTWIDEK` | `-` → `W` (insertion) |
| `PEPTIDEK` | `PEPTDEK` | `I` → `-` (deletion) |
| `[UNIMOD:1]-PEPK` | `[UNIMOD:5]-PEPK` | `[UNIMOD:1]` → `[UNIMOD:5]` |
| `PEPNK` | `PEPGGK` | `N` → `G`, `-` → `G` |

Every target residue and every predicted residue is counted once. In a block of several residues against
a different number of the same total mass, such as `N` against `GG`, the walks from the two ends pair `N`
with a different `G`. The table keeps the first pair by position and counts the other `G` as an insertion.

The pairs of matching residues are exactly the matches `aa_recall` counts.

### Where to find it

- **Results file.** When prediction writes the results file (`result_file_path`, in runs with
  groups), it writes the table beside it, as `<results>_residue_substitutions.csv`, with columns `run_name`, `group`, `target`, `predicted` and
  `count`. Each validation group has its rows, and the group `all` counts every prediction. Rows are
  appended, as in the results file.
- **MLflow, prediction.** The table, at `evaluation/predict_residue_substitutions.csv`, per-residue
  precision and recall, at `evaluation/predict_residue_precision_recall.csv`, and a heatmap of the most
  frequent substitutions, insertions and deletions, at `figures/predict_residue_substitutions.png`.
- **MLflow, training.** At each validation, the same two tables at `evaluation/eval_residue_substitutions.csv`
  and `evaluation/eval_residue_precision_recall.csv`, overwritten so they hold the latest validation. The
  heatmap is drawn once, at the end of training, from the validation of the best checkpoint (the last
  validation when no `checkpoint_metric` is set), at `figures/eval_residue_substitutions.png`.
- **Scalars.** At each validation and once per prediction run, the rates of the tracked confusions,
  as `eval/substitutions.<name>` or `predict/substitutions.<name>` overall, and in the group's section
  (`eval_<group>/substitutions.<name>`) per group:

  | Name | Rate |
  |---|---|
  | `i_to_l`, `l_to_i` | Target I predicted as L, and L as I |
  | `k_to_q`, `q_to_k` | Target K predicted as Q, and Q as K |
  | `f_to_m_ox`, `m_ox_to_f` | Target F predicted as `M[UNIMOD:35]`, and `M[UNIMOD:35]` as F |

  Each rate is the count of the pair over every count with that target residue, deletions included. A
  rate is left out when that residue is in no target.

### Reading the table

`Metrics.substitution_table(targets, predictions, groups)` builds the table, per group and overall.

Rows where `target` equals `predicted` are correct by name. A row with `-` as `predicted` counts target
residues the prediction missed, and one with `-` as `target` predicted residues with no target residue.
Every other row is a substitution, those of the same mass were counted as correct by `aa_recall`.

The per-residue table derives, for each token, `n_target`, `n_predicted` and `n_correct` (pairs with
both sides that token), with `recall = n_correct / n_target` and `precision = n_correct / n_predicted`.
Unlike `aa_prec` and `aa_recall`, these score by name: an I predicted as L lowers the recall of I and
the precision of L. They come from `instanovo.utils.metrics.residue_precision_recall`.

## Recall against training data

Per-residue recall goes up with how much training data carries the residue, but not for every residue.
Some have plenty of training data and stay poor: their mass is ambiguous (deamidation adds 0.984 Da,
almost one isotope) or their labels are wrong. Others are learned from little data because their mass
is distinctive. Plotting each residue's recall against its training data shows which is which.

**Training counts.** At the start of training, the trainer counts, for each residue of the vocabulary,
the training spectra and the distinct training peptides that carry it
(`instanovo.utils.metrics.residue_training_counts`). It counts the spectra of each distinct label
(`SpectrumDataFrame.get_sequence_counts`) and tokenizes each label once, remapped to the vocabulary. A
residue that occurs twice in a label counts once for it. Set `count_training_residues: false` to skip
this.
- The counts are logged once, at `evaluation/train_residue_counts.csv`.
- They are stored in every checkpoint, under `train_residue_counts`. Prediction runs read them from there
  (`AccelerateDeNovoPredictor.load_train_residue_counts`), so they can draw the plot for that model without
  its training data. A checkpoint without them, or a pretrained model loaded by name, gets no plot.

**Trend and outliers.** `recall_against_training` pairs each residue's recall (from the per-residue table
above) with its training spectra.
- **The trend** is a logistic fit of recall on log10 training spectra, each residue weighted by its target
  sites, over the residues with at least 20 sites (`RECALL_TREND_MIN_SITES`).
- **Position:** a residue is `above` or `below` the trend when its 95% Wilson interval lies entirely on
  that side. With many sites even a small gap counts, so the plain amino acids often fall on one side or
  the other. Residues with fewer than 20 sites have no position.

**Where to find it**
- **Table:** `evaluation/<prefix>_recall_vs_training.csv`, with columns `residue`, `n_target`,
  `n_correct`, `recall`, `recall_low`, `recall_high`, `spectra`, `peptides`, `trend` and `position`.
  `<prefix>` is `eval` during training, overwritten at each validation, and `predict` in prediction runs.
- **Scalars:** at each validation and once per prediction run, under `<prefix>/recall_vs_training/`:
  - `spearman`: the rank correlation between training spectra and recall, over residues with at least 20
    sites,
  - `residues`: how many residues have at least 20 sites,
  - `above_trend` and `below_trend`: how many of them sit clearly above or below the trend.
- **Plot:** `figures/<prefix>_recall_vs_training.png`, drawn once:
  - during training, at the end, from the best checkpoint's validation (the last validation when no
    `checkpoint_metric` is set),
  - in prediction runs, at the end.

  Plain amino acids, modifications and suppressed modifications have their own colours. Residues with
  fewer than 20 sites are hollow. The residues farthest from the trend are labelled, at most 15.

## What the spectra can tell apart

A spectrum fixes a peptide's sequence only where it holds fragment ions. Between two cleavage sites with
no b or y ion, any reordering of the residues, or any composition of the same mass (GG for N, a swapped
pair), explains the observed fragments equally well. Part of what `pep_recall` counts as wrong is a
choice the spectrum does not make. Prediction runs with targets report, overall and per group
(`predict/fragment.<metric>`, and `fragment_<metric>` in the results):

| Metric | Definition |
|---|---|
| `cleavage_coverage` | Mean share of a label's cleavage sites with a b or y fragment observed |
| `fully_determined_rate` | Share of labelled spectra with a fragment at every cleavage site |
| `pep_recall_up_to_ambiguity` | Share of labelled spectra whose prediction no observed fragment tells apart from the label: the label's total mass, and a cleavage at the label's prefix mass at every supported site |

How to read them:

- **`pep_recall_up_to_ambiguity` − `pep_recall`** is the part of the error the spectra could not have
  settled. A model is not expected to close it from fragments alone.
- **`fully_determined_rate` is not a ceiling on `pep_recall`.** Few spectra have a fragment at every site
  (the first site needs a b1 ion, which is rarely observed), and a model still gets many of the others
  right from what it has learned about peptides. It says how much of a set the fragments alone pin down.
- **Comparing sets:** a set with low coverage has more of its error in ambiguity, so its recall gap is
  not all model.

Fragments are b and y ions, singly charged, and doubly charged when the precursor is 3+ or more, matched
within `fragment_tolerance_ppm` (20 ppm by default, null to skip). Neutral losses, a ions and internal
fragments are not counted, so coverage is a lower bound and the forgiven recall an upper bound. All three
are measured against the label, which is a database-search identification and can itself be wrong.

## Sequence identity

The metrics above match residues by mass, so they say whether a prediction has the right masses, not
the right residues. However tight the per-residue tolerance, residues of identical mass always match:
I and L, and deamidated N and Q against D and E. At 0.1 Da, K and Q (284 ppm apart) and F and oxidised
M (224 ppm) match too, at 20 ppm they do not.
The `identity` evaluation scores the same predictions by identity. It aligns them on cumulative mass
exactly as above, from both ends, but counts an aligned pair only when the two tokens are the same
residue with the same modification. A peptide matches when it has as many tokens as its target and
every one is the same.

It reports peptide and residue precision and recall in two variants, overall and per group, in the
results of prediction runs (`identity_<metric>`). To keep MLflow readable, only the two peptide
recalls, `pep_recall_strict` and `pep_recall_il`, are logged as metrics (`predict/identity.<metric>`,
`eval/identity.<metric>`), all eight values go into the evaluation's table,
`evaluation/<prefix>_identity.csv`, one row per group:

| Metric | I and L |
|---|---|
| `pep_recall_strict`, `pep_prec_strict`, `aa_recall_strict`, `aa_prec_strict` | different residues |
| `pep_recall_il`, `pep_prec_il`, `aa_recall_il`, `aa_prec_il` | the same residue |

Denominators are as for the mass-based metrics. A precision with no prediction is left out rather than
reported. Deamidated N and Q always count as different from D and E here, `identity_metrics(...,
deamidation_equal=True)` merges them, as ProteoBench's deamidation switch does.

The gap between `pep_recall` and `pep_recall_il` is the share of spectra the mass rule credits for a
residue that is not the label's: deamidation against D/E at any tolerance, and K/Q and F/M(ox) at a
tolerance loose enough to accept them. The gap between `pep_recall_il` and `pep_recall_strict` is I/L.

## Recall per peptide

`pep_recall` counts spectra, so a peptide measured a thousand times weighs a thousand times more than
one measured once. In a set dominated by a few repeated peptides, recall moves with those few: on one
validation set, two training seeds differed by 7.9 points of peptide recall because one predicted two
heavily repeated peptides and the other did not, and by 0.3 points per peptide.

The `per_peptide` evaluation reports, overall and per group, in prediction runs and at each validation.
Only `pep_recall_per_peptide` is logged as an MLflow metric (`predict/per_peptide.pep_recall_per_peptide`,
`eval/per_peptide.pep_recall_per_peptide`), the other two describe the data rather than the model, and are in the results
and the evaluation's table, `evaluation/<prefix>_per_peptide.csv`:

| Metric | Definition |
|---|---|
| `pep_recall_per_peptide` | For each distinct target peptide, the share of its spectra predicted correctly (as for `pep_recall`), averaged over peptides |
| `n_peptides` | Distinct target peptides, peptides that differ only by I/L are one |
| `top_peptide_share` | Share of spectra held by the most frequent target peptide |

When `top_peptide_share` is large, `pep_recall` and `pep_recall_per_peptide` can disagree by points,
compare models on both.

## Modified residues

The `ptm` evaluation reports how well modifications are placed, overall and per group, in prediction
runs (`predict/ptm.<metric>`) and at each validation (`eval/ptm.<metric>`). Residues are aligned as for
[sequence identity](#sequence-identity), with I and L the same residue. A modified target residue is
recovered when it is paired with the same residue carrying the same modification, so a phosphate on
the neighbouring residue, or F in place of oxidised M, does not count.

| Metric | Definition |
|---|---|
| `ptm_recall` | Recovered modified residues / modified residues in all targets |
| `ptm_prec` | Recovered modified residues / modified residues in all predictions |

N-terminal modifications count, the fixed carbamidomethylation of C does not. A table with one row per
modified residue (`token`, `modification`, `n_target`, `n_predicted`, `n_matched`, `recall`, `precision`)
is logged to MLflow as `evaluation/<prefix>_ptm.csv`. A modification on different residues, such as
oxidised M and hydroxyproline (`UNIMOD:35`), gets a row each, sum the rows of a `modification` to pool
them.

## Comparing with Casanovo { #comparing-with-casanovo }

To decide which predicted residues are correct, InstaNovo lines the predicted peptide up against the
target by mass. The rule goes back to Novor ([Ma, 2015](https://doi.org/10.1007/s13361-015-1204-0)): a predicted
residue is correct when its mass is within 0.1 Da of the target residue's, and the residues before each of them add
up to masses within 0.5 Da of each other. DeepNovo ([Tran et al., 2017](https://doi.org/10.1073/pnas.1705691114))
used the same rule. Casanovo ([Yilmaz et al., 2022](https://proceedings.mlr.press/v162/yilmaz22a.html)) took it from
DeepNovo and added a second comparison, from the other end of the peptide. InstaNovo, Casanovo and
[casanovoutils](https://github.com/Noble-Lab/casanovoutils) (Noble-Lab's evaluation scripts) all compare the two
peptides twice:

1. **From the start (the N-terminus).** Residue masses are added up along both peptides. Wherever the two
   running totals agree within 0.5 Da (the cumulative threshold), the residues at that point line up. Two
   residues that line up count as a match when their own masses are close enough (the per-residue
   threshold).
2. **From the end (the C-terminus).** The residues after the first one that failed to match are compared
   the same way, starting from the other end. So one wrong residue does not make every residue after it
   wrong too.

[Matching residues](#matching-residues) shows examples. InstaNovo differs from Casanovo and casanovoutils
in the following ways:

| | InstaNovo (default) | Casanovo and casanovoutils |
|---|---|---|
| Per-residue threshold | 20 ppm | 0.1 Da |
| Cumulative threshold | 0.5 Da | 0.5 Da |
| K for Q (284 ppm apart), F for M(ox) (224 ppm) | wrong | right, both are within 0.1 Da |
| A target residue that both comparisons match, each time to a different predicted residue (example below) | counts once | counts twice |
| Spectra without a prediction | in the coverage denominator, ranked last | casanovoutils: in the denominator, at a score of −1 |
| Residue-level curve | each residue takes its peptide's confidence | casanovoutils: tokens aligned by inserting gaps, each residue ranked by its own score |

InstaNovo's default is stricter than Casanovo's. Both differences that change a score point the same way:
the 20 ppm threshold counts the K/Q and F/M(ox) swaps as wrong, and each residue is counted once. A peptide
that matches under InstaNovo's rule always matches under Casanovo's, so for the same predictions
InstaNovo's peptide-level numbers are never higher than Casanovo's.

Novor, DeepNovo and InstaNovo up to v1.2.0 also used 0.1 Da per residue, and compared from the start only.
The 20 ppm threshold is stricter than all of them. Comparing from both ends is more lenient: it credits the
residues after an error, so v1.3.0's residue-level numbers come out higher than theirs for the same
predictions (see [Comparing with v1.2.0 and before](#comparing-with-v120-and-before)). Its peptide-level
numbers are never higher.

InstaNovo's default counts the K/Q and F/M(ox) swaps as errors, where Casanovo counts them as correct.
Numbers computed with casanovoutils, including published comparisons that score InstaNovo with it, use
Casanovo's convention. On the ProteoBench benchmark the difference is small. Of 12.2 million residues, Casanovo's
threshold counts 1,016 more as correct, all of them K/Q or F/M(ox) swaps. Peptides that match exactly go from
72.78% with InstaNovo's default to 72.80% with Casanovo's threshold (see
[Residue matching tolerance](residue_matching.md)).
It can be larger on data with more lysine, glutamine or oxidised methionine.

A residue counts twice in Casanovo when the prediction repeats a residue next to an error. Take the
target `SNMTCF` and the prediction `SGGMTCCF`. The prediction has `GG` in place of `N`, which weighs the
same, and an extra `C`. Solid lines join residues that match. The dashed bracket joins `N` to the `GG` of
the same mass, which aligns the two without a match:

```text
From the start   target       S     N     M   T   C       F
                              │   ┌╌┴╌┐   │   │   │
                 prediction   S   G   G   M   T   C   C   F

From the end     target       S     N     M   T   C       F
                                                  └───┐   │
                 prediction   S   G   G   M   T   C   C   F
```

The comparison from the start pairs the target's `C` with the first predicted `C`. The comparison from the
end pairs it with the second. Casanovo counts both pairs, so it reports 6 matched residues out of 6. The
second count for `C` takes the place of `N`, which has no match. InstaNovo counts the target's `C` once, so
it reports 5 out of 6.

To score with Casanovo's thresholds, set the per-residue threshold to 0.1 Da:

```bash
instanovo predict \
    data_path=... \
    residue_ind_mass_units=da \
    residue_ind_mass_threshold=0.1
```

This makes the peptide-level metrics and `pep_precision_coverage_auc` comparable with Casanovo's. Counting
each residue once never changes whether a whole peptide matches. It changes `aa_prec` and `aa_recall` only
for predictions whose mass differs from the target's. The
residue-level curve still differs in alignment and in which score ranks each residue, so compare
`aa_precision_coverage_auc` with casanovoutils' residue-level numbers with care.

## Comparing with v1.2.0 and before

The change raises `aa_prec` and `aa_recall` for the same predictions. On the 779,879 spectra of
ProteoBench's nine-species v2 benchmark, with the 133-residue model:

| Decoding | `aa_prec`, v1.2.0 matching → v1.3.0 | `aa_recall`, v1.2.0 matching → v1.3.0 |
|---|---|---|
| Knapsack beam search (10 beams) | 0.820 → 0.855 (+3.6) | 0.820 → 0.855 (+3.6) |
| Beam search (10 beams) | 0.815 → 0.861 (+4.6) | 0.815 → 0.860 (+4.6) |
| Greedy | 0.750 → 0.834 (+8.4) | 0.748 → 0.832 (+8.4) |

Peptide recall and precision are identical under both. Greedy gains most, because it makes more single
errors, and v1.2.0's matching counted every residue after an error as wrong. Both columns use the 0.1 Da
per-residue threshold, so they show the change in matching alone, the 20 ppm default changes `aa_*` further, as
[Residue matching tolerance](residue_matching.md) describes.

To compute residue-level numbers comparable with v1.2.0 and before, match from the N-terminus only, with
v1.2.0's 0.1 Da per-residue threshold:

```python
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet

residue_set = ResidueSet(
    residue_masses={"P": 97.052764, "E": 129.042593, "T": 101.047679, "I": 113.084064, "D": 115.026943, "K": 128.094963, "G": 57.021464}
)
targets, predictions = ["PEPTIDEK"], ["GEPTIDEK"]

aa_prec, aa_recall, pep_recall, pep_prec = Metrics(residue_set).compute_precision_recall(targets, predictions)
assert aa_recall == 7 / 8  # v1.3.0 and later

v1_2 = Metrics(residue_set, prefix_only=True, ind_mass_threshold=0.1, ind_mass_units="da")
aa_prec, aa_recall, pep_recall, pep_prec = v1_2.compute_precision_recall(targets, predictions)
assert aa_recall == 0.0  # v1.2.0 and before
```

Every training and evaluation run records the rule it used, as MLflow parameters:

- `metrics.matching`: `mass, both ends` or `mass, N-terminus only`;
- `metrics.ind_mass_threshold` and `metrics.ind_mass_units`: the per-residue tolerance, such as 20 and `ppm`;
- `metrics.cum_mass_threshold` and `metrics.cum_mass_units`: the cumulative tolerance, such as 0.5 and `da`;
- `metrics.prefix_only` and `metrics.il_equal`.

Prediction runs also write them as columns of the grouped results file.
