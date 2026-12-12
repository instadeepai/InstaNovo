# Introducing InstaNovo v1.3.0

![InstaNovo-new-generation](https://instanovo.ai/wp-content/uploads/2025/04/InstaNovo-new-generation-1200x673.webp)

<!-- TODO(v1.3.0): the header image is the v1.1 post's, a placeholder. Replace it with the v1.3.0 image, and add "_Originally published at [instanovo.ai](...) on <date>._" once the post is on instanovo.ai. -->

## Announcing InstaNovo v1.3.0

InstaNovo v1.3.0 comes with a retrained model. In short:

- **Beyond the standard residues, it can predict 79 post-translational and induced modifications.**
  Among the new ones are the TMT, TMTpro and iTRAQ labels, the
  SILAC labels, the GlyGly remnant of ubiquitination, lysine acetylation, succinylation and crotonylation,
  lysine and arginine methylation, citrullination and hydroxyproline. See
  [what v1.3.0 can predict](#what-v130-can-predict).
- **We train on a larger and cleaner dataset.** InstaNovo v1.3.0 trained on 101.5 million spectra of 4.35 million
  peptides, up from about 59 million spectra. We [cleaned the data](#training-data) first, ensuring no peptide of
  the validation or test sets is in the training data.
- **It predicts more peptides accurately.** On [our eight test sets](#our-test-sets), peptide recall rises from 0.775 to
  0.794. On ProteoBench's [nine-species benchmark](#proteobench-nine-species) it rises from 0.728 to 0.735,
  and from 0.422 to 0.500 when I and L are counted as separate residues.
- **Three models can vote.** We trained three v1.3.0 models. As an ensemble, the three models together predict 80.6% of the
  test peptides and 74.4% on nine-species. See [three models in one](#three-models-in-one).
- **InstaNovo+ is retrained too.** We also ship a preliminary checkpoint for our diffusion model, `instanovoplus-v1.3.0-alpha`.
  Refinement is now off unless you [ask for it](../how-to/predicting.md#basic-prediction).
- **Its residue matching is stricter.** Each residue's mass must fall within 20 ppm, where older releases
  allowed 0.1 Da. Residues are now bidirectionally matched, so residue metrics
  [can't be compared](#residue-matching-and-new-metrics) with those of older releases.

There are clear tradeoffs with this new InstaNovo version. It ranks its own predictions less well than v1.2.0 does, so it keeps
fewer peptides at 1% FDR. We say more about that [below](#where-v130-is-behind).

## Getting started

Install the release and predict as before:

```bash
pip install "instanovo[cu130]"
instanovo predict --data-path spectra.mgf --output-path predictions.csv
```

The [quick overview](../tutorials/getting_started.md) lists the install command for other GPUs and for
CPUs. `instanovo predict` now uses the v1.3.0 model, decodes with
[beam search](../how-to/predicting.md#beam-search) over five beams, and doesn't refine with InstaNovo+ unless
given `--with-refinement`. The [prediction guide](../how-to/predicting.md) covers these options.

To try the new modifications, the ensemble and the nine-species benchmark yourself, open the
[notebook introducing v1.3.0](https://github.com/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo_v1.3.0.ipynb).
It runs on a CPU, in Colab or on your own machine.

## What v1.3.0 can predict

v1.2.0 could decode 30 residues: the 20 amino acids, 7 modified residues and 3 N-terminal modifications. v1.3.0
can call 100: the 20 amino acids, selenocysteine, 64 modified residues and 15 N-terminal modifications. For an
extensive list see the [modifications reference](../reference/modifications.md).

Some of these modifications are predicted with low recall. Those are suppressed by default: the decoder
never predicts them. The list comes from the model's recall of each residue on held-out spectra, and
[you can change it or turn it off](../reference/modifications.md#suppressed-residues).
Selenocysteine is suppressed too. To predict it anyway, add `suppression=none` to the
`instanovo predict` command, or set your own list.

On the modified peptides of our test sets, v1.3.0 recalls more of every modification older releases can
predict, and it predicts many new ones. Of the TMT- and TMTpro-labelled peptides it recalls 0.69 and 0.71, of
those with a diGly remnant 0.71, and of the succinylated ones 0.63. Heavy SILAC labels are the hardest, at 0.48.

![Peptide recall per modification on the modified-peptides test set for InstaNovo v1.0.0 to v1.3.0, and for modifications only v1.3.0 can predict](../assets/performance_modifications_light.svg#only-light)
![Peptide recall per modification on the modified-peptides test set for InstaNovo v1.0.0 to v1.3.0, and for modifications only v1.3.0 can predict](../assets/performance_modifications_dark.svg#only-dark)

The more training spectra carry a residue, the more often v1.3.0 gets it right, with clear exceptions.
Deamidation adds 0.984 Da, almost the mass difference between two isotopes, so v1.3.0 recalls only 0.12 of
deamidated glutamines despite 300,000 training spectra. The residues in orange are the ones suppressed by default.

![Recall of each residue against the number of training spectra that carry it, for InstaNovo v1.3.0](../assets/performance_residues_light.svg#only-light)
![Recall of each residue against the number of training spectra that carry it, for InstaNovo v1.3.0](../assets/performance_residues_dark.svg#only-dark)

## Training data

v1.3.0 trains on the four sources of v1.2.0 and one new source. The four are
[ProteomeTools](https://www.proteometools.org/), [MassIVE-KB](https://massive.ucsd.edu/ProteoSAFe/static/massive-kb-libraries.jsp),
and two sets that the [CompOmics](https://www.compomics.com/) group reprocessed:
[18 PRIDE projects](https://huggingface.co/datasets/InstaDeepAI/CompOmics_PRIDE) and
[phosphorylation data](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-P). The new source holds 82
PRIDE projects whose raw files were searched again with one pipeline, built for the
[InstaNovo foundation model](https://www.biorxiv.org/content/10.64898/2026.09.03.747733v2).

Together they hold 169 million spectra. Cleaning removed 40% of the total:

| Step | Spectra removed | Spectra left |
| --- | ---: | ---: |
| All sources | | 168,955,785 |
| Labels that fail an independent check, and spiked-in calibration peptides | 6,418,707 | 162,537,078 |
| The same scan exported by more than one source | 19,675,704 | 142,861,374 |
| Peptides moved to validation and test | 532,301 | 142,329,073 |
| Near-copies of evaluation spectra, and repeated spectra | 2,328 | 142,326,745 |
| At most 100 spectra per precursor | 40,799,416 | 101,527,329 |

A precursor is one peptide, with its modifications, at one charge. The last step keeps common peptides
from overshadowing the rest.

Every peptide is part of only one of the training, validation and test sets. So a test score measures
how well the model sequences peptides it has never trained on. That wasn't true of the older releases,
whose training data overlaps their test sets at the peptide level. The [models reference](../reference/models.md)
describes the data, the cleaning and the splits in detail, and the training guide shows how to
[train the same recipe](../how-to/training.md#reproducing-a-released-model).

The training, validation and test data are on Hugging Face, in
[`InstaDeepAI/InstaNovo-data`](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-data/tree/instanovo-v1.3.0)
under the tag `instanovo-v1.3.0`. The training split is about 280 GB, so this reads it as a stream, a row at a time,
without downloading it first:

<!-- skip: next "reads from Hugging Face" -->
```python
from datasets import load_dataset

train = load_dataset("InstaDeepAI/InstaNovo-data", split="train", revision="instanovo-v1.3.0", streaming=True)
print(next(iter(train))["sequence"])
```

## Benchmarks

### Our test sets

We scored v1.2.0 and v1.3.0 on the same spectra. These are the 523,569 test spectra whose labels v1.2.0's
30 residues can spell, so both models can get them right.
[Peptide recall](../reference/metrics.md#peptide-level-metrics), decoding with five beams, with I and L
counted as one:

| Test set | v1.2.0 | v1.3.0 |
| --- | ---: | ---: |
| ProteomeTools | 0.792 | **0.799** |
| PRIDE | **0.876** | 0.863 |
| MassIVE-KB | **0.889** | 0.881 |
| Phosphorylation | 0.665 | **0.698** |
| Reprocessed PRIDE projects (new source) | 0.616 | **0.738** |
| Modifications | 0.660 | **0.720** |
| Calibration peptides | **0.918** | 0.766 |
| All eight, five beams | 0.775 | **0.794** |
| All eight, greedy | 0.740 | **0.765** |

The eighth set, not in the table, holds peptides the cleaning moved out of the training data. Both models
recall 0.79 of it.

v1.3.0 gains most where its vocabulary and data are new: 12 points on the reprocessed PRIDE projects,
which v1.2.0 never trained on, 6 points on modifications and 3 points on phosphorylation. Counting every
test spectrum v1.3.0 can spell, its recall is 0.783.

On the reprocessed PRIDE projects, LCFM in the chart, most of v1.3.0's lead comes from spectra fragmented by
CID or ETD, which earlier releases rarely sequence. On CID spectra v1.3.0 recalls 0.589 of the peptides and
v1.2.0 0.085. On HCD spectra the lead is 3 to 13 points.

![LCFM peptide recall per fragmentation type for InstaNovo v1.0.0 to v1.3.0](../assets/performance_fragmentation_light.svg#only-light)
![LCFM peptide recall per fragmentation type for InstaNovo v1.0.0 to v1.3.0](../assets/performance_fragmentation_dark.svg#only-dark)

### ProteoBench nine-species

ProteoBench's nine-species benchmark, in its
[de novo module (DDA-HCD)](https://proteobench.cubimed.rub.de/denovo_DDA_HCD), is a public test that neither
model trained on. With ten beams:

| Peptide recall | v1.2.0 | v1.3.0 |
| --- | ---: | ---: |
| By precursor mass, I and L as one | 0.728 | **0.735** |
| I and L told apart | 0.422 | **0.500** |

[Benchmarking on nine-species v2](../how-to/predicting.md#benchmarking-on-nine-species-v2) shows how to run
it yourself.

### Every release on our biological datasets

The [performance page](../explanation/performance.md) scores every release on eight biological validation
datasets. v1.3.0 is best on four of them. v1.2.0 is best on the other four, and it trained on 65% to 75% of
their peptides, hatched in the chart. v1.3.0 trained on none of them.

![Peptide recall per biological validation dataset for InstaNovo v1.0.0 to v1.3.0, with and without InstaNovo+ refinement](../assets/performance_versions_light.svg#only-light)
![Peptide recall per biological validation dataset for InstaNovo v1.0.0 to v1.3.0, with and without InstaNovo+ refinement](../assets/performance_versions_dark.svg#only-dark)

### Three models in one

We [trained the v1.3.0 recipe three times](../how-to/training.md#the-three-v130-transformer-runs), with seeds
101, 102 and 103. The runs differ only in their seed, which sets their starting weights, their dropout and the
order they read the training data in. Seed 102 scored best on the validation spectra, so it is the default
model, `instanovo-v1.3.0`. The other two are published as `instanovo-v1.3.0-seed101` and
`instanovo-v1.3.0-seed103`.

Given all three, `instanovo predict` decodes every spectrum with each model and keeps the answer most of them
give:

```bash
instanovo predict --data-path spectra.mgf --output-path predictions.csv \
    --instanovo-model instanovo-v1.3.0-seed101 --instanovo-model instanovo-v1.3.0-seed102 \
    --instanovo-model instanovo-v1.3.0-seed103
```

The three models don't make the same mistakes, so the vote corrects some of each one's:

| Peptide recall | v1.2.0 | v1.3.0 | Ensemble |
| --- | ---: | ---: | ---: |
| Our test sets, five beams | 0.775 | 0.794 | **0.806** |
| Our test sets, greedy | 0.740 | 0.765 | **0.783** |
| Our test sets, at 1% FDR, five beams | **0.320** | 0.266 | 0.297 |
| Nine-species, ten beams | 0.728 | 0.735 | **0.744** |
| Nine-species, I and L told apart | 0.422 | 0.500 | **0.517** |

The `ensemble_agreement` column counts the models that gave each answer, so it shows how much the three agree.
The ensemble decodes every spectrum three times, so it takes three times as long, and it holds the three
models in memory. [Ensemble of checkpoints](../how-to/predicting.md#ensemble-of-checkpoints) explains the vote.

## Where v1.3.0 is behind

- **Confidence.** At [1% FDR](../reference/metrics.md#precision-and-recall), v1.2.0 keeps 0.320 of the
  test peptides, v1.3.0 keeps 0.266 and the [ensemble](#three-models-in-one) 0.297. So v1.3.0 recalls more
  peptides, but its confidence separates right from wrong predictions less well.
- **Calibration peptides.** In the ProteomeTools datasets, these synthetic peptides are spiked into many runs to calibrate retention
  time. v1.2.0 trained on the peptides of 90% of the spectra in this set, so its 0.918 mostly measures
  how well it remembers peptides it has seen. It says little about how well v1.2.0 sequences new peptides.
  We left these peptides out of v1.3.0's training data, so v1.3.0 meets them for the first time at test,
  and recalls 0.766 of them.
- **PRIDE and MassIVE-KB.** v1.3.0 is about one point behind on both: 0.863 against 0.876 on PRIDE, and
  0.881 against 0.889 on MassIVE-KB. Neither model trained on any of these test peptides, so the gap isn't
  leakage.

## InstaNovo+

InstaNovo+, our diffusion model, is retrained on the same data and residues as the transformer. Its
first checkpoint, `instanovoplus-v1.3.0-alpha`, is preliminary: a larger checkpoint is still training.
On nine-species, decoding alone, it recalls 0.714 of the peptides, as `instanovoplus-v1.1.0` does. With
I and L told apart, it recalls 0.481 against 0.421.

As a refiner of the v1.3.0 transformer it adds little. It lifts nine-species from 0.735 to 0.738 and
leaves our test sets at 0.794. That is why `instanovo predict` no longer refines by default. Add
`--with-refinement` to use it, as the [prediction guide](../how-to/predicting.md#basic-prediction) shows.

We plan to release the larger checkpoint as `instanovoplus-v1.3.0` when its training finishes.

## Decoding speed

Decoding [reuses the attention keys and values](../how-to/predicting.md#decoding-speed) of the residues it
has already predicted, and beam search stops working on spectra whose beams have all finished.

v1.3.0 decodes 2.4 times as fast as v1.2.2 greedily, and 18 times as fast with five beams:

| Decoding | v1.2.2 | v1.3.0 |
| --- | ---: | ---: |
| Greedy | 159 s | 65 s |
| Beam search, five beams | 1,467 s | 81 s |

Both predicted the same 20,000 nine-species spectra on one RTX 5060 Ti, in fp16 with 128 spectra per batch.
Each release ran its own model: v1.2.2 `instanovo-v1.2.0` on PyTorch 2.8, v1.3.0 `instanovo-v1.3.0` on PyTorch
2.13. The times are those `instanovo transformer predict` reports for predicting, without loading the model and
the data, and a second run matched them within half a second.

## Residue matching and new metrics

v1.3.0 matches residues more strictly: each residue's mass must agree within 20 ppm, where older releases
allowed 0.1 Da. It also matches the residues of a prediction to those of the label from both ends of the
peptide, and counts each residue once. Matching from both ends finds the correct residues after a mismatch,
which matching from the start alone misses. So residue precision and recall come out higher than older
releases report for the same predictions, and peptide recall barely moves. Compare residue metrics only
between runs scored by the same release. The [metrics reference](../reference/metrics.md#matching-residues)
explains the rules with worked examples, and shows how to
[score predictions as v1.2.0 did](../reference/metrics.md#comparing-with-v120-and-before).

The release also adds metrics: [recall at 1% and 5% FDR](../reference/metrics.md#peptide-level-metrics),
[precision and recall of each modification](../reference/metrics.md#modified-residues), and ProteoBench's
[precision-coverage curves](../reference/metrics.md#precision-coverage-curves).

## Upgrading

Some changes break existing setups:

- **Refinement is opt-in.** `instanovo predict` refines with InstaNovo+ only when given `--with-refinement`.
- **Python 3.11 or newer.** Python 3.10 is no longer supported.
- **ProForma output.** Every prediction column holds valid ProForma, the beam columns included. Several
  N-terminal modifications form one group, closed by one hyphen: `[UNIMOD:5][UNIMOD:385]-PEPTIDEK`. Code that
  parses predictions may need updating. The tokens are in the `*_tokenised` columns.
- **Residue metrics.** `aa_prec` and `aa_recall` can't be compared with v1.2.0's, since residues are now
  [matched from both ends and within 20 ppm](#residue-matching-and-new-metrics). Peptide-level metrics barely
  move.
- **v1.2.0 stays available.** `instanovo predict --config-name v1.2.0` predicts with the v1.2.0 model.
- **Renamed settings.** Several configuration keys and Python names changed.

The [changelog](https://github.com/instadeepai/InstaNovo/blob/main/CHANGELOG.md) lists every change.

## Thank you

Thanks to everyone who reported problems with v1.2.

<!-- TODO(v1.3.0): name the team's contributors here, if the post is to name them. -->
