# Explanation: InstaNovo Performance

This page compares the released InstaNovo checkpoints, v1.0.0 to v1.3.0, on the same benchmark spectra.
Every model was run with the same settings and scored with the same code.

## Performance metrics

The tables report **peptide recall**: the fraction of all spectra whose predicted peptide matches the
labelled peptide. No confidence filter is applied, so every spectrum counts. A prediction matches when it
has as many residues as the label and every residue matches. Residues are compared by mass, within
20 ppm. Isoleucine (I) and leucine (L) have the same mass, so they count as the same residue.
[Peptide-level metrics](../reference/metrics.md#peptide-level-metrics) gives the exact definition.

The labels come from database search, so they are a good reference but not the truth. Some labels are
wrong, and some spectra fit more than one peptide (see
[Labels are a proxy, not ground truth](../reference/metrics.md#labels-are-a-proxy-not-ground-truth)).

One table also reports **recall at a false discovery rate (FDR)**. It keeps only the predictions above a
confidence threshold, set where 99% (1% FDR) or 95% (5% FDR) of the kept predictions are correct. It then
counts the correct predictions kept, as a fraction of all spectra. It measures how well a model's
confidence separates right predictions from wrong ones.

All models decode with beam search, five beams, without knapsack search.

## Benchmarks

Each table has seven columns:

- **v1.0.0, v1.1.0, v1.2.0 and v1.3.0** are the InstaNovo transformer checkpoints on their own. For
  v1.3.0 this is the default checkpoint, `instanovo-v1.3.0` (seed 102).
- **+ InstaNovo+** columns add refinement by InstaNovo+, the diffusion model. InstaNovo+ takes the
  transformer's prediction and revises it. In some cases the transformer's prediction is kept, for
  example when the revised peptide does not fit the precursor mass and the transformer's does. v1.1.0 and
  v1.2.0 are refined with InstaNovo+ v1.1.0. v1.3.0 is refined with InstaNovo+ v1.3.0 alpha, a preliminary
  checkpoint (see [Models](../reference/models.md#instanovo-diffusion-checkpoints)).

The best value in each row is in bold, compared to three decimals.

The chart shows peptide recall on the biological validation datasets, one colour per release and a paler
shade of it with InstaNovo+ refinement. Hatched bars mark the models that trained on many of a dataset's
peptides, with the share printed under the dataset's name (see [Training overlap](#training-overlap)).

![Peptide recall per biological validation dataset for InstaNovo v1.0.0 to v1.3.0, with and without InstaNovo+ refinement](../assets/performance_versions_light.svg#only-light)
![Peptide recall per biological validation dataset for InstaNovo v1.0.0 to v1.3.0, with and without InstaNovo+ refinement](../assets/performance_versions_dark.svg#only-dark)

### Biological validation datasets

Eight datasets from different kinds of experiment. No model trained on any of them as a dataset, but
v1.1.0 and v1.2.0 trained on many of their peptides (see [Training overlap](#training-overlap)).

| Dataset | v1.0.0 | v1.1.0 | v1.1.0 + InstaNovo+ | v1.2.0 | v1.2.0 + InstaNovo+ | v1.3.0 | v1.3.0 + InstaNovo+ alpha |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HeLa degradome | 0.738 | 0.825 | 0.832 | **0.872** | 0.867 | 0.836 | 0.836 |
| HeLa single-shot | 0.592 | 0.648 | 0.655 | **0.725** | 0.709 | 0.674 | 0.673 |
| Herceptin | 0.618 | 0.728 | 0.738 | 0.781 | 0.769 | **0.811** | **0.811** |
| Immunopeptidomics | 0.747 | 0.732 | 0.779 | **0.837** | 0.834 | 0.822 | 0.822 |
| _Candidatus_ "Scalindua brodae" | 0.721 | 0.754 | 0.769 | 0.766 | 0.775 | 0.776 | **0.779** |
| Snake venoms | 0.202 | 0.232 | 0.254 | 0.274 | 0.281 | 0.297 | **0.301** |
| Nanobodies | 0.476 | 0.493 | 0.510 | 0.519 | 0.530 | 0.543 | **0.547** |
| Wound fluids | 0.307 | 0.376 | 0.389 | **0.529** | 0.495 | 0.405 | 0.400 |

v1.2.0 scores highest on HeLa degradome, HeLa single-shot, immunopeptidomics and wound fluids. It trained
on 65–75% of the peptides in these four datasets, and v1.3.0 on none of them (see
[Training overlap](#training-overlap)). On the other four datasets v1.3.0 scores highest, with or without
refinement.

### Nine-species v2

The reprocessed nine-species benchmark that ProteoBench uses. It shares almost no peptides with any
model's training data (see [Nine-species v2](../reference/models.md#nine-species-v2)).
[Benchmarking on nine-species v2](../how-to/predicting.md#benchmarking-on-nine-species-v2) shows how to
run it yourself.

| Dataset | v1.0.0 | v1.1.0 | v1.1.0 + InstaNovo+ | v1.2.0 | v1.2.0 + InstaNovo+ | v1.3.0 | v1.3.0 + InstaNovo+ alpha |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| _B. subtilis_ | 0.646 | 0.710 | 0.729 | 0.737 | 0.746 | 0.749 | **0.751** |
| Clam bacteria | 0.483 | 0.519 | 0.548 | 0.560 | 0.574 | 0.580 | **0.586** |
| Honeybee | 0.580 | 0.624 | 0.642 | 0.660 | 0.667 | 0.673 | **0.676** |
| Human | 0.612 | 0.673 | 0.681 | **0.730** | 0.721 | 0.708 | 0.706 |
| _M. mazei_ | 0.670 | 0.708 | 0.729 | 0.739 | 0.747 | 0.749 | **0.751** |
| Mouse | 0.486 | 0.549 | 0.560 | **0.614** | 0.610 | 0.600 | 0.601 |
| Rice bean | 0.706 | 0.758 | 0.783 | 0.788 | 0.800 | 0.812 | **0.814** |
| Tomato | 0.734 | 0.760 | 0.775 | 0.777 | 0.784 | 0.791 | **0.793** |
| Yeast | 0.709 | 0.754 | 0.771 | 0.775 | 0.782 | 0.785 | **0.790** |

v1.3.0 with refinement scores highest on seven of the nine species. On human it is 2.2 points behind v1.2.0, and on
mouse 1.4 points behind. Neither model trained on these peptides, so these are real regressions, not an
effect of training overlap.

### Test sets

The test sets of the v1.3.0 [data splits](../reference/models.md#data-splits). They hold only the spectra
whose labels v1.2.0's 30 residues can spell, so every model can get them right: 523,569 spectra in all.

- **ProteomeTools (ACPT), CompOmics PRIDE, InstaNovo-P (phospho), Massive-KB and LCFM** are the test
  splits of the five training sources. LCFM is the broadest, least stringently filtered of the three
  labelled tiers of the foundation-model corpus (see
  [Confidence tiers](../reference/models.md#confidence-tiers-lcfm-mcfm-hcfm)).
- **Modified peptides** holds spectra of modified peptides.
- **Moved backbones** holds the spectra of modified peptides that were moved out of the training data, so
  that rare modifications can be evaluated.
- **Calibration standards** holds synthetic peptides that are spiked into many runs to calibrate retention
  time. They are not in the v1.3.0 training data.

| Dataset | v1.0.0 | v1.1.0 | v1.1.0 + InstaNovo+ | v1.2.0 | v1.2.0 + InstaNovo+ | v1.3.0 | v1.3.0 + InstaNovo+ alpha |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProteomeTools (ACPT) | 0.693 | 0.758 | 0.773 | 0.792 | 0.797 | 0.799 | **0.801** |
| CompOmics PRIDE | 0.785 | 0.835 | 0.845 | **0.876** | 0.873 | 0.863 | 0.865 |
| InstaNovo-P (phospho) | 0.576 | 0.618 | 0.658 | 0.665 | 0.685 | 0.698 | **0.705** |
| Massive-KB | 0.695 | 0.850 | 0.864 | **0.889** | **0.889** | 0.881 | 0.882 |
| LCFM | 0.500 | 0.556 | 0.565 | 0.616 | 0.606 | **0.738** | 0.734 |
| Modified peptides | 0.389 | 0.616 | 0.635 | 0.659 | 0.660 | **0.720** | 0.719 |
| Moved backbones | 0.661 | 0.726 | 0.735 | 0.791 | 0.778 | 0.789 | **0.792** |
| Calibration standards | 0.879 | 0.868 | 0.890 | 0.918 | **0.919** | 0.766 | 0.769 |
| All eight, pooled | 0.657 | 0.729 | 0.747 | 0.775 | 0.777 | 0.794 | **0.796** |

The pooled row counts every spectrum once, so the larger sets weigh more.

v1.3.0 gains most over v1.2.0 on LCFM (12 points), modified peptides (6 points) and phosphopeptides
(3 points). It is behind v1.2.0 on CompOmics PRIDE (1.3 points) and Massive-KB (0.8 points). Neither model
trained on these test peptides, so these gaps are real. On calibration standards v1.3.0 is 15 points
behind. v1.2.0 trained on most of these peptides, and v1.3.0 on none of them.

### Test spectra that no model trained on

v1.1.0 and v1.2.0 trained on the peptides of 75,759 of the 523,569 test spectra (14%). These spectra are in
LCFM (33,664), moved backbones (27,977), calibration standards (13,747) and modified peptides (371). v1.3.0
trained on none of the test peptides. v1.0.0's training sources are all among v1.1.0's.

The table below scores only the other 447,810 spectra, whose peptides none of these models trained on.
It is the fairest comparison of the releases on these test sets.

| Model | Peptide recall | Recall at 1% FDR | Recall at 5% FDR |
| --- | ---: | ---: | ---: |
| v1.0.0 | 0.660 | 0.101 | 0.397 |
| v1.1.0 | 0.736 | 0.192 | 0.584 |
| v1.1.0 + InstaNovo+ | 0.755 | 0.185 | 0.522 |
| v1.2.0 | 0.778 | **0.315** | 0.653 |
| v1.2.0 + InstaNovo+ | 0.782 | 0.295 | 0.577 |
| v1.3.0 | 0.799 | 0.274 | **0.677** |
| v1.3.0 + InstaNovo+ alpha | **0.801** | 0.275 | 0.651 |

On these spectra v1.3.0 recalls 2.1 points more peptides than v1.2.0. At 5% FDR it keeps 2.4 points more.
At 1% FDR it keeps 4.0 points fewer: at that strict threshold its confidence separates right from wrong
predictions less well than v1.2.0's. With refinement, the FDR columns rank predictions by the transformer's
confidence in the reported peptide.

Only 699 spectra of moved backbones and 1,523 of calibration standards are in this subset. That is too few
to compare the models on those two sets alone.

### LCFM by fragmentation type

Each LCFM test spectrum records how its precursor was fragmented: CID, ETD or HCD. The LCFM search labels HCD
spectra as either HCD or HCID, and 9,635 spectra have no label. The other test sets are almost all HCD.

![LCFM peptide recall per fragmentation type for InstaNovo v1.0.0 to v1.3.0](../assets/performance_fragmentation_light.svg#only-light)
![LCFM peptide recall per fragmentation type for InstaNovo v1.0.0 to v1.3.0](../assets/performance_fragmentation_dark.svg#only-dark)

v1.3.0 is the first release trained on LCFM. Most of its lead over v1.2.0 on this set comes from CID and ETD
spectra, which the earlier releases rarely sequence. On CID spectra v1.3.0 recalls 0.589 of the peptides and
v1.2.0 0.085. On ETD spectra it is 0.788 against 0.212, but there are only 283 of them. On HCD spectra v1.3.0
leads by 3 points (labelled HCD) and 13 points (labelled HCID).

v1.1.0 and v1.2.0 trained on the peptides of 33,664 of the 86,481 LCFM spectra. Leaving those out gives the
same picture. On the other 52,817 spectra v1.3.0 recalls 0.590 of the CID peptides against v1.2.0's 0.082,
0.772 of the ETD peptides against 0.186, and 0.731 of all peptides against 0.589.

### Modified peptides by modification

The chart breaks the modified-peptides test set down by modification. On the left are the 2,806 spectra whose
peptides every release can spell, so all seven models are compared. A spectrum counts towards every
modification its peptide carries. On the right are modifications that only v1.3.0 has residues for, scored
with the default settings on the full modified-peptides test set of 19,928 spectra, where v1.3.0 recalls 0.578
of the peptides.

![Peptide recall per modification on the modified-peptides test set for InstaNovo v1.0.0 to v1.3.0, and for modifications only v1.3.0 can predict](../assets/performance_modifications_light.svg#only-light)
![Peptide recall per modification on the modified-peptides test set for InstaNovo v1.0.0 to v1.3.0, and for modifications only v1.3.0 can predict](../assets/performance_modifications_dark.svg#only-dark)

v1.3.0 recalls more of every modification the older releases can predict. It gains most on phosphorylated
tyrosine (0.713 against v1.2.0's 0.514), oxidised methionine (0.696 against 0.577) and N-terminal acetylation
(0.692 against 0.591). Of the new modifications, it recalls 0.69 of the TMT-labelled peptides, 0.71 of the
TMTpro-labelled ones, 0.71 of those with a diGly remnant and 0.63 of the succinylated ones. Heavy SILAC labels
are the hardest, at 0.48.

### Recall per residue

The chart shows how often v1.3.0 predicts each residue correctly, against how many training spectra carry it.
It scores the default checkpoint with five beams on every test spectrum whose label v1.3.0 can spell: 558,391
spectra. No residue is suppressed here, so the residues of the default
[suppression list](../reference/modifications.md#suppressed-residues) are scored too, drawn in orange.

![Recall of each residue against the number of training spectra that carry it, for InstaNovo v1.3.0](../assets/performance_residues_light.svg#only-light)
![Recall of each residue against the number of training spectra that carry it, for InstaNovo v1.3.0](../assets/performance_residues_dark.svg#only-dark)

Residues with more training data are recalled more often: the rank correlation over modified residues is 0.74.
The labelling reagents TMT, TMTpro, iTRAQ and SILAC are recalled at 0.89 to 0.95. The largest misses are not
about the amount of data. Deamidation adds 0.984 Da, almost the mass difference between two isotopes, and v1.3.0
recalls 0.12 of deamidated glutamines and 0.49 of deamidated asparagines. Unmodified cysteine (0.43) and
di- and trimethylated lysine (0.32 each) are also well below the trend. Trimethylation and acetylation of
lysine differ by 0.036 Da.

## Training overlap

The training data of v1.1.0 and v1.2.0 was split without regard to these benchmarks. It holds many
peptides of four of the biological datasets. The v1.3.0 training data holds none of them.

| Dataset | Peptides | Also in the v1.1.0 and v1.2.0 training data |
| --- | ---: | ---: |
| HeLa single-shot | 15,515 | 11,689 (75.3%) |
| Immunopeptidomics | 426 | 314 (73.7%) |
| HeLa degradome | 40,224 | 26,363 (65.5%) |
| Wound fluids | 2,264 | 1,471 (65.0%) |
| Herceptin | 125 | 33 (26.4%) |
| Each of the other three biological datasets | | 1.3% or less |
| Nine-species v2, all nine species | 133,232 | 1 |

These four datasets are where v1.2.0 scores higher than v1.3.0 on the biological data. On them v1.2.0
partly recognises peptides it was trained on. Its lead there does not show that it sequences new peptides
better. The calibration standards are the same case among the test sets.

On data that neither model trained on, v1.2.0 is still ahead on four sets: nine-species human and mouse,
CompOmics PRIDE and Massive-KB.

[Models](../reference/models.md#110-and-120-the-training-corpus-overlaps-the-test-sets) gives the overlap
for every benchmark set, and
[`benchmark_overlap_v1.2.0_v1.3.0.csv`](../assets/benchmark_overlap_v1.2.0_v1.3.0.csv) has the counts.

## Refinement with InstaNovo+

InstaNovo+ refinement raises the recall of v1.1.0 on every set, by up to 4.7 points on
immunopeptidomics. For v1.2.0 it raises recall on seven of the nine species and lowers it on five of the
eight biological datasets. For v1.3.0 it changes recall by less than one point on every set.

## Sequence identity

Peptide recall compares residues by mass. A residue with the same mass as the labelled one therefore
counts as correct, for example deamidated N in place of D. The
[sequence identity](../reference/metrics.md#sequence-identity) metric is stricter. A residue counts only
when it is the labelled residue with the labelled modification. I and L still count as one residue.

The tables below report peptide recall under that rule, so each value is at most the peptide recall
above. The largest drops are on moved backbones and modified peptides. There, many predictions have the
right residue masses but not the labelled residue or modification. v1.2.0 trained on the peptides of most
moved-backbone spectra. v1.3.0 trained on none of them.

??? note "Peptide recall by sequence identity, I and L as one"

    **Biological validation datasets**

    | Dataset | v1.0.0 | v1.1.0 | v1.1.0 + InstaNovo+ | v1.2.0 | v1.2.0 + InstaNovo+ | v1.3.0 | v1.3.0 + InstaNovo+ alpha |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | HeLa degradome | 0.737 | 0.822 | 0.828 | **0.870** | 0.863 | 0.834 | 0.836 |
    | HeLa single-shot | 0.592 | 0.647 | 0.653 | **0.723** | 0.707 | 0.673 | 0.673 |
    | Herceptin | 0.617 | 0.725 | 0.736 | 0.781 | 0.767 | **0.811** | 0.802 |
    | Immunopeptidomics | 0.747 | 0.725 | 0.776 | **0.836** | 0.831 | 0.822 | 0.822 |
    | _Candidatus_ "Scalindua brodae" | 0.719 | 0.746 | 0.762 | 0.758 | 0.767 | 0.775 | **0.779** |
    | Snake venoms | 0.202 | 0.230 | 0.251 | 0.272 | 0.278 | 0.296 | **0.299** |
    | Nanobodies | 0.473 | 0.486 | 0.505 | 0.513 | 0.526 | 0.541 | **0.545** |
    | Wound fluids | 0.306 | 0.375 | 0.385 | **0.528** | 0.492 | 0.403 | 0.399 |

    **Nine-species v2**

    | Dataset | v1.0.0 | v1.1.0 | v1.1.0 + InstaNovo+ | v1.2.0 | v1.2.0 + InstaNovo+ | v1.3.0 | v1.3.0 + InstaNovo+ alpha |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | _B. subtilis_ | 0.623 | 0.690 | 0.712 | 0.715 | 0.728 | 0.733 | **0.737** |
    | Clam bacteria | 0.463 | 0.502 | 0.531 | 0.538 | 0.555 | 0.565 | **0.572** |
    | Honeybee | 0.575 | 0.617 | 0.636 | 0.651 | 0.660 | 0.667 | **0.671** |
    | Human | 0.597 | 0.663 | 0.670 | **0.721** | 0.710 | 0.699 | 0.696 |
    | _M. mazei_ | 0.638 | 0.678 | 0.700 | 0.707 | 0.717 | 0.723 | **0.725** |
    | Mouse | 0.469 | 0.535 | 0.546 | **0.602** | 0.596 | 0.587 | 0.587 |
    | Rice bean | 0.674 | 0.729 | 0.756 | 0.759 | 0.773 | 0.788 | **0.790** |
    | Tomato | 0.708 | 0.736 | 0.755 | 0.754 | 0.764 | 0.774 | **0.776** |
    | Yeast | 0.694 | 0.737 | 0.761 | 0.758 | 0.772 | 0.777 | **0.783** |

    **Test sets**

    | Dataset | v1.0.0 | v1.1.0 | v1.1.0 + InstaNovo+ | v1.2.0 | v1.2.0 + InstaNovo+ | v1.3.0 | v1.3.0 + InstaNovo+ alpha |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | ProteomeTools (ACPT) | 0.693 | 0.758 | 0.773 | 0.792 | 0.797 | 0.799 | **0.801** |
    | CompOmics PRIDE | 0.764 | 0.819 | 0.826 | **0.863** | 0.855 | 0.844 | 0.843 |
    | InstaNovo-P (phospho) | 0.576 | 0.618 | 0.658 | 0.665 | 0.685 | 0.698 | **0.705** |
    | Massive-KB | 0.621 | 0.805 | 0.819 | **0.852** | 0.844 | 0.838 | 0.832 |
    | LCFM | 0.499 | 0.553 | 0.561 | 0.614 | 0.602 | **0.737** | 0.734 |
    | Modified peptides | 0.292 | 0.560 | 0.576 | 0.610 | 0.599 | **0.658** | 0.645 |
    | Moved backbones | 0.494 | 0.609 | 0.658 | **0.734** | 0.712 | 0.627 | 0.628 |
    | Calibration standards | 0.879 | 0.868 | 0.890 | 0.918 | **0.919** | 0.766 | 0.769 |
