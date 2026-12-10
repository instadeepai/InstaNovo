# Residue matching tolerance

Amino-acid precision and recall count a predicted residue as correct when its mass is
within a tolerance of the true residue's mass. The tolerance changes the scores. You can
set it, and this page gives the default.

## The defaults

| | per residue | cumulative |
| --- | --- | --- |
| **Current default** | 20 ppm | 0.5 Da |
| Before InstaNovo v1.3.0 | 0.1 Da | 0.5 Da |

Casanovo and casanovoutils use 0.1 Da and 0.5 Da, the previous default. See
[Comparing with Casanovo](metrics.md#comparing-with-casanovo).

The two thresholds do different jobs, so each has its own unit.

- The **per-residue** threshold decides if a residue is correct. It is relative.
- The **cumulative** threshold doesn't decide if a residue is correct. It keeps the two
  sequences aligned while they are compared residue by residue. It is absolute.

## Why the per-residue threshold is relative

A fixed window wide enough for heavy residues is too wide for light ones. At 0.1 Da it
accepts swaps between residues with different masses:

| swap | mass difference | at 0.1 Da | at 20 ppm |
| --- | ---: | --- | --- |
| K → Q | 0.0364 Da (284 ppm) | counted correct | counted wrong |
| F → M(ox) | 0.0330 Da (224 ppm) | counted correct | counted wrong |
| I → L | 0 Da (0 ppm) | counted correct | counted correct |

A lysine predicted where the peptide has a glutamine is a wrong residue. High-resolution
fragment spectra tell the two apart. A 20 ppm window rejects both swaps. It still accepts
residues with the same mass, such as I and L, which no tolerance can separate.

We measured this on all 779,879 spectra of the ProteoBench de novo benchmark, with the
predictions of InstaNovo v1.2.2 (beam search, 10 beams) published on
[Zenodo](https://doi.org/10.5281/zenodo.23291085). The only residues that 0.1 Da accepts and
20 ppm rejects are these swaps: 1,016 residues out of 12.2 million, as Q → K (490),
M(ox) → F (227), F → M(ox) (193) and K → Q (106). No other pair of residues falls between the
two windows.

## Why the cumulative threshold is absolute

The cumulative threshold keeps the two sequences aligned. When the running masses of the two
sequences differ by more than the threshold, the comparison skips ahead in one sequence
until they line up again.

A relative cumulative threshold is very strict at the start of a peptide, where the running
mass is small. A single early swap then breaks the alignment, and the residues after it are
not compared until the running mass has grown. Those residues are counted as wrong, even
when they are right.

On the same benchmark, a relative cumulative threshold (50 ppm) rejects no extra wrong
residue. It loses 13,145 residues that are right but never compared. That is 13 times more
than the 1,016 residues the per-residue threshold rejects.

| per residue | cumulative | AA precision | peptides matched exactly |
| --- | --- | ---: | ---: |
| 0.1 Da | 0.5 Da | 86.05% | 72.80% |
| 20 ppm | 50 ppm | 85.94% | 72.78% |
| **20 ppm** | **0.5 Da** | **86.05%** | **72.78%** |

The default rejects exactly the 1,016 wrong residues, and counts every other residue as
before.

## Two worked examples

Both are InstaNovo v1.2.2 predictions on the
[ProteoBench de novo DDA-HCD benchmark](https://proteobench.cubimed.rub.de/denovo_DDA_HCD)
(nine species, balanced), from the same
[Zenodo record](https://doi.org/10.5281/zenodo.23291085). Spectrum 752 is `FVELTK/2`
(*Methanosarcina mazei*), predicted with greedy search. Spectrum 105258 is
`SITDYGSPEEFLSQVN[UNIMOD:7]YLLGK/3` (*Vigna mungo*), predicted with greedy search and
refined with InstaNovo+. Under the previous default both were scored as a perfect match.

**An oxidised methionine predicted as a phenylalanine.** True peptide `FVELTK`, prediction
`M[UNIMOD:35]VELTK`. The first residue is off by 224 ppm.

| per residue | cumulative | residues counted correct | peptide match |
| --- | --- | ---: | --- |
| **20 ppm** | **0.5 Da (default)** | 5 of 6 | no |
| 0.1 Da | 0.5 Da | 6 of 6 | **yes** |
| 20 ppm | 50 ppm | 1 of 6 | no |

The default rejects the one wrong residue and keeps the other five. The last row shows what
a relative cumulative threshold costs. The 0.033 Da error at the first residue is far above
50 ppm of the small running mass at that point. So the sequences are not treated as aligned
again until the last residue, and four correct residues are never compared.

**Two substitutions the default treats differently.** True peptide
`SITDYGSPEEFLSQVN[UNIMOD:7]YLLGK`, prediction `SITDYGSPEEFLSKVDYLLGK`.

| substitution | mass difference | at 20 ppm |
| --- | ---: | --- |
| Q → K | 284 ppm | wrong |
| N[UNIMOD:7] → D | 0 ppm | correct |

A deamidated asparagine has the same mass as an aspartate, so it counts as correct.

| per residue | residues counted correct | peptide match |
| --- | ---: | --- |
| 20 ppm (default) | 20 of 21 | no |
| 0.1 Da | 21 of 21 | **yes** |

## Using other tolerances

The thresholds and their units are settings. For example, to score with the previous
default, 0.1 Da per residue:

```bash
instanovo predict \
    data_path=... \
    residue_ind_mass_units=da \
    residue_ind_mass_threshold=0.1
```

For training and validation, the same keys are under `model`:

```bash
instanovo train \
    model.residue_ind_mass_units=da \
    model.residue_ind_mass_threshold=0.1
```

Scores from different settings are not comparable. When you report amino-acid precision or
recall, say which setting produced it.

## The settings

| key | default | meaning |
| --- | --- | --- |
| `residue_ind_mass_threshold` | `20` | tolerance on a single residue |
| `residue_ind_mass_units` | `ppm` | units of the above: `ppm` or `da` |
| `residue_cum_mass_threshold` | `0.5` | tolerance on the running mass, which keeps the two sequences aligned |
| `residue_cum_mass_units` | `da` | units of the above: `ppm` or `da` |

In `ppm`, the difference is taken relative to the predicted residue's mass.
