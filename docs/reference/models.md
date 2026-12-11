# Models

This page documents the pretrained checkpoints: their version history, architecture, training data,
and how they were trained. For an overview of the two models (the **InstaNovo** transformer and the
**InstaNovo+** diffusion model) and how to run them, see the [quick overview](../tutorials/getting_started.md) and
the [prediction guide](../how-to/predicting.md).

The v1.3.0 checkpoints are trained on public proteomics data from five sources:

- [ProteomeTools](https://www.proteometools.org/): spectra measured for large numbers of synthetic
  peptides,
- [CompOmics PRIDE](https://huggingface.co/datasets/InstaDeepAI/CompOmics_PRIDE): datasets from
  [PRIDE](https://www.ebi.ac.uk/pride/) (the PRoteomics IDEntifications database at EMBL-EBI), analysed,
  processed and provided for training by the [CompOmics](https://www.compomics.com/) research group at
  Ghent University,
- [InstaNovo-P](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-P): a phosphorylation dataset,
  also provided by CompOmics,
- [Massive-KB](https://massive.ucsd.edu/ProteoSAFe/static/massive.jsp): a community spectral library
  hosted by the MassIVE repository at UCSD, and
- [LCFM](https://huggingface.co/datasets/InstaDeepAI/InstaNovo): the peptide-spectrum
  matches of 82 PRIDE projects that we reprocessed uniformly for the InstaNovo foundation model,
  described in the [InstaNovo-FM preprint](https://www.biorxiv.org/content/10.64898/2026.09.03.747733v2)
  (see [Confidence tiers](#confidence-tiers-lcfm-mcfm-hcfm)).

The training data composition of older checkpoints is given under [Training data](#training-data).

The pretrained checkpoints of the InstaNovo transformer and of InstaNovo+ are registered in
[`instanovo/models.json`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/models.json),
under the `transformer` and `diffusion` keys respectively, and are downloaded automatically on first
use. **For new work, use the latest transformer checkpoint, [`instanovo-v1.3.0-seed102.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.3.0/instanovo-v1.3.0-seed102.ckpt),
optionally paired with the latest InstaNovo+ checkpoint, [`instanovoplus-v1.3.0-alpha.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.3.0/instanovoplus-v1.3.0-alpha.ckpt).**
v1.3.0 was trained three times with the same recipe, with seeds 101, 102 and 103. We picked seed 102 as the default,
`instanovo-v1.3.0`, because it performed best on the validation data. It is also available as
`instanovo-v1.3.0-seed102`. The other two are published as `instanovo-v1.3.0-seed101` and `instanovo-v1.3.0-seed103`.
For a higher recall, predict with all three as an [ensemble](../how-to/predicting.md#ensemble-of-checkpoints). On our
eight test sets it recalls 0.806 of the peptides with five beams, against 0.794 for seed 102 alone. At 1% FDR it keeps
0.297 of the peptides, against 0.266. Decoding takes about three times as long, and all three checkpoints are held in
memory.

The headline change in 1.3.0 is the residue vocabulary. It has 100 residues, up from 30: 64 modified residues and 15
N-terminal modifications, up from 7 and 3. Together they cover 49 different UNIMOD modifications, up from 7. See
[Supported residues and modifications](#supported-residues-and-modifications) for what that covers and
which entries are suppressed at inference.

## Version history

### InstaNovo (transformer) checkpoints

| Version | Checkpoint | Training steps (epoch) | What changed |
| --- | --- | --- | --- |
| 1.0.0 | [`instanovo-v1.0.0.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.0.0/instanovo_extended.ckpt) (released as `instanovo_extended.ckpt`) | 800,000 (3) | Trained on ~34M spectra: ProteomeTools (AC-PT), the additional PRIDE dataset and the additional phosphorylation dataset. Cysteine was mis-represented as unmodified for most of the training data. Used the legacy `(+57.02)`-style modification notation. |
| 1.1.0 | [`instanovo-v1.1.0.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.1.0/instanovo-v1.1.0.ckpt) | 1,600,000 (3) | Corrected cysteine carbamidomethylation, added Massive-KB v1 to the training data, for ~59M training spectra, switched to UNIMOD ProForma notation (old checkpoints are converted automatically on load), removed the `(+25.98)` N-terminal modification. |
| 1.2.0 | [`instanovo-v1.2.0.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.2.0/instanovo-v1.2.0.ckpt) | 2,399,999 (10) | **Same architecture, training data (~59M spectra) and modification vocabulary as 1.1.0**, trained for more steps, on two GPUs at 128 spectra each, so 256 per step and about 10 passes over the data (the checkpoint's own epoch counter reads 5, an estimate that assumes 128 spectra per step). The 1.2.0 *release* also added multi-GPU training/prediction (switched from PyTorch Lightning to Accelerate), >10× faster beam search and knapsack beam search, and a leaner checkpoint format (training/optimizer state is no longer embedded, so the file is ~3× smaller). |
| 1.3.0 | [`instanovo-v1.3.0-seed102.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.3.0/instanovo-v1.3.0-seed102.ckpt) (the default), [`instanovo-v1.3.0-seed101.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.3.0/instanovo-v1.3.0-seed101.ckpt), [`instanovo-v1.3.0-seed103.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.3.0/instanovo-v1.3.0-seed103.ckpt) | 2,500,000 (3) | **Three runs of the same recipe**, with seeds 101, 102 and 103. Seed 102 is the default, and the three predict as an [ensemble](../how-to/predicting.md#ensemble-of-checkpoints). **Larger residue vocabulary** ([`residues/v1.3.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/residues/v1.3.0.yaml), 100 residues), covering many more modified residues and N-terminal groups. **New training data: 101.5M cleaned spectra of 4.35M peptides, up from ~59M spectra.** The corpus adds the LCFM tier and re-splits the four older sources so that no peptide of an evaluation set is in training, and a cleaning step leaves out wrong labels, copies of a spectrum, training spectra like an evaluation spectrum and more than 100 spectra per precursor (see [Training data](#training-data)). New validation and test sets, cleaned the same way. Same architecture as 1.1.0/1.2.0 apart from the wider output head and residue embedding. Some entries are [suppressed at inference](#suppressed-residues). The 1.3.0 *release* also decodes from a key/value cache, with any checkpoint, and beam search stops working on spectra whose beams have all finished. On one RTX 5060 Ti it decodes 2.4× as fast as 1.2.2 greedily and 18× as fast with five beams (see [Decoding speed](../how-to/predicting.md#decoding-speed)). |

### InstaNovo+ (diffusion) checkpoints

InstaNovo+ is the diffusion model. It can refine the transformer's predictions, and it can also
[predict peptides on its own](../how-to/predicting.md#running-only-instanovo-diffusion), directly from the
spectra. It is a separate (~175M parameter) model trained on the same data as the transformer, and runs a 20-step
diffusion process at inference.

#### Distillation from 200 to 20 steps

InstaNovo+ is trained in two stages. The first stage trains the model on a 200-step noise schedule. The
second stage, the distillation, continues training from those weights on a 20-step schedule, configured
by
[`instanovo/configs/instanovoplus_distill.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/instanovoplus_distill.yaml):

1. The 200-step checkpoint is loaded. Its noise-schedule buffers are discarded and replaced by a
   20-step cosine schedule (`model.time_steps: 20`), the network weights are kept.
2. Training continues with the same denoising objective and the same training data, for about five
   epochs, at a learning rate of 5e-5 with 10,000 warm-up steps and cosine decay.

There is no separate teacher model: the 200-step model is the starting point, not a target that the
20-step model imitates. On the 20-step schedule each reverse pass has to remove ten times as much noise
as on the 200-step one, and the second stage trains the network to do that.

The reason for distilling is inference cost. Sampling runs one reverse pass per step of the schedule, so
the 20-step model costs about a tenth as much to sample from. The released InstaNovo+ checkpoints are
distilled, except 1.1.0-alpha.

| Version | Checkpoint | Training steps (epoch) | Notes |
| --- | --- | --- | --- |
| 1.1.0-alpha | [`instanovoplus-v1.1.0-alpha.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.1.0/instanovoplus-v1.1.0-alpha.ckpt) | N/A | Preliminary diffusion checkpoint released alongside `instanovo-v1.1.0` in the 1.1.0 release. Unlike the later checkpoints it uses the **200-step** noise schedule it was trained with, it was never distilled to 20 steps. On its own it therefore samples all 200 steps. Refinement always starts at step 15, which on a 200-step schedule adds far less noise to the transformer prediction than on a 20-step one. |
| 1.1.0 | [`instanovoplus-v1.1.0.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.1.3/instanovoplus-v1.1.0.ckpt) | 556,259 (4) | Updated, non-preliminary checkpoint (released in 1.1.3). |
| 1.3.0-alpha | [`instanovoplus-v1.3.0-alpha.ckpt`](https://github.com/instadeepai/InstaNovo/releases/download/1.3.0/instanovoplus-v1.3.0-alpha.ckpt) | 1,575,000 + 250,000 at batch 512 | Preliminary checkpoint released alongside `instanovo-v1.3.0`. Trained on the same cleaned data and 100-residue vocabulary as the 1.3.0 transformer, on four H100s at 128 spectra per GPU. The 200-step stage ran 1,575,000 steps (806M spectra), its last 150,000 with the learning rate decaying to zero. Distillation to 20 steps stopped at step 250,000 of 600,000 (128M spectra), so unlike 1.1.0-alpha it samples 20 steps. Alone on the nine-species benchmark it recalls 0.714 of the peptides, as `instanovoplus-v1.1.0` does, and 0.481 against 0.421 with I and L told apart. Its distillation is being finished, and the last checkpoint is planned as `instanovoplus-v1.3.0`. |

## Architecture

All released InstaNovo (transformer) checkpoints share the same architecture (~94.8M parameters). The
only difference in 1.3.0 is the size of the residue embedding and output head, which scale with the
vocabulary:

| Parameter | Value |
| --- | --- |
| `dim_model` | 768 |
| `n_head` | 16 |
| `dim_feedforward` | 1024 |
| `encoder_layers` / `decoder_layers` | 9 / 9 |
| `dropout` | 0.1 |
| `n_peaks` | 200 |
| `min_mz` / `max_mz` | 50.0 / 2500.0 |
| `min_intensity` | 0.01 |
| `max_charge` | 10 |
| `precursor_tolerance_ppm` | 50 |
| `max_length` | 40 |

These defaults live in
[`instanovo/configs/model/instanovo_base.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/model/instanovo_base.yaml).

## Training data

No dataset weighting or sampling is applied, so every spectrum in a checkpoint's corpus is seen
equally often. Training spectra per source:

| Source | 1.0.0 | 1.1.0 and 1.2.0 | 1.3.0 assembled | 1.3.0 after cleaning |
| --- | ---: | ---: | ---: | ---: |
| ProteomeTools (AC-PT) | 25,039,577 | 25,039,577 | 24,510,338 | 4,407,554 |
| Additional PRIDE (CompOmics) | 6,992,871 | 6,992,871 | 5,400,310 | 3,021,551 |
| Phosphorylation | 1,893,826 | 1,893,826 | 1,687,651 | 1,153,834 |
| Massive-KB v1 | — | 25,417,147 | 20,127,472 | 13,819,505 |
| LCFM | — | — | 117,230,014 | 79,124,885 |
| **Total** | **33,926,274** | **59,343,421** | **168,955,785** | **101,527,329** |

- The counts are the spectra in each corpus's training split, before the data loader drops rows it
  can't use, such as spectra whose peptide contains a residue outside the vocabulary.
- **1.0.0** used the same AC-PT, PRIDE and phosphorylation train splits as 1.1.0 and 1.2.0, without
  Massive-KB. Its 31-entry vocabulary excluded 657,386 PRIDE spectra, so it trained on 33,268,888,
  which matches the 259,914 optimiser steps per epoch at batch size 128 that its checkpoint records.
- **1.3.0** re-split the four older sources so that no peptide of an evaluation set is in training (see
  [Data splits](#data-splits)), which is why their assembled counts are lower than for 1.1.0 and 1.2.0. LCFM is
  the new source. The 1.3.0 checkpoint trains on the 101,527,329 spectra the cleaning keeps, 4,348,180 peptides
  (see [Cleaning the 1.3.0 training data](#cleaning-the-130-training-data)).

The sources in detail:

- [ProteomeTools (AC-PT)](https://www.proteometools.org/): parts
  [I (PXD004732)](https://www.ebi.ac.uk/pride/archive/projects/PXD004732),
  [II (PXD010595)](https://www.ebi.ac.uk/pride/archive/projects/PXD010595) and
  [III (PXD021013)](https://www.ebi.ac.uk/pride/archive/projects/PXD021013), referred to as the
  all-confidence ProteomeTools dataset (AC-PT) in our paper.
- [CompOmics PRIDE](https://huggingface.co/datasets/InstaDeepAI/CompOmics_PRIDE): 18 PRIDE projects
  with more modifications:
  [PXD000666](https://www.ebi.ac.uk/pride/archive/projects/PXD000666), [PXD000867](https://www.ebi.ac.uk/pride/archive/projects/PXD000867),
  [PXD001839](https://www.ebi.ac.uk/pride/archive/projects/PXD001839), [PXD003155](https://www.ebi.ac.uk/pride/archive/projects/PXD003155),
  [PXD004364](https://www.ebi.ac.uk/pride/archive/projects/PXD004364), [PXD004612](https://www.ebi.ac.uk/pride/archive/projects/PXD004612),
  [PXD005230](https://www.ebi.ac.uk/pride/archive/projects/PXD005230), [PXD006692](https://www.ebi.ac.uk/pride/archive/projects/PXD006692),
  [PXD011360](https://www.ebi.ac.uk/pride/archive/projects/PXD011360), [PXD011536](https://www.ebi.ac.uk/pride/archive/projects/PXD011536),
  [PXD013543](https://www.ebi.ac.uk/pride/archive/projects/PXD013543), [PXD015928](https://www.ebi.ac.uk/pride/archive/projects/PXD015928),
  [PXD016793](https://www.ebi.ac.uk/pride/archive/projects/PXD016793), [PXD017671](https://www.ebi.ac.uk/pride/archive/projects/PXD017671),
  [PXD019431](https://www.ebi.ac.uk/pride/archive/projects/PXD019431), [PXD019852](https://www.ebi.ac.uk/pride/archive/projects/PXD019852),
  [PXD026910](https://www.ebi.ac.uk/pride/archive/projects/PXD026910), [PXD027772](https://www.ebi.ac.uk/pride/archive/projects/PXD027772).
- [InstaNovo-P](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-P): the phosphorylation dataset,
  also used in the [InstaNovo-P publication](https://www.biorxiv.org/content/10.1101/2025.05.14.654049v1).
- [Massive-KB v1](https://massive.ucsd.edu/ProteoSAFe/static/massive.jsp).
- LCFM: see [Confidence tiers](#confidence-tiers-lcfm-mcfm-hcfm) below.

The corpora are configured in
[`instanovo/configs/dataset/v1.3.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/dataset/v1.3.0.yaml),
which the training configs select by default, and
[`dataset/v1.2.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/dataset/v1.2.0.yaml)
(`dataset=v1.2.0`) for 1.1.0 and 1.2.0. Those configs, and the split folders they point to, name the sources `acpt` (ProteomeTools),
`pride` (CompOmics PRIDE), `phospho` (InstaNovo-P), `massivekb` (Massive-KB) and `lcfm` (LCFM).

### Cleaning the 1.3.0 training data

The five sources' training splits hold 168,955,785 spectra. Before 1.3.0 trains on them, a build leaves out the rows
below, from pinned inputs and with a record of how each list was made (`scripts/data_pipeline/`). The training files
themselves don't change: training reads one list of the rows it leaves out, `exclude_rows_path` in
[`dataset/v1.3.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/dataset/v1.3.0.yaml).

| Step | What it leaves out | Rows it adds | Rows left |
| --- | --- | ---: | ---: |
| Label checks | spectra whose label is likely wrong (below) | 6,418,707 | 162,537,078 |
| Deduplication | the extra copies of a spectrum that several sources hold under one label | 19,675,704 | 142,861,374 |
| Moved backbones | training spectra of the modified peptides moved to validation and test, so that rare modifications can be evaluated | 532,301 | 142,329,073 |
| Similar to an evaluation spectrum | training spectra at least 0.95 similar (cosine) to a spectrum of the new evaluation sets | 522 | 142,328,551 |
| Repeated spectra | training spectra that an evaluation set also holds, and copies of a spectrum within training under different labels | 1,806 | 142,326,745 |
| Cap per precursor | the spectra of a precursor (peptidoform and charge) beyond 100, spread across runs | 40,799,416 | 101,527,329 |

Each step counts only the rows no earlier step left out. The label checks already include the first similarity
search, so most of the training spectra similar to an evaluation spectrum, about 0.5M, leave there.

The label checks leave out a spectrum when:

| Check | Spectra |
| --- | ---: |
| it is a calibration standard (PROCAL, iRT and other JPT retention-time and QC peptides), which goes to a test set of its own | 2,425,122 |
| its ProteomeTools label is outside the run's pool of synthetic peptides | 1,578,915 |
| its precursor misses the label's mass by more than its run's cut, CompOmics PRIDE reanalysis by its own cuts | 1,632,430 |
| it carries more than one label | 658,876 |
| it is at least 0.95 similar (cosine) to an evaluation spectrum, in the first similarity search | 102,867 |
| its ProteomeTools label differs from the peptide ProteomeTools' own search found on the same scan | 377,219 |
| it is a spiked-in standard carrying another peptide's label | 101,310 |
| its label has a token only the CompOmics PRIDE reanalysis produces | 34,541 |
| its label has one of ten isobaric tokens that only a search artefact produces | 22,202 |
| its deamidation spelling doesn't fit the organism | 3,233 |

A spectrum can fail several checks, so the column adds up to more than the 6.4M the step leaves out.

Per source, the cleaning keeps 18% of ProteomeTools, 56% of CompOmics PRIDE, 68% of the phosphorylation data, 69% of
Massive-KB and 67% of LCFM. The cap removes the most rows, 40.8M: a precursor measured many times keeps 100 of its
spectra, taken across as many runs as possible.

The evaluation sets are cleaned the same way:

- **Validation:** six groups of about 20,000 spectra, one per source and `modifications`, spread evenly over every
  modification token of the residue set. A group keeps no row with a label error, a calibration standard, a copy
  of another row, or a training copy, and is refilled to 20,000 from the rest of its source's validation split.
- **Test:** each source's test split without the rows that fail the same checks, or whose label misses the
  precursor by more than 20 ppm at every isotope from 0 to 2. Two test sets are new: `test_moved`, the spectra of
  the backbones moved to test (36,231), and `test_calibration`, the calibration standards (15,270).
- The cleaning takes 20% of CompOmics PRIDE's test rows, most of them by the 20 ppm rule: its labels come from older
  searches on less accurate instruments. It takes 0.1–4% of the other sources' test rows.

### Confidence tiers (LCFM, MCFM, HCFM)

LCFM, MCFM and HCFM come from a separate corpus, built for the InstaNovo foundation model and described
in the [InstaNovo-FM preprint](https://www.biorxiv.org/content/10.64898/2026.09.03.747733v2): 82 PRIDE
projects whose raw files were reprocessed with one uniform database-search pipeline (FragPipe). The
three tiers are nested: the same peptide-spectrum matches, cut at progressively stricter confidence
thresholds.

| Tier | Selection | Relative size |
| --- | --- | --- |
| **LCFM** — low confidence | every spectrum with a peptide-spectrum match at run-specific 1% FDR | all matches in that corpus |
| **MCFM** — medium confidence | PSMs above the 90th percentile of a composite confidence score | top ~10% of scored PSMs |
| **HCFM** — high confidence | PSMs above the 98th percentile of the same score | top ~2% of scored PSMs |

The composite score is the mean of three or four percentile-ranked search-engine quantities: inverted
expectation value, search-engine probability, hyperscore, and — where the search reports it — the margin
between the hyperscore and that of the runner-up match. Because hyperscore and similar discrimination
metrics grow with peptide length, each quantity is ranked *within equal-length peptide groups* before
averaging, so the thresholds do not favour long peptides. The score is computed by
[`with_composite_score`](https://github.com/instadeepai/InstaNovo-FM/blob/9d9088f60d7621ccf5357c979a71983657a608ae/scripts/splitting/create_subsets.py#L101-L133)
in InstaNovo-FM's `scripts/splitting/create_subsets.py`, and the
[90th and 98th percentile cutoffs](https://github.com/instadeepai/InstaNovo-FM/blob/9d9088f60d7621ccf5357c979a71983657a608ae/scripts/splitting/create_subsets.py#L254-L259)
are taken over all PSMs of the corpus at once, not per project. PSMs carrying a glycosylation annotation with
no matching UNIMOD accession are excluded from scoring, and are therefore absent from MCFM and HCFM.

"Low confidence" thus means *least stringently filtered*, not unreliable: every spectrum in LCFM is
already a 1% FDR match, and MCFM and HCFM are re-rankings of that same set rather than better data.
Splits are peptide-centric — 80/10/10, with peptide identity normalised by stripping modifications and
mapping isoleucine to leucine — so a peptide seen in training cannot reappear in validation.

**1.3.0 uses the LCFM tier.** Two things consequently changed between 1.2.0 and 1.3.0, and the
spectrum count reflects both: the corpus gained that tier, and the wider residue vocabulary keeps rows
that were previously discarded — any spectrum whose peptide contains a residue outside the vocabulary
is dropped before training, so the larger vocabulary brings previously-unusable modified
peptides in. The corpus change is by far the larger term. The [cleaning](#cleaning-the-130-training-data) then
takes the 1.3.0 corpus from 169.0M to the 101.5M spectra 1.3.0 trains on.

### Data splits

Each dataset is split into training, validation and test sets by peptide: modifications are stripped
and isoleucine (I) is mapped to leucine (L), and every spectrum of that peptide goes to the same split.

The split of every peptide in the 1.3.0 data is published as the
[peptide registry](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-data/blob/instanovo-v1.3.0/peptide_registry.parquet)
on Hugging Face (`peptide_registry.parquet` in `InstaDeepAI/InstaNovo-data`, tag `instanovo-v1.3.0`), next to the
[published training, validation and test data](../how-to/training.md#training-v130-from-the-public-data). It is one
parquet file with three columns:

| Column | Meaning |
| --- | --- |
| `peptide` | the normalised peptide, as `instanovo.utils.peptide_registry.registry_key` computes it |
| `split` | `train`, `validation` or `test` |
| `training_releases` | the InstaNovo releases that trained on the peptide, oldest first, for example `["1.1.0", "1.2.0", "1.3.0"]`. Empty when no release did |

The registry holds 5,613,974 peptides: 4,492,099 `train`, 476,124 `validation` and 645,751 `test`.

1.3.0 trains on exactly the 4,348,180 `train` peptides whose `training_releases` include `1.3.0`. It doesn't train on
the other 143,919: 58,185 that earlier releases trained on, and 85,734 that no release has trained on yet. They stay
`train`, so no later release tests on them.
Releases before 1.3.0 weren't split with the registry, so some `validation` and `test` peptides list them in
`training_releases`. The [nine-species v2](#nine-species-v2) section below shows how to look peptides up.

For training, the `train` splits of the datasets are shuffled together into one corpus: four datasets
for 1.1.0 and 1.2.0, and five for 1.3.0, which adds LCFM.

#### 1.3.0: no overlap between training and evaluation

Every set that 1.3.0 uses is compared with every other below, counting the peptides each pair shares.
The sets fall into three blocks:

- the five training sources, as 1.3.0 trains on them after the cleaning,
- the six validation groups of `dataset/v1.3.0.yaml`,
- the published test sets: each source's test set and the `modifications` one (the spectra 1.3.0's test results are
  reported on), `test_moved`, `test_calibration` and the eight held-out biological benchmark sets.

Nine-species v2 is left out of the figure. It is an external benchmark, and the [Nine-species v2](#nine-species-v2)
section compares it with the training data.

Nine-species v1 appears as the published data holds it. Its nine PRIDE projects are in LCFM, which re-searched their
raw files, so each species (`9sp_<species>`) has a row in the test block: 3,598 peptides in all. Their 29,539 training
and 30 validation peptides are in the CSV but left out of the figure: the nine sets share almost nothing with each
other, so their rows there would be mostly empty.

A blank cell means the two sets share no peptide.

![Peptide overlap between the 1.3.0 training, validation and test sets](../assets/dataset_split_peptide_overlap_v1.3.0.png)

- **Training shares no peptide with validation or test.** None of the 4,348,180 peptides 1.3.0 trains on
  appears in a validation set (35,415 peptides) or a test set (116,253), and no validation set shares a
  peptide with a test set. This holds for each training source on its own. Checked against the release
  registry, every training peptide is `train`, every validation peptide `validation` and every test and
  biological benchmark peptide `test`. Of the peptides of ProteoBench's nine-species v2 set, which 1.3.0 is
  benchmarked on, 23 are `train` (see [Nine-species v2](#nine-species-v2)) and 10 `validation`. The rest are
  `test`, among them 316 that no corpus held, which the release registry added
  ([`registry_agreement_v1.3.0.csv`](../assets/registry_agreement_v1.3.0.csv)).
- **How that was achieved.** While the corpus was assembled, sequences that also occur in an evaluation
  set were removed from the four older sources: 13,514 from ProteomeTools, 6,126 from InstaNovo-P,
  78,791 from CompOmics PRIDE and 106,647 from Massive-KB (1.8–13.9% of each). LCFM needed no removals. The
  [cleaning](#cleaning-the-130-training-data) then also left out training spectra like an evaluation spectrum,
  and spectra an evaluation set holds too.
- **The training rows overlap each other.** The sources share peptides (LCFM and Massive-KB share
  476,656, LCFM and ProteomeTools 263,222), so the five rows add up to more than the 4,348,180 peptides
  1.3.0 trains on.
- **Sets within the validation or test block overlap too.** That is not leakage, but it means results
  on those sets are not independent evidence: `gluc` and `helaqc` share 7,514 peptides, and `gluc` shares
  15,060 with LCFM's test set.

The counts behind the figure are in
[`dataset_split_peptide_overlap_v1.3.0.csv`](../assets/dataset_split_peptide_overlap_v1.3.0.csv).

#### 1.1.0 and 1.2.0: the training corpus overlaps the test sets

The 1.1.0 and 1.2.0 checkpoints were trained on a corpus assembled without that removal. Of its
1,761,651 peptides, **44,694 are in the 17 benchmark sets** (15% of their 298,503 peptides), and the 1.3.0
registry puts 9,188 of them in `validation` and 50,555 in `test`. The overlap is concentrated in the human and mouse sets, so 1.1.0 and 1.2.0
results on those partly score peptides the model was trained on:

| Test set | Peptides | Also in the 1.1.0/1.2.0 corpus |
| --- | --- | --- |
| biological `helaqc` | 15,515 | 11,689 (75.3%) |
| biological `immuno` | 426 | 314 (73.7%) |
| biological `gluc` | 40,224 | 26,363 (65.5%) |
| biological `woundfluids` | 2,264 | 1,471 (65.0%) |
| nine-species v1 human | 24,526 | 11,051 (45.1%) |
| biological `herceptin` | 125 | 33 (26.4%) |
| nine-species v1 mouse | 8,599 | 2,236 (26.0%) |
| each of the other ten | | 3.0% or less |

None of these test sets shares a peptide with the 1.3.0 training data
([`benchmark_overlap_v1.2.0_v1.3.0.csv`](../assets/benchmark_overlap_v1.2.0_v1.3.0.csv)).

The overlap comes from the source datasets: each was split on its own, without regard to the test sets.
The same matrix for the four source datasets' own splits shows it:

![Peptide overlap between the splits of the 1.1.0 and 1.2.0 source datasets](../assets/dataset_split_peptide_overlap_v1.2.0.png)

There is also some overlap between the splits of different source datasets, for example 456 peptides
between PRIDE `valid` and Massive-KB `test`, and 1,817 between Phospho `valid` and Massive-KB `test`.

#### Nine-species v2

The reprocessed nine-species set that ProteoBench uses (the balanced build: 779,879 spectra, 133,232
peptides) shares **1 peptide** with the 1.1.0/1.2.0 corpus and **23** with the cleaned 1.3.0 training data
(1 human, 13 yeast and 9 *M. mazei* peptides), so ProteoBench results for either version are not inflated by
training data. Nine-species v1
should no longer be used: besides the overlap above, its leave-one-species-out folds share peptides
between species.

The [peptide registry](#data-splits) makes the nine-species v2 number reproducible from public data, the
snippet below finds the same 23 peptides in `train`:

<!-- skip: next "downloads the peptide registry from Hugging Face and the ground truth from ProteoBench" -->
```python
import polars as pl
from huggingface_hub import hf_hub_download

from instanovo.utils.peptide_registry import registry_key

registry = pl.read_parquet(
    hf_hub_download("InstaDeepAI/InstaNovo-data", "peptide_registry.parquet", repo_type="dataset", revision="instanovo-v1.3.0")
)
truth = pl.read_csv(
    "https://proteobench.cubimed.rub.de/datasets/module_data/De_Novo_module_ground_truth.csv.gz",
    columns=["peptidoform", "collection"],
)
peptides = truth.select(
    registry_key(pl.col("peptidoform").str.replace(r"/\d+$", "")).alias("peptide"), "collection"
).unique()
labelled = peptides.join(registry, on="peptide", how="left")
print(labelled.unique("peptide").group_by("split").len())  # "train": 23 peptides in the registry's train split
```

Per-set counts are in [`registry_agreement_v1.3.0.csv`](../assets/registry_agreement_v1.3.0.csv) and
[`benchmark_overlap_v1.2.0_v1.3.0.csv`](../assets/benchmark_overlap_v1.2.0_v1.3.0.csv), with JSON
versions alongside. The figures are made with `scripts/check_data_splits.py` and
`scripts/plot_data_split_overlap.py`, which read the training data. That data is
[published on Hugging Face](../how-to/training.md#training-v130-from-the-public-data).

## Supported residues and modifications

Which residues a checkpoint can predict is set by the residue vocabulary it was trained on. The two
vocabularies behind the released checkpoints are:

| Vocabulary | Used by |
| --- | --- |
| [`residues/v1.2.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/residues/v1.2.0.yaml) | 1.1.0, 1.2.0 |
| [`residues/v1.3.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/residues/v1.3.0.yaml) | 1.3.0 |

See [Supported Modifications](modifications.md) for the table of mass deltas and UNIMOD IDs.

**1.1.0 and 1.2.0** support 10 modified-residue entries: methionine oxidation, cysteine
carbamidomethylation, asparagine/glutamine deamidation, serine/threonine/tyrosine phosphorylation, and
N-terminal acetylation, carbamylation, and ammonia loss.

**1.3.0** uses `v1.3.0.yaml`, which adds many more modified residues and N-terminal groups. Its amino
acids include selenocysteine (`U`) alongside the standard 20.

### Suppressed residues

Not every entry in the 1.3.0 vocabulary is usable in practice. Some of them occur so rarely in the
training corpus that the model never learned to predict them reliably — measured test recall is below
0.10 — so a prediction containing one is far more likely to be a mistake than a genuine detection.
Those are therefore *suppressed* at inference: their predicted log-probability is set to `-inf`, via
the `suppressed_residues` field in the inference config, so they can never appear in output. This
applies to greedy, beam, and knapsack beam search alike.

Suppression is a config-level
choice rather than a property of the checkpoint, so removing an entry from `suppressed_residues` makes
the model able to predict it again — at the cost of the unreliable predictions the suppression exists to
avoid.

See [Suppressed Residues](modifications.md#suppressed-residues) for how the list is chosen. The default
list is
[`low_recall.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/inference/suppression/low_recall.yaml).

## Reproducing training

For the mechanics of launching a training run (CLI, configs, data preparation), see the
[training](../how-to/training.md) and [using custom datasets](../how-to/using_custom_datasets.md)
guides. The released checkpoints were trained with the following setup:

| Setting | 1.1.0 | 1.2.0 | 1.3.0 |
| --- | --- | --- | --- |
| Hardware | NVIDIA H100, one per run | NVIDIA H100, two per run | NVIDIA H100, two per run |
| Wall-clock time | ~5 days | ~5 days | ~3 days |
| Batch size | 128 | 256 (128 per GPU) | 128 (64 per GPU) |
| Training steps | 1.6M | 2.4M | 2.5M |
| Learning rate | 5e-5 | 5e-5 | 5e-5, 100,000 warm-up steps, cosine decay |
| Residue vocabulary | `residues/v1.2.0.yaml` | `residues/v1.2.0.yaml` | `residues/v1.3.0.yaml` |
| Training data | 59M spectra | 59M spectra | 101.5M cleaned spectra ([`dataset/v1.3.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/dataset/v1.3.0.yaml)) |
| Dataset weighting / sampling | None | None | None |

For 1.3.0, three runs with seeds 101, 102 and 103 train on the same data, and all three are published. Seed 102 does
best on validation, so it ships as `instanovo-v1.3.0`, the default model. Seeds 101 and 103 ship as
`instanovo-v1.3.0-seed101` and `instanovo-v1.3.0-seed103`, so the three can predict as an
[ensemble](../how-to/predicting.md#ensemble-of-checkpoints). Each run also keeps a checkpoint every 100,000 steps and a moving average of its weights (decay 0.9999). On
validation, the moving average and the averages of the last checkpoints score within 0.0007 peptide recall of the
final weights, so each seed ships its final weights.

## Acknowledgements

Big thanks to Pathmanaban Ramasamy, Tine Claeys, and Lennart Martens of the
[CompOmics](https://www.compomics.com/) research group for providing us with additional
phosphorylation training data.
