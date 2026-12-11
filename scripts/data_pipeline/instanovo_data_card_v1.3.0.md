---
pretty_name: InstaNovo data
license:
- cc0-1.0
- cc-by-4.0
- other
tags:
- proteomics
- mass-spectrometry
- de-novo-peptide-sequencing
- tandem-mass-spectra
size_categories:
- 100M<n<1B
configs:
- config_name: default
  data_files:
  - split: train
    path: train/*.parquet
- config_name: validation
  data_files:
  - split: validation
    path: validation/*.parquet
- config_name: test
  data_files:
  - split: test
    path: test/*.parquet
- config_name: uncleaned
  data_files:
  - split: train
    path:
    - train/*.parquet
    - excluded/*.parquet
- config_name: peptide_registry
  data_files:
  - split: train
    path: peptide_registry.parquet
---

# InstaNovo data

The labelled tandem mass spectra each [InstaNovo](https://github.com/instadeepai/InstaNovo) release was trained,
validated and tested on, and the peptide registry that keeps test peptides out of training. Each release has a tag, and
this revision is InstaNovo v$release.

| Folder | Rows | What it holds |
|---|---:|---|
| `train/` | $train_rows | the spectra v$release trained on |
| `excluded/` | $excluded_rows | the spectra the cleaning removed from the training corpus, with the rules that removed each one |
| `validation/` | $validation_rows | the validation sets, one file per set |
| `test/` | $test_rows | the test sets, one file per set |
| `peptide_registry.parquet` | $registry_peptides peptides | each peptide's split, and the releases that trained on it |

`train/` and `excluded/` together are the training corpus before cleaning, $corpus_rows spectra. No spectrum is in both.

## Loading

Pass the release tag as `revision`, so your code keeps reading the same files after later releases.

```python
from datasets import load_dataset

REPO, RELEASE = "InstaDeepAI/InstaNovo-data", "instanovo-v$release"
train = load_dataset(REPO, split="train", revision=RELEASE, streaming=True)
validation = load_dataset(REPO, "validation", split="validation", revision=RELEASE)
test = load_dataset(REPO, "test", split="test", revision=RELEASE)
helaqc = test.filter(lambda row: row["set"] == "bio_helaqc")
```

The training split is about 280 GB. With `streaming=True`, `load_dataset` reads its rows as you iterate instead of
downloading it first. Leave `streaming=True` out only to download all of it.

Each config has one split, and `default` holds `train` alone. `load_dataset(REPO, split="test")` fails with an unknown
split error. Use the `test` config instead, as above, which doesn't download the training split.

| Config | Split | Reads |
|---|---|---|
| `default` | `train` | `train/` |
| `validation` | `validation` | `validation/` |
| `test` | `test` | `test/` |
| `uncleaned` | `train` | `train/` and `excluded/`, the corpus before cleaning |
| `peptide_registry` | `train` | `peptide_registry.parquet` |

To train InstaNovo on these files, see the InstaNovo documentation's training guide. The validation and test files can
also be read one at a time, for example `test/bio_helaqc.parquet`.

## Releases

Each InstaNovo release has a tag, and `main` holds the latest release. A released tag is never moved: a correction gets
a new tag. Pin a tag, or the commit it points to, to read the same files later.

| Tag | Commit | InstaNovo release |
|---|---|---|
| `instanovo-v1.3.0` | `c0f12a4305fed80c3052a76a5c47e35ef6f40091` | 1.3.0, December 2026 |

InstaNovo 1.3.0 reads this commit itself: `dataset/v1.3.0.yaml` pins the peptide registry to it, and
`make download_v1.3.0_data` downloads the training and validation sets from it.

## Columns

Every file except the registry has the same 36 columns. The first 30 are the training corpus's columns. They include the
peak lists (`mz_array`, `intensity_array`), the precursor (`precursor_mz`, `precursor_charge`), the label (`sequence`, in
ProForma-style notation with UNIMOD modifications) and the run (`experiment_name`). Some columns are empty for some
sources, for example `usi` is only filled for LCFM rows. `retention_time` is in seconds. ProteomeTools, MassIVE-KB and
the biological sets recorded minutes, which the build converted. It is empty for `pride` and `phospho`.

The last six columns are:

| Column | Type | Meaning |
|---|---|---|
| `scan_number` | int64 | the spectrum's scan number, empty where the spectrum has none |
| `source` | string | where the spectrum comes from: `acpt`, `pride`, `phospho`, `massivekb`, `lcfm`, `biological` or `ninespecies_v2` |
| `set` | string | the evaluation set, for example `bio_helaqc`. Empty in `train/` and `excluded/` |
| `removed_by` | list of strings | the cleaning rules that removed the spectrum. Empty outside `excluded/` |
| `corpus_file` | string | the training corpus file the spectrum came from, for example `train_123.parquet`. Empty for spectra that didn't come from the corpus |
| `row` | int64 | the spectrum's 0-based row in `corpus_file` |

- **`scan` and `scan_number`.** `scan` is the spectrum's native ID where the source records one, for example
  `controllerType=0 controllerNumber=1 scan=37624`, and the scan number as text otherwise. `scan_number` is read from
  it: the ID itself if it is a number, else the number after `scan=`. The phosphorylation spectra record no scan, so
  both are empty for them.
- **`corpus_file` and `row`** name each spectrum by its place in the 422 shuffled corpus files v$release was built from,
  so lists that name corpus rows by file and row still find their spectra here. Part `train/part-123.parquet` and
  `excluded/part-123.parquet` hold the rows of `train_123.parquet`, in their order.

### Sources

| `source` | Data |
|---|---|
| `acpt` | ProteomeTools synthetic peptides, all charges |
| `pride` | the CompOmics reanalysis of PRIDE projects |
| `phospho` | phosphoproteomics data, as used for InstaNovo-P |
| `massivekb` | MassIVE-KB |
| `lcfm` | LCFM, the broadest labelled tier of the InstaNovo-FM corpus |
| `biological` | the InstaNovo paper's eight biological benchmark sets |
| `ninespecies_v2` | nine-species v2 balanced, as in ProteoBench's de novo module |

### Why a spectrum was removed

`excluded/` holds every spectrum of the training corpus that v$release didn't train on. `removed_by` lists every rule that
removed it, so the cleaning can be undone rule by rule, for example to train with more than 100 spectra per precursor.

| `removed_by` | Spectra it removed |
|---|---|
| `spike_in_other_label` | spectra of spiked-in standards that carry another peptide's label |
| `outside_synthetic_pool` | ProteomeTools labels outside the run's synthetic peptide pool |
| `maxquant_other_peptide` | ProteomeTools labels where ProteomeTools' own search identified another peptide |
| `several_labels` | spectra that carry more than one label |
| `precursor_mass` | precursors that miss the label's mass by more than their run's tolerance |
| `compomics_precursor_over_1000ppm` | PRIDE reanalysis precursors more than 1000 ppm off the label's mass |
| `compomics_precursor_mass` | PRIDE reanalysis precursors outside their run's tolerance, up to 1000 ppm off |
| `isobaric_artefact` | labels with one of ten isobaric modifications that only a search artefact produces |
| `single_search_token` | labels with modifications that only the CompOmics PRIDE reanalysis produces |
| `deamidation_spelling` | labels with a deamidation spelling the row's organism doesn't have |
| `calibration_standard` | spectra of calibration standards, which moved to the test set `calibration` |
| `similar_to_eval` | spectra at least 0.95 similar to a validation or test spectrum |
| `moved_to_eval` | spectra whose peptide moved to validation or test, so each modification has evaluation peptides |
| `repeated_spectrum` | spectra an evaluation set keeps, and further copies of one spectrum within training |
| `duplicate` | extra copies of a spectrum that several sources hold under one label |
| `cap_100` | spectra over the cap of 100 per precursor, after the rules above |

## Evaluation sets

| `set` | Split | What it is |
|---|---|---|
| `acpt`, `phospho`, `pride`, `massivekb`, `lcfm` | validation, test | a sample of each source's held-out spectra |
| `modifications` | validation, test | spectra sampled evenly across the modifications v$release predicts |
| `moved` | test | spectra whose peptides moved from training to test, so each modification has test peptides |
| `calibration` | test | calibration standards: PROCAL, iRT and other retention-time and QC peptides |
| `bio_gluc`, `bio_helaqc`, `bio_herceptin`, `bio_immuno`, `bio_sbrodae`, `bio_snakevenoms`, `bio_tplantibodies`, `bio_woundfluids` | test | the InstaNovo paper's biological benchmark sets |
| `9spv2_bacillus`, `9spv2_clambacteria`, `9spv2_honeybee`, `9spv2_human`, `9spv2_mmazei`, `9spv2_mouse`, `9spv2_ricebean`, `9spv2_tomato`, `9spv2_yeast` | test | nine-species v2 balanced, one set per species |

Report results per set. The test `modifications` set is drawn from the other v$release test sets, so its spectra are also
in them, and a score over the whole test split counts them twice. The validation sets don't overlap.

## Peptide registry

`peptide_registry.parquet` assigns every peptide to `train`, `validation` or `test`. A peptide is keyed without its
modifications and with every `I` written as `L`. A peptide in `validation` or `test` stays out of the training data of
every release from v1.3.0 on, and the registry only grows: a held-out peptide is never moved back to `train`.

| Column | Meaning |
|---|---|
| `peptide` | the peptide without modifications, with every `I` written as `L` |
| `split` | `train`, `validation` or `test` |
| `training_releases` | the InstaNovo releases whose training data holds the peptide, oldest first, for example `["1.1.0", "1.2.0", "1.3.0"]` |

At v$release it holds $registry_peptides peptides: $registry_train `train`, $registry_validation `validation` and
$registry_test `test`. Releases before v1.3.0 weren't split by the registry, so they trained on some of its validation and
test peptides. `training_releases` shows which, so their scores on those peptides can be read fairly.

## Benchmark predictions

`benchmarks/nine_species_v2_predictions.parquet` holds predictions for the 779,879 spectra of nine-species v2 balanced,
the `9spv2_*` test sets. Each row is one spectrum. Every model decoded with ten beams: v1.2.0 with InstaNovo 1.2.2, and
v1.3.0 and the three-seed v1.3.0 ensemble with InstaNovo 1.3.0. The file belongs to no `load_dataset` configuration,
so read it directly, for example with
`pl.read_parquet("hf://datasets/InstaDeepAI/InstaNovo-data@instanovo-v$release/benchmarks/nine_species_v2_predictions.parquet")`.

| Column | Meaning |
|---|---|
| `label` | the peptide the database search assigned |
| `v1.2.0`, `v1.3.0`, `v1.3.0 ensemble` | each model's prediction |
| `v1.2.0 log probability`, `v1.3.0 log probability`, `v1.3.0 ensemble log probability` | the log probability of each prediction |
| `v1.3.0 ensemble agreement` | how many of the three seeds predicted the ensemble's peptide, 1 to 3 |

## Licences

The files combine several public datasets, each under its own terms:

- ProteomeTools, the CompOmics PRIDE reanalysis, the phosphorylation data and LCFM come from PRIDE submissions, under the
  [EMBL-EBI terms of use](https://www.ebi.ac.uk/about/terms-of-use/).
- MassIVE-KB is under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), MassIVE's default for submitted
  datasets.
- Nine-species v2 balanced is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The biological sets' labels, and the spectra of `bio_gluc`, `bio_helaqc`, `bio_sbrodae` and `bio_tplantibodies`, are in
  [PXD044934](https://www.ebi.ac.uk/pride/archive/projects/PXD044934) under CC0. The `bio_snakevenoms` spectra
  ([PXD036161](https://www.ebi.ac.uk/pride/archive/projects/PXD036161)) are CC0. The `bio_woundfluids` spectra
  (PXD025748, Panorama Public) and the `bio_herceptin` spectra
  ([figshare](https://doi.org/10.6084/m9.figshare.21394143)) are CC BY 4.0. The `bio_immuno` spectra
  ([PXD006939](https://www.ebi.ac.uk/pride/archive/projects/PXD006939)) fall under the EMBL-EBI terms of use.

## Citation

If you use these data, please cite InstaNovo and the sources you use.

```bibtex
@article{eloff_kalogeropoulos_2025_instanovo,
  title   = {InstaNovo enables diffusion-powered de novo peptide sequencing in large-scale proteomics experiments},
  author  = {Eloff, Kevin and Kalogeropoulos, Konstantinos and Mabona, Amandla and Morell, Oliver and Catzel, Rachel and
             Rivera-de-Torre, Esperanza and Berg Jespersen, Jakob and Williams, Wesley and van Beljouw, Sam P. B. and
             Skwark, Marcin J. and Laustsen, Andreas Hougaard and Brouns, Stan J. J. and Ljungars, Anne and
             Schoof, Erwin M. and Van Goey, Jeroen and auf dem Keller, Ulrich and Beguir, Karim and
             Lopez Carranza, Nicolas and Jenkins, Timothy P.},
  journal = {Nature Machine Intelligence},
  year    = {2025},
  doi     = {10.1038/s42256-025-01019-5}
}
```

- ProteomeTools: Zolg et al., Nature Methods 2017, [10.1038/nmeth.4153](https://doi.org/10.1038/nmeth.4153).
- MassIVE-KB: Wang et al., Cell Systems 2018, [10.1016/j.cels.2018.08.004](https://doi.org/10.1016/j.cels.2018.08.004).
- The phosphorylation data: InstaNovo-P, Nature Communications 2026,
  [10.1038/s41467-026-75138-x](https://doi.org/10.1038/s41467-026-75138-x).
- LCFM: the InstaNovo-FM preprint, [10.64898/2026.09.03.747733](https://doi.org/10.64898/2026.09.03.747733).
- Nine-species v2: Wen and Noble, Scientific Data 2024,
  [10.1038/s41597-024-04068-4](https://doi.org/10.1038/s41597-024-04068-4).
- The CompOmics PRIDE reanalysis: the publications of the PRIDE projects you use.
- The biological sets: InstaNovo 2025 for all eight, and for `bio_immuno` Chong et al., Molecular & Cellular Proteomics
  2018, [10.1074/mcp.TIR117.000383](https://doi.org/10.1074/mcp.TIR117.000383), for `bio_snakevenoms` Nguyen et al.,
  GigaScience 2022, [10.1093/gigascience/giac121](https://doi.org/10.1093/gigascience/giac121), for `bio_woundfluids`
  Mikosiński et al., Acta Dermato-Venereologica 2022, [10.2340/actadv.v102.325](https://doi.org/10.2340/actadv.v102.325),
  and for `bio_herceptin` Beslic et al., Briefings in Bioinformatics 2023,
  [10.1093/bib/bbac542](https://doi.org/10.1093/bib/bbac542), with its data on figshare,
  [10.6084/m9.figshare.21394143.v1](https://doi.org/10.6084/m9.figshare.21394143.v1).
