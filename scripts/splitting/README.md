# Splitting labelled data with the peptide registry

`peptide_registry.parquet` in the [`InstaDeepAI/InstaNovo-data`](https://huggingface.co/datasets/InstaDeepAI/InstaNovo-data)
dataset repo assigns every peptide in InstaNovo's training corpus to `train`, `validation` or `test`. Each peptide
is stored under its registry key: residues without modifications, with I written as L
(`instanovo.utils.peptide_registry.registry_key`). Every spectrum of a peptide goes to that peptide's split,
so no peptide is in more than one split.

### Backbones that are one molecule

Some different backbones are one molecule, and a label can show it:

- **Deamidation.** Deamidated N has exactly D's mass and fragments, and deamidated Q has E's. A label such as
  `VN[UNIMOD:7]GTLLDGTQVLK` links its backbone `VNGTLLDGTQVLK` to `VDGTLLDGTQVLK`.
- **Pyro-glutamate.** Pyro-glu from an N-terminal Q and from an N-terminal E is the same residue, so a label starting
  with `Q[UNIMOD:28]` or `E[UNIMOD:27]` links the backbones starting with Q and with E.

The script puts backbones that labels link, directly or through others, in one split. Where they already sit in
different splits, the evaluation side wins: `test` if any of them is in `test`, else `validation`. It logs how many
peptides moved, from which split to which. A new peptide linked to a registered one takes that one's split.

Unmodified N and Q link nothing. A backbone with N and one with D, both unmodified, are different molecules, often
homologues, and stay where the split put them. The key itself doesn't change: training's check is unaffected.
Links come from the labels of the data the script reads, so a full rebuild of the registry reads the whole corpus.
`--mode split-only` doesn't apply links, it splits with the registry as it is.

Training checks its training peptides against one pinned revision of the registry: `dataset.peptide_registry`
in the dataset config. That pin is the only place the revision is recorded. The build that splits the corpus sets
it, so look it up there rather than copying it elsewhere.

- A training peptide in a `validation` or `test` split stops training.
- A training peptide missing from the registry means the registry predates the data. That is a warning by
  default, and stops training with `dataset.peptide_registry_unregistered: error` (or the environment variable
  `INSTANOVO_PEPTIDE_REGISTRY_UNREGISTERED=error`).

## Adding training data

1. **Assign the new peptides a split and write the split data.** Existing peptides keep their split, new ones
   are shared out to bring each split towards 80/10/10:

   ```bash
   python scripts/splitting/split_labelled_data.py split \
     --input-dir /path/to/new_data --output-dir /path/to/new_data_splits \
     --registry-revision <commit>
   ```

   Start from the revision the dataset config pins (`dataset.peptide_registry`), or from `main` if the registry
   has moved on since.
   The updated registry is written to `--output-dir`. `--mode update-splits` writes only the registry,
   `--mode split-only` splits with the registry as it is, and fails on a peptide it doesn't know.
   `batch dir1 dir2 …` processes several directories in one pass. The script refuses an `--output-dir` that
   already holds `train_*`, `test_*` or `valid_*` files from an earlier run.

2. **Publish the registry.** Rerun with `--mode update-splits --upload-registry-to-hf` and a token that can
   write to the `InstaDeepAI` organisation in `INSTANOVO_HF_TOKEN`. The script uploads only
   `peptide_registry.parquet`, prints the new commit, and fails if the upload does:

   ```text
   peptide_registry: hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet
   ```

3. **Check it.** `check_registry_agreement.py` labels the peptides of each training, validation and test set
   with a registry revision and reports any that disagree with the split they're used as:

   ```bash
   python scripts/splitting/check_registry_agreement.py \
     --registry hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet \
     --set 'train=train=/path/to/corpus/train_*.parquet' \
     --set 'acpt=validation=/path/to/acpt_valid.parquet' \
     --set 'helaqc=benchmark=/path/to/dataset-helaqc-*.parquet'
   ```

4. **Pin it.** New training data is a new dataset version: add `instanovo/configs/dataset/v<next>.yaml` with the
   new `train_path` and that line, in the same PR, so the data and the registry it was split with change
   together. The earlier versions stay as the record of what each release trained on.

The script fetches the registry with `hf_hub_download` for that one file. The dataset repo also holds the
~1 TB corpus, so never use `snapshot_download` on it.

## Calibration standards

Studies spike synthetic standards, such as the 40 PROCAL retention-time peptides that ProteomeTools added to every
pool, into each run. They are not biology, and in a data source built from such studies a handful of them can make
up a fifth of the spectra. So they are held out of training and validation, and evaluated as a test group of their
own:

- the registry labels them `test`, like any other held-out peptide,
- training leaves their rows out through the removal list, so the trainer's registry check finds no test peptide in
  the training data,
- the validation sets are written without them,
- their spectra from every set, at most 100 per precursor, form the calibration test group.

`calibration_peptides.txt` lists them, each with the standard it belongs to: PROCAL, the Biognosys iRT peptides, and
the other JPT retention-time and quality-control peptides of ProteomeTools' `RT_QC.fasta`. Only synthetic,
non-natural standards belong there: a sequence that also occurs in a protein would take real identifications out of
the data. `count_frequent_peptides.py` finds candidates: a standard is in nearly every run of a source, so its share
of runs gives it away.

`calibration_peptides.py` has a command for each step of the corpus build:

| Command | Writes |
|---|---|
| `label --registry <registry> --output-dir <dir>` | the registry with every listed peptide `test`, and the changes. `--upload` publishes it and prints the commit to pin, `--tag instanovo-v1.3.0 --move-tag` also moves that tag, which is only for a tag no release has pinned |
| `flag --output-dir <dir> <training files>` | the training rows labelled as a standard (`corpus_file`, the path as given, and `row`), a signal for the removal list |
| `test-group --cap 100 --output-dir <dir> <files of every set>` | the calibration test group, and the file and row each of its spectra came from |
| `drop --output-dir <dir> <files>` | copies of evaluation sets without the standards' spectra |

## Stratifying the evaluation splits by modification

With a random split by backbone, a modification carried by few backbones can end up with almost none in validation
and test, so its recall can't be measured. `stratify` moves training backbones to validation and test until each
holds a fixed share of every modification's backbones:

```bash
python scripts/splitting/split_labelled_data.py stratify "splits/*/train_*.parquet" "splits/*/valid_*.parquet" \
    "splits/*/test_*.parquet" --output-dir stratified --registry-revision <tag> --valid-share 0.05 --test-share 0.05
```

- Tokens are processed from the rarest to the most common, so a backbone moved for a rare modification also counts
  for the other modifications it carries.
- Tokens with fewer than `--min-backbones` (default 20) registered backbones are left alone.
- The backbones to move are chosen by a seeded hash, so the result doesn't depend on file order.
- Backbones only ever move out of train, except to keep backbones a label links together (deamidation, pyro-glu):
  a moved backbone takes its linked partners into the same split, and a linked pair split between validation and
  test ends up in test, as `split` places them. Those are listed with token `(linked)`.
- It writes the new registry, `moved_backbones.parquet` (backbone, the token that moved it, destination) and
  `stratify_report.csv` (backbones per split and token, before and after).

Moving a backbone out of train changes what earlier checkpoints count as held out: they trained on it. Publish
`moved_backbones.parquet` with the registry so comparisons with earlier releases can leave those backbones out. Then
re-split the data with the new registry (`--mode split-only`), so the moved backbones' spectra leave training.

## Checking a corpus against the registry

`check_registry_agreement.py` checks that the peptides of each set have the registry split they are used as. Each
`--set` is `NAME=EXPECTED=GLOB`, where `EXPECTED` is `train`, `validation`, `test`, or `benchmark` for a held-out
evaluation set, whose peptides may be in a held-out split or missing from the registry but must not be in
`train`:

```bash
python scripts/splitting/check_registry_agreement.py \
  --registry hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet \
  --set 'corpus=train=/path/to/corpus/train_*.parquet' \
  --set 'acpt=validation=/path/to/acpt_valid.parquet' \
  --set 'helaqc=benchmark=/path/to/dataset-helaqc-*.parquet' \
  --output-dir registry_agreement
```

Use the commit the dataset config pins in `dataset.peptide_registry`. The reports, `registry_agreement.json` and
`registry_agreement.csv`, give for every set the registry label of each unique peptide and the peptides that
disagree with `EXPECTED`. For evaluation sets they also give how many peptides each training corpus shares with
them (`shared_with_<prefix>:train`). The overlap tables in `docs/reference/models.md` are made this way.

### Before training: check every split

Training's own check sees only the peptides of the corpus it trains on. Split files that weren't built from the
registry, or that a later step filtered, aren't covered: a per-source training file can hold peptides the registry
puts in `test` that only assembling the training corpus removed. So before a training run that produces a release,
check the training corpus, the per-source split files, every validation subset, every test split and the
benchmarks against the pinned registry, one `--set` each.

The check exits with code 1 if any set disagrees with the registry, matches no files, or (for a held-out set)
shares a peptide with a `train` set.

### Example: how much of a public benchmark a release was trained on

The registry's `train` label holds exactly the training peptides of the release it was built for. So checking a
public benchmark against it measures the benchmark's overlap with training. For ProteoBench's nine-species v2
balanced set:

```bash
python scripts/splitting/proteobench_ground_truth_to_parquet.py \
  https://proteobench.cubimed.rub.de/datasets/module_data/De_Novo_module_ground_truth.csv.gz /tmp/ninespecies_v2
sets=(); for f in /tmp/ninespecies_v2/*.parquet; do sets+=(--set "9spv2_$(basename "$f" .parquet)=benchmark=$f"); done
python scripts/splitting/check_registry_agreement.py \
  --registry hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet \
  "${sets[@]}" --output-dir /tmp/ninespecies_v2_registry
```
