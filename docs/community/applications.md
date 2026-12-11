# Applications

These publications use InstaNovo or InstaNovo+ in their research, build on them, or evaluate them. The entries for
papers by InstaDeep and DTU, who develop InstaNovo, say so. All others are by independent groups. For tools that read
InstaNovo's predictions, see [Tools That Use InstaNovo](tools.md).

Have you used InstaNovo in a publication? Open an issue on [GitHub](https://github.com/instadeepai/InstaNovo/issues)
with a link to the paper and a sentence on how you used InstaNovo, and we'll add it here.

## Research using InstaNovo

### Comparative biology

- Jayamanna Mohottige et al.
  [Lactation-stage specific protein shifts in koala milk mirror the joey's growth needs](https://doi.org/10.1016/j.ijbiomac.2026.151640).
  _International Journal of Biological Macromolecules_ 358, 151640 (2026).

  Next to a ProteinPilot search and DIA-NN, InstaNovo+ sequenced peptides de novo from milk taken early, mid and late
  in lactation. Its high-confidence predictions joined the peptides whose functions were compared across the three
  stages.

- Jayamanna Mohottige et al.
  [Characterisation of pouch secretions from breeding Tasmanian devils](https://doi.org/10.1093/reprod/xaag024).
  _Reproduction_ (2026). Preprint on [bioRxiv](https://doi.org/10.64898/2025.11.30.691433).

  InstaNovo+ ran next to a database search to identify peptides in the pouch secretions of Tasmanian devils. Peptides
  seen in three or more samples went into the analysis of immune and antimicrobial proteins.

### Antibodies and vaccines

- Tang et al.
  [Multimodal mass spectrometry identifies a conserved protective epitope in _S. pyogenes_ Streptolysin O](https://doi.org/10.1021/acs.analchem.4c00596).
  _Analytical Chemistry_ (2024).

  InstaNovo, PointNovo and Casanovo proposed candidate peptides for a neutralising monoclonal antibody. The candidates
  were combined by their fragment-ion evidence into the antibody's full sequence, which then helped map a conserved
  protective epitope on Streptolysin O.

### Cancer immunopeptidomics

- Wu et al.
  [TIPs: a deep learning-guided proteogenomic framework to expand the landscape of transposable element-derived antigens with immunopeptidomics](https://doi.org/10.1186/s13059-026-04191-y).
  _Genome Biology_ (2026).

  InstaNovo, Casanovo and PepNet read HLA immunopeptidomes. Their sequence tags narrowed the search space of
  transposable elements, which led to recurrent tumour-specific antigens, some of them induced by epigenetic therapy.

## Methods built on InstaNovo

- Reverenna et al.
  [Generalizable direct protein sequencing with InstaNexus](https://doi.org/10.1016/j.mcpro.2026.101547).
  _Molecular & Cellular Proteomics_ (2026).

  By InstaDeep and DTU. InstaNexus assembles InstaNovo's peptide predictions into full protein sequences, such as
  antibodies, nanobodies and designed binders.

- Lauridsen et al.
  [InstaNovo-P: a de novo peptide sequencing model for phosphoproteomics](https://doi.org/10.1038/s41467-026-75138-x).
  _Nature Communications_ (2026).

  By InstaDeep and DTU. InstaNovo-P is InstaNovo fine-tuned on phosphoproteomics data, to sequence phosphorylated
  peptides.

- Mabona et al.
  [De novo peptide sequencing rescoring and FDR estimation with Winnow](https://doi.org/10.48550/arXiv.2509.24952).
  arXiv (2025).

  By InstaDeep and DTU. Winnow rescores InstaNovo's predictions and estimates their false discovery rate. Its general
  calibrator was trained on InstaNovo's output.

- Nieuwoudt et al.
  [Learning from tandem mass spectra at scale with a self-supervised foundation model for proteomics](https://doi.org/10.64898/2026.09.03.747733).
  bioRxiv (2026).

  By InstaDeep and DTU. InstaNovo-FM is a self-supervised spectrum encoder. For de novo sequencing it is fitted with
  InstaNovo's decoder.

## Methods applied to InstaNovo

These methods change how existing models decode or rescore, and were run on InstaNovo among others.

- Xiong et al.
  [Temperature scaling as a free lunch for _de novo_ peptide sequencing: further gains from training-free candidate rescoring](https://doi.org/10.64898/2026.11.23.768748).
  bioRxiv (2026).

  A higher decoding temperature and a fragment-based reranker, without retraining, raise the peptide recall of
  InstaNovo, Casanovo and ContraNovo on the nine-species benchmark.

- Lyu et al.
  [MemNovo: look back at the spectrum for balanced _de novo_ peptide sequencing from mass spectrometry](https://doi.org/10.1145/3770855.3818848).
  _KDD 2026_. Preprint on [arXiv](https://doi.org/10.48550/arXiv.2606.11868).

  MemNovo is a plug-in that lets a model look back at the spectrum while it decodes. It was applied to InstaNovo and
  Casanovo without retraining, and its ablations were run on InstaNovo.

- Song et al.
  [ScopeNovo: a _de novo_ peptide sequencing method using spectrum–spectrum similarity to refine the prediction accuracy](https://doi.org/10.1093/bioinformatics/btag755).
  _Bioinformatics_ (2026).

  ScopeNovo refines a model's predictions with the help of similar spectra, found through the model's own spectrum
  embeddings. InstaNovo is one of the three models it was run on.

## Benchmarks that evaluate InstaNovo

- van Puyenbroeck et al.
  [Limitations of de novo peptide sequencing in resolving sequence ambiguity](https://doi.org/10.1038/s41592-026-03301-9).
  _Nature Methods_ (2026).

  Compares eight de novo models, InstaNovo among them, and three ways to post-process their predictions, InstaNovo+
  among them.

- Li and Röst.
  [Learning fragmentation physics or exploiting sequence priors? Benchmarking bias in deep learning models for de novo peptide sequencing](https://doi.org/10.64898/2026.06.23.734131).
  bioRxiv (2026).

  Runs InstaNovo, Casanovo and Novor on simulated spectra of natural and random peptides. It tests whether the models
  read the fragment ions or lean on sequence patterns learned in training.

- Grams et al.
  [MSConsensus: a hundred-million-scale, batch-effect–suppressed dataset and benchmark for proteomics machine learning](https://openreview.net/forum?id=egB7UnD256).
  _NeurIPS 2026_.

  InstaNovo and Casanovo are the two peptide-identification baselines on the dataset's held-out spectra.

- Chernigovskaya et al.
  [Systematic benchmarking of mass spectrometry-based antibody sequencing reveals methodological biases](https://doi.org/10.1016/j.cels.2025.101449).
  _Cell Systems_ (2025).

  An independent study with two DTU co-authors from the InstaNovo team. Compares the protocols of antibody sequencing
  by mass spectrometry. InstaNovo was tested next to Casanovo in a pilot on some of the antibodies. The two covered
  the variable regions alike, so the main analysis used Casanovo.

- Zhou et al.
  [NovoBench: benchmarking deep learning-based de novo peptide sequencing methods in proteomics](https://doi.org/10.48550/arxiv.2406.11906).
  _NeurIPS 2024_, Datasets and Benchmarks Track.

  Compares six models on three datasets: DeepNovo, PointNovo, Casanovo, InstaNovo, AdaNovo and π-HelixNovo. The other
  five were retrained on each dataset. InstaNovo was run from its released checkpoint, on two of the three. Besides
  precision and recall, it scores modifications, speed, and robustness to peptide length, noise peaks and missing
  fragment ions. InstaNovo had the highest peptide-level precision on the nine-species and HC-PT sets. Its
  accuracy fell sharply as peptides got longer.

- Schneider et al.
  [DLDN-Bench: a benchmark framework for deep learning de novo peptide sequencing in proteomics](https://doi.org/10.64898/2026.06.10.728383).
  bioRxiv (2026).

  Builds benchmark sets from human muscle biopsy data on PRIDE, labelled where several database search engines agree.
  It compares Casanovo, π-HelixNovo, ContraNovo and InstaNovo with Novor and PepNovo+, and with MS-GF+ as a database
  search reference. ContraNovo and InstaNovo came closest to MS-GF+: their peptide-level precision–coverage AUCs were
  0.981 and 0.974, against 0.997. InstaNovo ran faster than ContraNovo.

- Jiang et al.
  [AbNovoBench: a resource and benchmarking platform for monoclonal antibody de novo sequencing](https://doi.org/10.64898/2026.02.02.703105).
  bioRxiv (2026).

  Benchmarks de novo sequencing of monoclonal antibodies on 1.6 million spectra from 131 antibodies, six species and
  11 proteases. It retrains 13 models, InstaNovo among them, on the same filtered MassIVE-KB set, and compares three
  ways to assemble the peptides into full antibody sequences. ContraNovo scored highest overall. InstaNovo had the
  highest precision on modifications of all 13 models (0.763), and a peptide recall of 0.645.

- He et al.
  [Precise discovery of novel N-terminal proteoforms beyond the limitations of proteogenomics and de novo sequencing](https://doi.org/10.1021/acs.analchem.5c02498).
  _Analytical Chemistry_ (2025).

  Compares NovelNSeq with PEAKS, pNovo3, SpliceNovo, Casanovo and InstaNovo on N-terminal proteoforms.
