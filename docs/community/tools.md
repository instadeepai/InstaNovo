# Tools That Use InstaNovo

These open-source tools read InstaNovo's predictions or run InstaNovo as one step of a larger workflow. The entries for tools that InstaDeep or DTU develop, or that we contributed to, say so. Check each tool's documentation for the InstaNovo versions it supports. The columns InstaNovo
writes are described in [Prediction Output](../reference/prediction_output.md).

Do you have a tool that works with InstaNovo? Open an issue on [GitHub](https://github.com/instadeepai/InstaNovo/issues)
with a link to it and a sentence on how it uses InstaNovo, and we'll add it here.

## Confidence and false discovery rate

- **[Winnow](https://github.com/instadeepai/winnow)**, developed by InstaDeep and DTU, calibrates InstaNovo's confidence scores into the probability
  that a prediction is correct, and estimates and controls the false discovery rate from them. It reads InstaNovo's
  prediction files directly. See the blog post
  [Winnow: calibrated confidence and FDR control for de novo sequencing](../blog/calibrated-confidence-and-fdr-control-for-de-novo-sequencing.md).

## Viewing predictions and spectra

- **[PDV](https://github.com/wenbostar/PDV)**, the proteomics data viewer, imports InstaNovo results since version
  2.4.0 and shows each prediction on its annotated spectrum. We contributed the InstaNovo integration.
- **[Annotator](https://github.com/snijderlab/annotator)** annotates one spectrum at a time with the fragments of a
  peptide, including complex cases such as cross-links and glycans. It opens InstaNovo results through mzcore.
- **[proteOmni](https://github.com/41ison/proteOmni)** is a Shiny dashboard for the quality control of proteomics
  results. Its InstaNovo module loads prediction files, plots their scores, lengths, charges and mass errors, and can
  map the peptides to a protein FASTA.

## Reading InstaNovo output in your own code

- **[mzcore](https://github.com/rusteomics/mzcore)** is a Rust library for peptide-centric mass spectrometry,
  built on PSI standards. Its `mzident` crate reads InstaNovo prediction files, like those of many other tools, into one
  peptide-spectrum match type.
- **[pyiohat](https://github.com/computational-ms/pyiohat)** converts the output of search engines and de novo tools,
  InstaNovo included, into one table format in Python.

## Pipelines

- **[InstaNexus](https://github.com/Multiomics-Analytics-Group/InstaNexus)**, developed by InstaDeep and DTU, assembles de novo peptides into
  full-length protein sequences, such as antibodies and nanobodies. It takes InstaNovo predictions after Winnow has
  scored them. [instanexus-nf](https://github.com/Multiomics-Analytics-Group/instanexus-nf), from DTU's Multiomics
  Analytics Group, runs it as a Nextflow pipeline.
- **[ipg](https://github.com/sanjaysgk/ipg)** is a Nextflow pipeline for immunopeptidogenomics. It finds non-canonical
  peptides in immunopeptidomics data with a database built from RNA-seq. Its optional de novo step runs InstaNovo and
  sorts the predicted peptides into canonical, cryptic and novel.
- **[urgap proteomics](https://github.com/urgap/proteomics)** adds proteomics steps to urgap, a framework for
  workflows with data provenance, including a step that runs InstaNovo.

## Benchmarks

- **[ProteoBench](https://github.com/Proteobench/ProteoBench)** is a community platform for benchmarking proteomics
  data analysis. Its [de novo module](https://proteobench.cubimed.rub.de/denovo_DDA_HCD) scores the predictions of a tool, InstaNovo among them, on a public benchmark
  dataset, and compares them with other submissions. We submit InstaNovo's predictions to it. Until they are in,
  InstaNovo's predictions on the benchmark are on [Zenodo](https://zenodo.org/records/23291085). To score a checkpoint on ProteoBench's nine-species v2 benchmark
  yourself, see [Benchmarking on nine-species v2](../how-to/predicting.md#benchmarking-on-nine-species-v2).
- **[denovo_benchmarks](https://github.com/bittremieuxlab/denovo_benchmarks)** runs de novo sequencing tools,
  InstaNovo included, in containers on the same datasets and compares their predictions. We contributed InstaNovo's
  container. The Bittremieux lab runs the predictions, including on test data that is not public.
