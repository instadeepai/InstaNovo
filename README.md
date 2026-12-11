<p align="center" width="100%">
    <picture>
        <source srcset="https://raw.githubusercontent.com/instadeepai/InstaNovo/main/docs/assets/instanovo_white.svg" media="(prefers-color-scheme: dark)">
        <img width="33%" src="https://raw.githubusercontent.com/instadeepai/InstaNovo/main/docs/assets/instanovo_black.svg" alt="InstaNovo Logo">
    </picture>
</p>

# _De novo_ peptide sequencing with InstaNovo

[![PyPI version](https://badge.fury.io/py/instanovo.svg)](https://badge.fury.io/py/instanovo) [![code coverage](https://raw.githubusercontent.com/instadeepai/InstaNovo/main/docs/assets/coverage.svg?raw=true)](https://instadeepai.github.io/InstaNovo/development/coverage/) [![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs42256--025--01019--5-blue)](https://doi.org/10.1038/s42256-025-01019-5) <a target="_blank" href="https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/getting_started_with_instanovo.ipynb">
<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>

The official code repository for InstaNovo. This repo contains the code for training and inference
of InstaNovo and InstaNovo+. InstaNovo is a transformer neural network with the ability to translate
fragment ion peaks into the sequence of amino acids that make up the studied peptide(s). InstaNovo+,
inspired by human intuition, is a multinomial diffusion model that further improves performance by
iterative refinement of predicted sequences.

Publication in Nature Machine Intelligence:
[InstaNovo enables diffusion-powered de novo peptide sequencing in large-scale proteomics experiments](https://www.nature.com/articles/s42256-025-01019-5)

![Graphical Abstract](https://raw.githubusercontent.com/instadeepai/InstaNovo/main/docs/assets/graphical_abstract.jpeg)

The full documentation is available at
[https://instadeepai.github.io/InstaNovo/](https://instadeepai.github.io/InstaNovo/) and consists of
the following sections.

- **[Tutorials](https://instadeepai.github.io/InstaNovo/tutorials/getting_started)**
    - How to [install](https://instadeepai.github.io/InstaNovo/tutorials/getting_started#installation) InstaNovo, make your first [prediction](https://instadeepai.github.io/InstaNovo/tutorials/getting_started#making-your-first-prediction) and [evaluate](https://instadeepai.github.io/InstaNovo/tutorials/getting_started#evaluating-performance) InstaNovo's performance.
- **[Notebooks](https://instadeepai.github.io/InstaNovo/notebooks/getting_started_with_instanovo)**: each one also runs in Google Colab.
    - [Getting started with InstaNovo](https://instadeepai.github.io/InstaNovo/notebooks/getting_started_with_instanovo): predict and evaluate on the yeast test fold of the nine-species dataset ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/getting_started_with_instanovo.ipynb)).
    - [Introducing InstaNovo v1.3.0](https://instadeepai.github.io/InstaNovo/notebooks/introducing_instanovo_v1.3.0): which modifications v1.3.0 predicts, on which residues, and which it leaves out by default ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo_v1.3.0.ipynb)).
    - [Introducing InstaNovo v1.1.0](https://instadeepai.github.io/InstaNovo/notebooks/introducing_instanovo_v1.1.0): the InstaNovo v1.1 release ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo_v1.1.0.ipynb)).
    - [Introducing InstaNovo-P](https://instadeepai.github.io/InstaNovo/notebooks/introducing_instanovo-p): the fine-tuned model for phosphoproteomics ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo-p.ipynb)).
- **[How-to guides](https://instadeepai.github.io/InstaNovo/how-to/predicting)**:
    - How to perform [predictions](https://instadeepai.github.io/InstaNovo/how-to/predicting#basic-prediction) with InstaNovo, optionally refined by InstaNovo+, or how to [use each model separately](https://instadeepai.github.io/InstaNovo/how-to/predicting#advanced-prediction-scenarios).
    - Guide for preparing your [own data](https://instadeepai.github.io/InstaNovo/how-to/using_custom_datasets) for use with InstaNovo and InstaNovo+.
    - Details how to [train](https://instadeepai.github.io/InstaNovo/how-to/training) your own InstaNovo and InstaNovo+ models.
    - Guidance for [fine-tuning](https://instadeepai.github.io/InstaNovo/how-to/fine_tuning) a pretrained InstaNovo checkpoint for a new dataset or experimental domain.
    - How to [track experiments](https://instadeepai.github.io/InstaNovo/how-to/experiment_tracking) with MLflow.
-  **[Reference](https://instadeepai.github.io/InstaNovo/reference/cli)**:
    - Overview of the `instanovo` [command-line interface](https://instadeepai.github.io/InstaNovo/reference/cli).
    - The [configuration](https://instadeepai.github.io/InstaNovo/reference/configuration) keys you can set, and their defaults.
    - The released [models](https://instadeepai.github.io/InstaNovo/reference/models) and the data they were trained on.
    - List of the supported [post translational modifications](https://instadeepai.github.io/InstaNovo/reference/modifications).
    - Description of the columns in the [prediction output CSV](https://instadeepai.github.io/InstaNovo/reference/prediction_output)
    - How predictions are scored: the [evaluation metrics](https://instadeepai.github.io/InstaNovo/reference/metrics) and the [residue matching tolerance](https://instadeepai.github.io/InstaNovo/reference/residue_matching).
    - Code [reference API](https://instadeepai.github.io/InstaNovo/API/summary)
- **[Explanation](https://instadeepai.github.io/InstaNovo/explanation/performance)**:
    - Explains our [performance metrics](https://instadeepai.github.io/InstaNovo/explanation/performance#performance-metrics) and [benchmarking results](https://instadeepai.github.io/InstaNovo/explanation/performance#benchmarks)
    - A detailed explanation of the [`SpectrumDataFrame`](https://instadeepai.github.io/InstaNovo/explanation/spectrum_data_frame) class and its features.
- **[Blog](https://instadeepai.github.io/InstaNovo/blog/introducing_instanovo_v1.1.0)**:
    - [Introducing InstaNovo v1.3.0](https://instadeepai.github.io/InstaNovo/blog/introducing_instanovo_v1.3.0)
    - [Introducing InstaNovo v1.1.0](https://instadeepai.github.io/InstaNovo/blog/introducing_instanovo_v1.1.0)
    - [Introducing InstaNovo-P](https://instadeepai.github.io/InstaNovo/blog/introducing_instanovo-p)
    - [Winnow: calibrated confidence and FDR control for _de novo_ sequencing](https://instadeepai.github.io/InstaNovo/blog/calibrated-confidence-and-fdr-control-for-de-novo-sequencing)
- **[For Developers](https://instadeepai.github.io/InstaNovo/development/setup)**:
    - How to set up a [development environment](https://instadeepai.github.io/InstaNovo/development/setup#setting-up-with-uv).
    - How to run the [tests](https://instadeepai.github.io/InstaNovo/development/setup#testing) and [lint](https://instadeepai.github.io/InstaNovo/development/setup#linting) the code.
    - View the [test coverage](https://instadeepai.github.io/InstaNovo/development/coverage) and [test report](https://instadeepai.github.io/InstaNovo/development/allure).
    - How InstaNovo uses Polars [extension types](https://instadeepai.github.io/InstaNovo/development/extension_types) for mass spectrometry data.
- **[Community](https://instadeepai.github.io/InstaNovo/community/tools)**:
    - [Tools that use InstaNovo](https://instadeepai.github.io/InstaNovo/community/tools): to rescore its predictions, view them next to the spectra, or run it in a pipeline.
    - [Publications](https://instadeepai.github.io/InstaNovo/community/applications) that use InstaNovo, build on it or evaluate it.
- **[How to Cite](https://instadeepai.github.io/InstaNovo/citation)**:
    - Bibtex references for our peer-reviewed publications on [InstaNovo and InstaNovo+](https://instadeepai.github.io/InstaNovo/citation#instanovo-instanovo), [InstaNovo-P](https://instadeepai.github.io/InstaNovo/citation#instanovo-p) and [InstaNexus](https://instadeepai.github.io/InstaNovo/citation#instanexus), and our preprint on [Winnow](https://instadeepai.github.io/InstaNovo/citation#winnow).
- **[License](https://instadeepai.github.io/InstaNovo/license)**:
    - Code is licensed under the [Apache License, Version 2.0](https://instadeepai.github.io/InstaNovo/license#apache-license)
    - The model checkpoints are licensed under Creative Commons Non-Commercial ([CC BY-NC-SA 4.0](https://instadeepai.github.io/InstaNovo/license#creative-commons-attribution-noncommercial-sharealike-40-international))

**Developed by:**

- [InstaDeep](https://www.instadeep.com/)
- [The Department of Biotechnology and Biomedicine](https://orbit.dtu.dk/en/organisations/department-of-biotechnology-and-biomedicine) -
  [Technical University of Denmark](https://www.dtu.dk/)
