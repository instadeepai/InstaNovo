<p align="center" width="100%">
    <picture>
        <source srcset="assets/instanovo_logo_square.svg" media="(prefers-color-scheme: dark)">
        <img width="8%" src="assets/instanovo_logo_square.svg" alt="InstaNovo Logo">
    </picture>
</p>

# _De novo_ peptide sequencing with InstaNovo

[![PyPI version](https://badge.fury.io/py/instanovo.svg)](https://badge.fury.io/py/instanovo) [![code coverage](./assets/coverage.svg)](./development/coverage.md) [![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs42256--025--01019--5-blue)](https://doi.org/10.1038/s42256-025-01019-5) <a target="_blank" href="https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/getting_started_with_instanovo.ipynb">
<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>

InstaNovo is a transformer neural network with the ability to translate
fragment ion peaks into the sequence of amino acids that make up the studied peptide(s). InstaNovo+,
inspired by human intuition, is a multinomial diffusion model that further improves performance by
iterative refinement of predicted sequences.

This documentation will help you get started with InstaNovo. It is divided into the following sections:

- **[Tutorials](./tutorials/getting_started.md)**
    - How to [install](./tutorials/getting_started.md#installation) InstaNovo, make your first [prediction](./tutorials/getting_started.md#making-your-first-prediction) and [evaluate](./tutorials/getting_started.md#evaluating-performance) InstaNovo's performance.
- **[Notebooks](./notebooks/getting_started_with_instanovo.ipynb)**: each one also runs in Google Colab.
    - [Getting started with InstaNovo](./notebooks/getting_started_with_instanovo.ipynb): predict and evaluate on the yeast test fold of the nine-species dataset ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/getting_started_with_instanovo.ipynb)).
    - [Introducing InstaNovo v1.3.0](./notebooks/introducing_instanovo_v1.3.0.ipynb): which modifications v1.3.0 predicts, on which residues, and which it leaves out by default ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo_v1.3.0.ipynb)).
    - [Introducing InstaNovo v1.1.0](./notebooks/introducing_instanovo_v1.1.0.ipynb): the InstaNovo v1.1 release ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo_v1.1.0.ipynb)).
    - [Introducing InstaNovo-P](./notebooks/introducing_instanovo-p.ipynb): the fine-tuned model for phosphoproteomics ([run in Colab](https://colab.research.google.com/github/instadeepai/InstaNovo/blob/main/notebooks/introducing_instanovo-p.ipynb)).
- **[How-to guides](./how-to/predicting.md)**:
    - How to perform [predictions](./how-to/predicting.md#basic-prediction) with InstaNovo, optionally refined by InstaNovo+, or how to [use each model separately](./how-to/predicting.md#advanced-prediction-scenarios).
    - Guide for preparing your [own data](./how-to/using_custom_datasets.md) for use with InstaNovo and InstaNovo+.
    - Details how to [train](./how-to/training.md) your own InstaNovo and InstaNovo+ models.
    - Guidance for [fine-tuning](./how-to/fine_tuning.md) a pretrained InstaNovo checkpoint for a new dataset or experimental domain.
    - How to [track experiments](./how-to/experiment_tracking.md) with MLflow.
-  **[Reference](./reference/cli.md)**:
    - Overview of the `instanovo` [command-line interface](./reference/cli.md).
    - The [configuration](./reference/configuration.md) keys you can set, and their defaults.
    - The released [models](./reference/models.md) and the data they were trained on.
    - List of the supported [post translational modifications](./reference/modifications.md).
    - Description of the columns in the [prediction output CSV](./reference/prediction_output.md)
    - How predictions are scored: the [evaluation metrics](./reference/metrics.md) and the [residue matching tolerance](./reference/residue_matching.md).
    - Code [reference API](./API/summary.md)
- **[Explanation](./explanation/performance.md)**:
    - Explains our [performance metrics](./explanation/performance.md#performance-metrics) and [benchmarking results](./explanation/performance.md#benchmarks)
    - A detailed explanation of the [`SpectrumDataFrame`](./explanation/spectrum_data_frame.md) class and its features.
- **[Blog](./blog/introducing_instanovo_v1.1.0.md)**:
    - [Introducing InstaNovo v1.1.0](./blog/introducing_instanovo_v1.1.0.md)
    - [Introducing InstaNovo-P](./blog/introducing_instanovo-p.md)
    - [Winnow: calibrated confidence and FDR control for _de novo_ sequencing](./blog/calibrated-confidence-and-fdr-control-for-de-novo-sequencing.md)
    - [Introducing InstaNovo v1.3.0](./blog/introducing_instanovo_v1.3.0.md)
- **[For Developers](./development/setup.md)**:
    - How to set up a [development environment](./development/setup.md#setting-up-with-uv).
    - How to run the [tests](./development/setup.md#testing) and [lint](./development/setup.md#linting) the code.
    - View the [test coverage](./development/coverage.md) and [test report](development/allure.md).
    - How InstaNovo uses Polars [extension types](./development/extension_types.md) for mass spectrometry data.
- **[Community](./community/tools.md)**:
    - [Tools that use InstaNovo](./community/tools.md): to rescore its predictions, view them next to the spectra, or run it in a pipeline.
    - [Publications](./community/applications.md) that use InstaNovo, build on it or evaluate it.
- **[How to Cite](./citation.md)**:
    - Bibtex references for our peer-reviewed publications on [InstaNovo and InstaNovo+](./citation.md#instanovo-instanovo), [InstaNovo-P](citation.md#instanovo-p) and [InstaNexus](./citation.md#instanexus), and our preprint on [Winnow](./citation.md#winnow).
- **[License](./license.md)**:
    - Code is licensed under the [Apache License, Version 2.0](./license.md#apache-license)
    - The model checkpoints are licensed under Creative Commons Non-Commercial ([CC BY-NC-SA 4.0](./license.md#creative-commons-attribution-noncommercial-sharealike-40-international))

**Developed by:**

- [InstaDeep](https://www.instadeep.com/)
- [The Department of Biotechnology and Biomedicine](https://orbit.dtu.dk/en/organisations/department-of-biotechnology-and-biomedicine) -
  [Technical University of Denmark](https://www.dtu.dk/)
