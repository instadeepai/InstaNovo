# Quick overview

This tutorial will guide you through the first steps of using InstaNovo, from installation to making your first predictions.

## What is _de novo_ peptide sequencing?

In proteomics, scientists study proteins, which are large, complex molecules made up of smaller units called amino acids. To understand a protein's function, we often need to know its amino acid sequence.

Mass spectrometry is a technique used to measure the mass-to-charge ratio of ions. In a typical proteomics experiment, proteins are broken down into smaller pieces called peptides. These peptides are then analyzed by a mass spectrometer, which generates a spectrum of peaks. Each peak corresponds to a fragment of the peptide.

_De novo_ peptide sequencing is the process of determining the amino acid sequence of a peptide directly from its tandem mass spectrum (MS/MS) without relying on a sequence database. This is where InstaNovo comes in.

## Installation

To use InstaNovo, you first need to install the Python package. You can do this using `pip`.

InstaNovo runs on PyTorch, and which PyTorch build you need depends on your GPU and its driver. Check the driver
version with `nvidia-smi`, then pick one of these:

- **NVIDIA driver 580 or newer** (any GPU from Turing to Blackwell, including the RTX 50 series). PyPI's PyTorch for
  Linux is built for CUDA 13.0, so install InstaNovo with it directly:

  ```bash
  pip install "instanovo[cu130]"
  ```

  On Windows, PyPI's PyTorch runs on the CPU only: first run
  `pip install torch --index-url https://download.pytorch.org/whl/cu130`.

- **An older driver, or a GPU older than Turing** (a V100, for example). Install PyTorch's CUDA 12.6 build first, then
  InstaNovo, which keeps it. This build runs on drivers 525 and newer and GPUs up to Hopper (H100).

  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  pip install "instanovo[cu126]"
  ```

- **No GPU.** Install PyTorch's CPU build first, which is much smaller, then InstaNovo:

  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install "instanovo[cpu]"
  ```

On macOS, `pip install "instanovo[cpu]"` installs a PyTorch that runs on the CPU and on Apple silicon (see below).

The extras (`cu130`, `cu126`, `cpu`) all ask pip for the same PyTorch versions, the commands above choose the build.

If InstaNovo finds an NVIDIA driver that PyTorch can't use, it logs the driver version and the PyTorch build at
startup and falls back to the CPU. Reinstall PyTorch from the matching index above to use the GPU.

InstaNovo now has support for [Metal Performance Shaders](https://developer.apple.com/documentation/metalperformanceshaders) (MPS) for Apple silicon devices. If you would like to use InstaNovo with MPS, please set 'mps' to True in the configuration files ([instanovo/configs/](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/configs)) and set the environment variable:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1
```

This allows the CPU to be used for functionality not yet supported on MPS.

For more details on installation for development, see the [development guide](../development/setup.md).

## Making your first prediction

Once InstaNovo is installed, you can use the command-line interface (CLI) to make predictions.

Let's try predicting the peptide sequence from a sample spectrum file. InstaNovo comes with a sample data file (`spectra.mgf`) for this purpose.

The following command predicts with the InstaNovo transformer model:

```bash
instanovo predict --data-path ./sample_data/spectra.mgf --output-path predictions.csv
```

Add `--with-refinement` to have the InstaNovo+ diffusion model refine the predictions.

!!! warning "Refinement is off by default from v1.3.0"

    Up to v1.2.2, `instanovo predict` refined with InstaNovo+ by default. From v1.3.0 it refines only with
    `--with-refinement`. See [Basic Prediction](../how-to/predicting.md#basic-prediction).

For a full overview of how to make predictions with our different models, see our [predicting how-to guide](../how-to/predicting.md).

### Understanding the output

The `instanovo predict` command in the previous step created a file named `predictions.csv` with the predicted peptide sequences:

```
experiment_name,scan_number,spectrum_id,spectrum_index,precursor_mz,precursor_charge,prediction_id,predictions,log_probs,token_log_probs,group,predictions_beam_0,predictions_log_probability_beam_0,predictions_token_log_probabilities_beam_0,predictions_beam_1,predictions_log_probability_beam_1,predictions_token_log_probabilities_beam_1,predictions_beam_2,predictions_log_probability_beam_2,predictions_token_log_probabilities_beam_2,predictions_beam_3,predictions_log_probability_beam_3,predictions_token_log_probabilities_beam_3,predictions_beam_4,predictions_log_probability_beam_4,predictions_token_log_probabilities_beam_4,predictions_tokenised,confidence,predictions_tokenised_beam_0,predictions_tokenised_beam_1,predictions_tokenised_beam_2,predictions_tokenised_beam_3,predictions_tokenised_beam_4,delta_mass_ppm
spectra,,spectra:0,0,451.25348,2,0,LAHYNKR,-0.07148321717977524,"[-0.04463768005371094, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",no_group,LAHYNKR,-0.07148321717977524,"[-0.04463768005371094, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",IAHYNKR,-3.1839351654052734,"[-3.161825180053711, -0.000513064325787127, -3.862306402879767e-05, -0.00013755806139670312, -0.003951480612158775, -0.009952091611921787, -0.007329833693802357]",IAHYNRK,-5.721196174621582,"[-0.367561012506485, -0.020902469754219055, -0.0009064141195267439, -0.009590976871550083, -0.1663452833890915, -0.1791720986366272, -4.976079940795898]",IAHYGGKR,-7.591390132904053,"[-1.9894698858261108, -0.005237548612058163, -8.439661905867979e-05, -0.000387831823900342, -0.00022754464589525014, -5.570357799530029, -0.009952091611921787, -0.007329833693802357]",IAHYGKGR,-8.635114669799805,"[-3.162950277328491, -0.011802486144006252, -0.00021145492792129517, -0.0005284343496896327, -0.0010718321427702904, -0.22285711765289307, -5.220889568328857, -0.007329833693802357]","L, A, H, Y, N, K, R",0.9310119024691329,"L, A, H, Y, N, K, R","I, A, H, Y, N, K, R","I, A, H, Y, N, R, K","I, A, H, Y, G, G, K, R","I, A, H, Y, G, K, G, R",0.6781111138830191
```

This output CSV file contains several columns. Here are some of the most important ones:

| Column | Description |
|---|---|
| `scan_number` | The scan number of the spectrum in the input file. |
| `precursor_mz` | The mass-to-charge ratio of the precursor ion. |
| `precursor_charge` | The charge of the precursor ion. |
| `predictions` | The best predicted peptide sequence. |
| `log_probs` | The log probability of the prediction. Higher (less negative) values indicate greater model confidence in the predicted output. |
| `confidence` | The same score as a probability, `exp(log_probs)`, between 0 and 1. |
| `delta_mass_ppm` | How far the predicted peptide's mass is from the precursor mass, in ppm. |

For a full description of the output, see the [prediction output reference](../reference/prediction_output.md).

## Evaluating performance

If your input data is annotated with the true peptide sequences, you can evaluate InstaNovo's performance.

Use the `--evaluation` flag to enable evaluation mode:

```bash
instanovo predict --evaluation --data-path ./sample_data/spectra.mgf --output-path predictions.csv
```

This will add a `targets` column to the output file with the ground truth sequences and will print performance metrics to the console.

For more background regarding the metrics we use for evaluation, see our explanation on [performance metrics](../explanation/performance.md).

## HuggingFace Space

InstaNovo is available as a HuggingFace Space at
[hf.co/spaces/InstaDeepAI/InstaNovo](https://huggingface.co/spaces/InstaDeepAI/InstaNovo) for quick
testing and evaluation. You can upload your own spectra files in `.mgf`, `.mzml`, or `.mzxml` format
and run _de novo_ predictions. The results will be displayed in a table format, and you can download
the predictions as a CSV file. The HuggingFace Space is powered by the InstaNovo model and the
InstaNovo+ model for iterative refinement.

[![HuggingFace Space](https://raw.githubusercontent.com/instadeepai/InstaNovo/main/docs/assets/huggingface_space.png)](https://huggingface.co/spaces/InstaDeepAI/InstaNovo)


## Next steps

Now that you've made your first predictions, you can explore more of what InstaNovo has to offer:

- Learn how to make predictions with different models and settings in the [predicting how-to guide](../how-to/predicting.md).
- Find out how to train your own models in the [training how-to guide](../how-to/training.md).
- Dive deeper into the concepts behind InstaNovo in the [explanation section](../explanation/performance.md).
