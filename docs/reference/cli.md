# Reference: Command-Line Interface

InstaNovo provides a command-line interface (CLI) for accessing its main functionalities.

## Top-level commands

To see the main commands, run:

```
instanovo --help
```
![`instanovo --help`](../assets/screenshots/instanovo_help.svg)

This will show the following top-level commands:

- `predict`: The main command for making predictions.
- `transformer`: Commands related to the InstaNovo transformer model (train, predict, etc.).
- `diffusion`: Commands related to the InstaNovo+ diffusion model (train, predict, etc.).
- `convert`: A command for converting data to InstaNovo's native format.
- `version`: Shows the version of InstaNovo and its dependencies.

## Version info

To see the version of InstaNovo, InstaNovo+ and some of the dependencies, run:

```
instanovo version
```

![`instanovo version`](../assets/screenshots/instanovo_version.svg)

## Prediction commands

### `instanovo predict`

This is the default prediction command. It predicts with the transformer-based InstaNovo model. With `--with-refinement`, the diffusion-based InstaNovo+ model then iteratively refines the result.

!!! warning "Refinement is off by default from v1.3.0"

    Up to v1.2.2, this command refined with InstaNovo+ by default. From v1.3.0 it refines only with
    `--with-refinement`. See [Basic Prediction](../how-to/predicting.md#basic-prediction).

```
instanovo predict --help
```
![`instanovo predict --help`](../assets/screenshots/instanovo_predict_help.svg)


### `instanovo transformer predict`

This command runs prediction with only the transformer model.

```
instanovo transformer predict --help
```
![`instanovo transformer predict --help`](../assets/screenshots/instanovo_transformer_predict_help.svg)


### `instanovo diffusion predict`

This command runs prediction with only the diffusion model.

```
instanovo diffusion predict --help
```
![`instanovo diffusion predict --help`](../assets/screenshots/instanovo_diffusion_predict_help.svg)

## Training commands

### `instanovo transformer train`

This command trains the transformer model.

```
instanovo transformer train --help
```
![`instanovo transformer train --help`](../assets/screenshots/instanovo_transformer_train_help.svg)

### `instanovo diffusion train`

This command trains the diffusion model.

```
instanovo diffusion train --help
```
![`instanovo diffusion train --help`](../assets/screenshots/instanovo_diffusion_train_help.svg)

## Data conversion

### `instanovo convert`

This command converts data to InstaNovo's native [`SpectrumDataFrame`](../explanation/spectrum_data_frame.md) format.

```
instanovo convert --help
```
![`instanovo convert --help`](../assets/screenshots/instanovo_convert_help.svg)
