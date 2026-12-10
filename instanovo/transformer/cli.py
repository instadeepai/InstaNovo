from pathlib import Path
from typing import Annotated

import typer

from instanovo.__init__ import console
from instanovo.constants import (
    DEFAULT_TRAIN_CONFIG_PATH,
)
from instanovo.utils.cli_utils import (
    apply_data_path,
    apply_instanovo_model,
    apply_output_path,
    compose_config,
    compose_inference_config,
)
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

cli = typer.Typer(rich_markup_mode="rich", pretty_exceptions_enable=False)


@cli.command("train")
def transformer_train(
    config_path: Annotated[
        str | None,
        typer.Option(
            "--config-path",
            "-cp",
            help="Config directory, absolute or relative to the current directory.",
        ),
    ] = None,
    config_name: Annotated[
        str | None,
        typer.Option(
            "--config-name",
            "-cn",
            help="The name of the config (usually the file name without the .yaml extension).",
        ),
    ] = None,
    overrides: list[str] | None = typer.Argument(None, hidden=True),
) -> None:
    """Train the InstaNovo model."""
    logger.info("Initializing InstaNovo training.")

    # Defer imports to improve cli performance
    from instanovo.transformer.train import TransformerTrainer

    if config_path is None:
        config_path = DEFAULT_TRAIN_CONFIG_PATH
    if config_name is None:
        config_name = "instanovo"

    config = compose_config(
        config_path=config_path,
        config_name=config_name,
        overrides=overrides,
    )

    logger.info("Initializing InstaNovo training.")
    trainer = TransformerTrainer(config)
    trainer.train()


@cli.command("predict")
def transformer_predict(
    data_path: Annotated[
        str | None,
        typer.Option(
            "--data-path",
            "-d",
            help="Path to input data file",
        ),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option(
            "--output-path",
            "-o",
            help="Path to output file.",
            exists=False,
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    instanovo_model: Annotated[
        list[str] | None,
        typer.Option(
            "--instanovo-model",
            "-i",
            help="Either a model ID or a path to an Instanovo checkpoint file (.ckpt format). "
            "Repeat it to predict with several checkpoints as an ensemble, the first one the primary model.",
        ),
    ] = None,
    denovo: Annotated[
        bool | None,
        typer.Option(
            "--denovo/--evaluation",
            help="Do [i]de novo[/i] predictions or evaluate an annotated file with peptide sequences?",
        ),
    ] = None,
    config_path: Annotated[
        str | None,
        typer.Option(
            "--config-path",
            "-cp",
            help="Config directory, absolute or relative to the current directory.",
        ),
    ] = None,
    config_name: Annotated[
        str | None,
        typer.Option(
            "--config-name",
            "-cn",
            help="The name of the config (usually the file name without the .yaml extension).",
        ),
    ] = None,
    overrides: list[str] | None = typer.Argument(None, hidden=True),
) -> None:
    """Run predictions with InstaNovo."""
    # Compose config with overrides
    logger.info("Initializing InstaNovo inference.")

    # Defer imports to improve cli performance
    from instanovo.transformer.predict import TransformerPredictor

    config = compose_inference_config(config_path, config_name, overrides)
    apply_data_path(config, data_path)
    if denovo is not None:
        # Don't compute metrics in denovo mode
        config.denovo = denovo
    apply_output_path(config, output_path)
    apply_instanovo_model(config, instanovo_model, command="instanovo transformer predict")

    logger.info("Initializing InstaNovo inference.")
    predictor = TransformerPredictor(config)
    predictor.predict()
