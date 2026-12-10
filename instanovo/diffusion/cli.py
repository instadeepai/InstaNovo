from pathlib import Path
from typing import Annotated

import typer

from instanovo.__init__ import console
from instanovo.constants import (
    DEFAULT_TRAIN_CONFIG_PATH,
)
from instanovo.utils.cli_utils import (
    apply_data_path,
    apply_instanovo_plus_model,
    apply_output_path,
    compose_config,
    compose_inference_config,
)
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

cli = typer.Typer(rich_markup_mode="rich", pretty_exceptions_enable=False)


@cli.command("train")
def diffusion_train(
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
    """Train the InstaNovo+ model."""
    logger.info("Initializing InstaNovo+ training.")
    from instanovo.diffusion.train import DiffusionTrainer

    if config_path is None:
        config_path = DEFAULT_TRAIN_CONFIG_PATH
    if config_name is None:
        config_name = "instanovoplus"

    config = compose_config(
        config_path=config_path,
        config_name=config_name,
        overrides=overrides,
    )

    logger.info("Initializing diffusion training.")
    trainer = DiffusionTrainer(config)
    trainer.train()


@cli.command("predict")
def diffusion_predict(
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
    instanovo_plus_model: Annotated[
        str | None,
        typer.Option(
            "--instanovo-plus-model",
            "-p",
            help="Either a model ID or a path to an Instanovo+ checkpoint file (.ckpt format)",
        ),
    ] = None,
    denovo: Annotated[
        bool | None,
        typer.Option(
            "--denovo/--evaluation",
            help="Do [i]de novo[/i] predictions or evaluate an annotated file with peptide sequences?",
        ),
    ] = None,
    refine: Annotated[
        bool | None,
        typer.Option(
            "--with-refinement/--no-refinement",
            help="Refine the predictions of the transformer-based InstaNovo model with the diffusion-based InstaNovo+ model?",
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
    """Run predictions with InstaNovo+."""
    logger.info("Initializing InstaNovo+ inference.")
    # Defer imports to improve cli performance
    from instanovo.diffusion.predict import DiffusionPredictor

    config = compose_inference_config(config_path, config_name, overrides)
    apply_data_path(config, data_path)
    if denovo is not None:
        config.denovo = denovo
    if refine is not None:
        config.refine = refine
    elif config["refine"] is None:
        # Unset, InstaNovo+ refines the predictions in refinement_path.
        config.refine = True
    apply_output_path(config, output_path)
    apply_instanovo_plus_model(config, instanovo_plus_model, command="instanovo diffusion predict")

    if (
        config.get("refine", False)
        and config.get("refinement_path", None) == config.get("output_path", None)
        and config.get("refinement_path", None) is not None
    ):
        raise ValueError("The 'refinement_path' should be different from the 'output_path' to avoid overwriting the original predictions.")

    predictor = DiffusionPredictor(config)
    predictor.predict()
