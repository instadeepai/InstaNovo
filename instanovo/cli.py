import importlib
import os
from importlib import metadata
from pathlib import Path
from typing import Annotated, no_type_check

import typer
from rich.table import Table

from instanovo import __version__
from instanovo.__init__ import console
from instanovo.diffusion.cli import cli as diffusion_cli
from instanovo.scripts.convert_to_sdf import app as convert_to_sdf_app
from instanovo.transformer.cli import cli as transformer_cli
from instanovo.utils.cli_utils import (
    apply_data_path,
    apply_instanovo_model,
    apply_instanovo_plus_model,
    apply_output_path,
    compose_inference_config,
    predict_refines,
)
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

combined_cli = typer.Typer(rich_markup_mode="rich", pretty_exceptions_enable=False)
combined_cli.add_typer(
    transformer_cli,
    name="transformer",
    help="Run predictions or train with only the transformer-based InstaNovo model.",
)
combined_cli.add_typer(
    diffusion_cli,
    name="diffusion",
    help="Run predictions or train with only the diffusion-based InstaNovo+ model.",
)
combined_cli.add_typer(convert_to_sdf_app)

try:
    # Not every distribution of this package ships every optional extension.
    # This module, if present, registers additional subcommands onto combined_cli
    # when it is imported. It is imported by name, so a type checker run on a
    # distribution without it has no import statement to resolve.
    # INSTANOVO_DISABLE_CLI_PLUGINS=1 leaves them out, e.g. for the published CLI screenshots.
    if os.environ.get("INSTANOVO_DISABLE_CLI_PLUGINS") != "1":
        importlib.import_module("instanovo._cli_plugins")
except ModuleNotFoundError:
    pass


@combined_cli.callback(invoke_without_command=True)
# Typer recognises the context parameter only by its `typer.Context` annotation, but passes a plain
# `click.Context`, so a runtime type checker would reject the call.
@no_type_check
def main(ctx: typer.Context) -> None:
    """Run predictions with InstaNovo and optionally with InstaNovo+.

    First with the transformer-based InstaNovo model and then optionally refine
    them with the diffusion based InstaNovo+ model.
    """
    # If you just run `instanovo` on the command line, show the help
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@combined_cli.command()
def predict(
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
            help="Refine the transformer's predictions with InstaNovo+. Off unless the config sets refine or an InstaNovo+ model is given.",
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
    """Run predictions with InstaNovo and optionally refine with InstaNovo+.

    The transformer-based InstaNovo model predicts. The diffusion-based InstaNovo+ model then refines its
    predictions with --with-refinement, when the config sets `refine: True`, or when an InstaNovo+ model is
    given and nothing sets `refine`.
    """
    # Defer imports to improve cli performance
    logger.info("Initializing InstaNovo inference.")
    from instanovo.diffusion.predict import CombinedPredictor

    config = compose_inference_config(config_path, config_name, overrides)
    apply_data_path(config, data_path)
    if denovo is not None:
        config.denovo = denovo
    config.refine = predict_refines(config, refine, instanovo_plus_model, overrides)
    apply_output_path(config, output_path)
    apply_instanovo_model(config, instanovo_model, command="instanovo predict")
    if config.refine:
        apply_instanovo_plus_model(config, instanovo_plus_model, command="instanovo predict", when_refining=True)

    predictor = CombinedPredictor(config)
    predictor.predict()


@combined_cli.command()
def version() -> None:
    """Display version information for InstaNovo, Instanovo+ and its dependencies."""
    table = Table("Package", "Version")
    table.add_row("InstaNovo", __version__)
    table.add_row("InstaNovo+", __version__)
    table.add_row("NumPy", metadata.version("numpy"))
    table.add_row("PyTorch", metadata.version("torch"))
    console.print(table)


def instanovo_entrypoint() -> None:
    """Main entry point for the InstaNovo CLI application."""
    combined_cli()


if __name__ == "__main__":
    combined_cli()
