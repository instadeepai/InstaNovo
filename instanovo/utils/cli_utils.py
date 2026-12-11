from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger


def resolve_config_dir(config_path: str) -> Path:
    """The config directory a `--config-path` names.

    An absolute path is that directory. A relative path is read from the current directory and, when no such
    directory is there, from `instanovo/utils/`, which is where every relative path used to be read from.

    Args:
        config_path: The directory, absolute or relative.

    Returns:
        The directory as an absolute path.

    Raises:
        MissingConfigException: If the directory doesn't exist.
    """
    from hydra.errors import MissingConfigException

    path = Path(config_path).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [Path.cwd() / path, Path(__file__).resolve().parent / path]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    looked_in = " or ".join(str(candidate) for candidate in candidates)
    raise MissingConfigException(f"Primary config directory not found. Looked for {config_path!r} at {looked_in}.", missing_cfg_file=config_path)


def compose_config(
    config_path: str | None = None,
    config_name: str | None = None,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Compose Hydra configuration with given overrides.

    Args:
        config_path: The config directory, absolute or relative to the current directory (see `resolve_config_dir`).
            None reads the packaged training configs.
        config_name: Name of the base config file
        overrides: List of Hydra override strings

    Returns:
        Composed configuration
    """
    from hydra import compose, initialize_config_dir

    from instanovo.constants import DEFAULT_TRAIN_CONFIG_PATH

    config_dir = resolve_config_dir(config_path or DEFAULT_TRAIN_CONFIG_PATH)
    logger.info(f"Reading config from '{config_dir}' with name '{config_name}'.")
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides, return_hydra_config=False)
        return cfg


def compose_inference_config(
    config_path: str | None = None,
    config_name: str | None = None,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Compose an inference config, falling back to the default inference config.

    Args:
        config_path: The config directory, absolute or relative to the current directory, the inference configs by default.
        config_name: Name of the config file, by default the latest release's (`DEFAULT_INFERENCE_CONFIG_NAME`).
        overrides: Hydra override strings.

    Returns:
        The composed config.
    """
    from instanovo.constants import DEFAULT_INFERENCE_CONFIG_NAME, DEFAULT_INFERENCE_CONFIG_PATH

    return compose_config(
        config_path=config_path or DEFAULT_INFERENCE_CONFIG_PATH,
        config_name=config_name or DEFAULT_INFERENCE_CONFIG_NAME,
        overrides=overrides,
    )


def apply_data_path(config: DictConfig, data_path: str | None) -> None:
    """Set `--data-path` on the config, and require a data path from it or the config.

    Args:
        config: The inference config, updated in place.
        data_path: The `--data-path` value, if given. A glob must match at least one file.

    Raises:
        ValueError: If the glob matches nothing, or neither the flag nor the config gives a path.
    """
    import glob

    if data_path is not None:
        if "*" in data_path or "?" in data_path or "[" in data_path:
            # Glob notation: path/to/data/*.parquet
            if not glob.glob(data_path):
                raise ValueError(f"The data_path '{data_path}' doesn't correspond to any file(s).")
        config.data_path = str(data_path)

    if not config.get("data_path", None):
        raise ValueError(
            "Expected 'data_path' but found None. Please specify it in the "
            "`config/inference/<your_config>.yaml` configuration file or with the cli flag "
            "`--data-path='path/to/data'`. Allows `.mgf`, `.mzml`, `.mzxml`, a directory, or a "
            "`.parquet` file. Glob notation is supported:  eg.: `--data-path='./experiment/*.mgf'`."
        )


def apply_output_path(config: DictConfig, output_path: Path | None) -> None:
    """Set `--output-path` on the config, create its directory, and require one in de novo mode.

    Args:
        config: The inference config, updated in place.
        output_path: The `--output-path` value, if given.

    Raises:
        ValueError: If de novo mode has no output path.
    """
    if output_path is not None:
        if output_path.exists():
            logger.info(f"Output path '{output_path}' already exists and will be overwritten.")
        config.output_path = str(output_path)
    if config.get("output_path", None):
        Path(config.output_path).parent.mkdir(parents=True, exist_ok=True)
    elif config.get("denovo", False):
        raise ValueError(
            "Expected 'output_path' but found None in denovo mode. Please specify it "
            "in the `config/inference/<your_config>.yaml` configuration file or with the cli flag "
            "`--output-path=path/to/output_file`."
        )


def check_instanovo_model(instanovo_model: str) -> None:
    """Check one `--instanovo-model` value: an existing `.ckpt` file, an `s3://` URL or a supported model ID.

    Args:
        instanovo_model: The value.

    Raises:
        ValueError: For a file that isn't a `.ckpt` or an unknown model ID.
        FileNotFoundError: For a path that doesn't exist.
    """
    from instanovo.transformer.model import InstaNovo

    candidate = Path(instanovo_model)
    # A value that contains a path separator or ends with .ckpt is the
    # user passing a checkpoint location, everything else is parsed as a
    # registry/model ID.
    looks_like_path = "/" in instanovo_model or instanovo_model.endswith(".ckpt")
    supported = ", ".join(f"'{model_id}'" for model_id in InstaNovo.get_pretrained())

    if candidate.is_file():
        if candidate.suffix != ".ckpt":
            raise ValueError(f"Checkpoint file '{instanovo_model}' should end with extension '.ckpt'.")
    elif instanovo_model.startswith("s3://"):
        pass  # remote checkpoint, existence is verified later by S3FileHandler
    elif looks_like_path:
        raise FileNotFoundError(
            f"Checkpoint file '{instanovo_model}' was not found. Pass an existing .ckpt path, "
            f"an s3:// URL, or one of the supported model IDs: {supported}."
        )
    elif instanovo_model not in InstaNovo.get_pretrained():
        raise ValueError(f"InstaNovo model ID '{instanovo_model}' is not supported. Currently supported value(s): {supported}.")


def apply_instanovo_model(config: DictConfig, instanovo_models: Sequence[str] | None, command: str) -> None:
    """Check the `--instanovo-model` values and set them on the config, and require a model from them or the config.

    The first value is `instanovo_model`. Further values are `ensemble_models`, checkpoints that predict with it as
    an ensemble, which can't be combined with `ensemble_models` set another way.

    Args:
        config: The inference config, updated in place.
        instanovo_models: `.ckpt` paths, `s3://` URLs or model IDs, if given, the first one the primary model.
        command: The command, e.g. `instanovo predict`, for the error message.

    Raises:
        ValueError: For a file that isn't a `.ckpt`, an unknown model ID, no model at all, or an ensemble given both
            as repeated flags and as `ensemble_models`.
        FileNotFoundError: For a path that doesn't exist.
    """
    models = list(instanovo_models or [])
    for model in models:
        check_instanovo_model(model)
    if models:
        config.instanovo_model = models[0]
    if len(models) > 1:
        if config.get("ensemble_models"):
            raise ValueError(f"`{command}` got an ensemble twice: as repeated --instanovo-model flags and as ensemble_models. Pass one of them.")
        config.ensemble_models = models[1:]

    if not config.get("instanovo_model", None):
        raise ValueError(
            "Expected 'instanovo_model' but found None. Please specify it in the "
            "`config/inference/<your_config>.yaml` configuration file or with the cli flag "
            f"`{command} --instanovo-model=path/to/model.ckpt`."
        )


def apply_instanovo_plus_model(config: DictConfig, instanovo_plus_model: str | None, command: str, when_refining: bool = False) -> None:
    """Check `--instanovo-plus-model` and set it on the config, and require a model from it or the config.

    Args:
        config: The inference config, updated in place.
        instanovo_plus_model: A checkpoint directory or file, an `s3://` URL or a model ID, if given.
        command: The command, e.g. `instanovo diffusion predict`, for the error message.
        when_refining: Whether the model is needed only because the command refines, for the error message.

    Raises:
        ValueError: For a directory missing checkpoint files, an unknown model ID, or no model at all.
    """
    from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus

    if instanovo_plus_model is not None:
        if Path(instanovo_plus_model).is_dir():
            required_files = ["*.ckpt", "*.yaml", "*.pt"]
            missing_files = [ext for ext in required_files if not list(Path(instanovo_plus_model).glob(ext))]
            if missing_files:
                raise ValueError(f"The directory '{instanovo_plus_model}' is missing the following required file(s): {', '.join(missing_files)}.")
        elif (
            not Path(instanovo_plus_model).is_file()
            and not instanovo_plus_model.startswith("s3://")
            and instanovo_plus_model not in InstaNovoPlus.get_pretrained()
        ):
            raise ValueError(
                f"InstaNovo+ model ID '{instanovo_plus_model}' is not supported. Currently "
                "supported value(s): "
                f"""{", ".join(f"'{model_id}'" for model_id in InstaNovoPlus.get_pretrained())}"""
            )
        config.instanovo_plus_model = instanovo_plus_model

    if not config.get("instanovo_plus_model", None):
        raise ValueError(
            f"Expected 'instanovo_plus_model'{' when refining,' if when_refining else ''} but found None. Please specify it "
            "in the `config/inference/<your_config>.yaml` configuration file or with the cli "
            f"flag `{command} --instanovo-plus-model=path/to/model_dir`."
        )


def _overrides_set(overrides: Sequence[str] | None, key: str) -> bool:
    """Whether a Hydra override sets `key`, as `key=`, `+key=` or `++key=`."""
    return any(override.lstrip("+").split("=", 1)[0] == key for override in overrides or [])


def predict_refines(config: DictConfig, refine: bool | None, instanovo_plus_model: str | None, overrides: Sequence[str] | None) -> bool:
    """Whether `instanovo predict` refines with InstaNovo+.

    The first of these that applies decides:
    1. `--with-refinement` or `--no-refinement`.
    2. `refine` in the config, set by a config file or a `refine=` override.
    3. An InstaNovo+ model given with `--instanovo-plus-model` or an `instanovo_plus_model=` override: refine.
    4. Otherwise: don't refine.

    For example, `instanovo predict -p instanovoplus-v1.3.0-alpha` refines, and
    `instanovo predict -p instanovoplus-v1.3.0-alpha refine=false` doesn't.

    Args:
        config: The composed inference config.
        refine: The `--with-refinement/--no-refinement` value, if given.
        instanovo_plus_model: The `--instanovo-plus-model` value, if given.
        overrides: The Hydra overrides given on the command line.

    Returns:
        Whether to refine.
    """
    if refine is not None:
        return refine
    if config["refine"] is not None:
        return bool(config.refine)
    return instanovo_plus_model is not None or _overrides_set(overrides, "instanovo_plus_model")
