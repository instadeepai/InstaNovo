import copy
import csv
import inspect
import os
import re
from pathlib import Path

import hydra
import pytest
import torch
import typer
from omegaconf import DictConfig, OmegaConf
from typer import Typer
from typer.testing import CliRunner, Result

from instanovo.cli import combined_cli, diffusion_cli, main, transformer_cli
from instanovo.utils import cli_utils
from instanovo.utils.device_handler import check_device

# The inference config of every release, inference/v<version>.yaml.
INFERENCE_VERSIONS = sorted(p.stem for p in (Path(__file__).resolve().parents[2] / "instanovo/configs/inference").glob("v*.yaml"))

runner = CliRunner()


@pytest.fixture(scope="session")
def tmp_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Fixture for a temporary directory to store test files."""
    return tmp_path_factory.mktemp("test_data")


def test_transformer_predict(tmp_dir: Path, dir_paths: tuple[str, str], instanovo_inference_config: DictConfig) -> None:
    """Test the 'predict' command of the instanovo_cli with different input files."""
    _, data_dir = dir_paths
    input_files = [data_dir + "/example.mgf", data_dir + "/example.mzML"]
    output_files = [str(tmp_dir / "output_mgf.csv"), str(tmp_dir / "output_mzML.csv")]

    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    with open(tmp_dir / "temp_config.yaml", "w") as f:
        OmegaConf.save(temp_config, f)
    # Hydra takes a config directory relative to the module that composes the config.
    config_dir = os.path.relpath(tmp_dir, Path(cli_utils.__file__).parent)

    for input_file, output_file in zip(input_files, output_files, strict=False):
        result: Result = runner.invoke(
            transformer_cli,
            [
                "predict",
                "--data-path",
                input_file,
                "--output-path",
                output_file,
                "--config-path",
                config_dir,
                "--config-name",
                "temp_config",
                "num_beams=1",
                "--denovo",
            ],
        )
        assert result.exit_code == 0

    for output_file in output_files:
        with open(output_file) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            assert reader.fieldnames == [
                "experiment_name",
                "scan_number",
                "spectrum_id",
                "spectrum_index",
                "precursor_mz",
                "precursor_charge",
                "prediction_id",
                "predictions",
                "log_probs",
                "token_log_probs",
                "group",
                "predictions_tokenised",
                "confidence",
                "delta_mass_ppm",
            ]
            data = rows[0]
            assert data["precursor_charge"] == "2"
            assert data["precursor_mz"] == "506.257934570313"
            assert data["experiment_name"] == "example"
            if output_file.endswith("mgf"):
                assert len(rows) == 3
                assert data["scan_number"] == "1"
                assert data["spectrum_index"] == "0"
                assert data["spectrum_id"] == "example:1"
            elif output_file.endswith("mzML"):
                assert len(rows) == 1
                assert data["scan_number"] == "1"
                assert data["spectrum_index"] == "0"
                assert data["spectrum_id"] == "example:1"


@pytest.mark.parametrize("cli", [combined_cli, transformer_cli, diffusion_cli])
def test_predict_nonexisting_config_name(cli: Typer) -> None:
    """Test the 'predict' command of the instanovo_cli with a nonexisting config name."""
    with pytest.raises(
        hydra.errors.MissingConfigException,
        match="Cannot find primary config 'nonexisting'. Check that it's in your config search path.",
    ):
        runner.invoke(
            cli,
            ["predict", "--config-name", "nonexisting", "--output-path", "output.csv"],
            catch_exceptions=False,
        )


@pytest.mark.parametrize("cli", [combined_cli, transformer_cli, diffusion_cli])
def test_predict_nonexisting_config_path(cli: Typer) -> None:
    """Test the 'predict' command of the instanovo_cli with a nonexisting config path."""
    with pytest.raises(hydra.errors.MissingConfigException, match="Primary config directory not found."):
        runner.invoke(
            cli,
            ["predict", "--config-path", "nonexisting", "--output-path", "output.csv"],
            catch_exceptions=False,
        )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "Run predictions with InstaNovo and optionally with InstaNovo+."),
        (["--help"], "Run predictions with InstaNovo and optionally with InstaNovo+."),
        (
            ["transformer", "--help"],
            "Run predictions or train with only the transformer-based InstaNovo model.",
        ),
        (
            ["diffusion", "--help"],
            "Run predictions or train with only the diffusion-based InstaNovo+ model.",
        ),
    ],
)
def test_main_help(args: list[str], expected: str) -> None:
    """Test the main command help text is displayed."""
    result: Result = runner.invoke(combined_cli, args)
    assert result.exit_code == 0
    assert expected in result.stdout


def test_predict_transformer(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    """Test the 'predict' command of the instanovo_cli."""
    output_path = tmp_path / "test_sample_preds.csv"
    with caplog.at_level("INFO"):
        cmd_args = ["transformer", "predict", "--config-name", "unit_test", f"output_path={output_path}"]
        if torch.backends.mps.is_available():
            cmd_args.extend(["mps=true"])

        result: Result = runner.invoke(combined_cli, cmd_args)
        assert result.exit_code == 0
        assert "data_path: tests/instanovo_test_resources/example_data/test_sample.mgf" in caplog.text
        assert "max_charge: 3" in caplog.text
        assert "denovo: false" in caplog.text

        assert "instanovo_model: tests/instanovo_test_resources/model.ckpt" in caplog.text
        assert f"output_path: {output_path}" in caplog.text
        assert "knapsack_path: tests/instanovo_test_resources/example_knapsack" in caplog.text
        assert "use_knapsack: false" in caplog.text
        assert "num_beams: 5" in caplog.text
        assert "max_length: 6" in caplog.text


def test_predict_transformer_pipeline(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    """Test the 'predict' command of the instanovo_cli."""
    output_path = tmp_path / "test_sample_preds.csv"
    result_file_path = tmp_path / "instanovo_results.csv"
    with caplog.at_level("INFO"):
        cmd_args = [
            "transformer",
            "predict",
            "--config-name",
            "pipeline_unit_test",
            f"data_path.0.output_path={output_path}",
            f"result_file_path={result_file_path}",
        ]
        if torch.backends.mps.is_available():
            cmd_args.extend(["mps=true"])

        result: Result = runner.invoke(combined_cli, cmd_args)
        assert result.exit_code == 0
        assert "max_charge: 3" in caplog.text
        assert "denovo: false" in caplog.text

        assert "instanovo_model: tests/instanovo_test_resources/model.ckpt" in caplog.text
        assert "result_name: test" in caplog.text
        assert "input_path: tests/instanovo_test_resources/example_data/test_sample.mgf" in caplog.text
        assert f"output_path: {output_path}" in caplog.text
        assert f"result_file_path: {result_file_path}" in caplog.text
        assert "knapsack_path: tests/instanovo_test_resources/example_knapsack" in caplog.text
        assert "use_knapsack: false" in caplog.text
        assert "num_beams: 1" in caplog.text
        assert "max_length: 6" in caplog.text


def test_predict_diffusion(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    """Test the 'diffusion predict' command of the instanovo_cli."""
    output_path = tmp_path / "test_sample_preds.csv"
    with caplog.at_level("INFO"):
        cmd_args = ["diffusion", "predict", "--config-name", "instanovoplus_unit_test", f"output_path={output_path}"]
        if torch.backends.mps.is_available():
            cmd_args.extend(["mps=true"])

        result: Result = runner.invoke(combined_cli, cmd_args)
        assert result.exit_code == 0
        assert "data_path: tests/instanovo_test_resources/example_data/test_sample.mgf" in caplog.text
        assert "max_charge: 3" in caplog.text
        assert "denovo: false" in caplog.text
        assert "instanovo_plus_model: tests/instanovo_test_resources/instanovoplus" in caplog.text
        assert f"output_path: {output_path}" in caplog.text
        assert "knapsack_path: null" in caplog.text
        assert "max_length: 6" in caplog.text


@pytest.mark.parametrize(("flags", "refines"), [([], False), (["--with-refinement"], True)])
def test_predict(flags: list[str], refines: bool, caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    """`instanovo predict` predicts with the transformer, and refines with InstaNovo+ only when asked."""
    output_path = tmp_path / "test_sample_preds.csv"
    with caplog.at_level("INFO"):
        cmd_args = ["predict", "--config-name", "unit_test", f"output_path={output_path}", *flags]
        if torch.backends.mps.is_available():
            cmd_args.extend(["mps=true"])

        result: Result = runner.invoke(combined_cli, cmd_args)
        assert result.exit_code == 0, result.output
        assert "data_path: tests/instanovo_test_resources/example_data/test_sample.mgf" in caplog.text
        assert "max_charge: 3" in caplog.text
        assert "denovo: false" in caplog.text

        assert "instanovo_model: tests/instanovo_test_resources/model.ckpt" in caplog.text
        assert f"output_path: {output_path}" in caplog.text
        assert "knapsack_path: tests/instanovo_test_resources/example_knapsack" in caplog.text
        assert "use_knapsack: false" in caplog.text
        assert "num_beams: 5" in caplog.text
        assert "max_length: 6" in caplog.text
        assert f"refine: {str(refines).lower()}" in caplog.text

    with open(output_path) as f:
        columns = next(csv.reader(f))
    assert any(column.startswith("instanovoplus_") for column in columns) == refines


@pytest.mark.parametrize(
    ("refine", "config_refine", "instanovo_plus_model", "overrides", "expected"),
    [
        (None, None, None, [], False),
        (None, None, "instanovoplus-v1.3.0-alpha", [], True),
        (None, None, None, ["instanovo_plus_model=instanovoplus-v1.3.0-alpha"], True),
        (None, None, None, ["++instanovo_plus_model=instanovoplus-v1.3.0-alpha"], True),
        (None, None, None, ["instanovo_plus_model_x=1"], False),
        (True, None, None, [], True),
        (False, None, "instanovoplus-v1.3.0-alpha", [], False),
        (None, True, None, ["refine=true"], True),
        (None, False, "instanovoplus-v1.3.0-alpha", ["refine=false"], False),
        (True, False, None, ["refine=false"], True),
    ],
)
def test_predict_refines(
    refine: bool | None, config_refine: bool | None, instanovo_plus_model: str | None, overrides: list[str], expected: bool
) -> None:
    """The flag decides first, then `refine` in the config, then whether an InstaNovo+ model was given."""
    config = OmegaConf.create({"refine": config_refine})
    assert cli_utils.predict_refines(config, refine, instanovo_plus_model, overrides) == expected


@pytest.mark.parametrize(("config_name", "refine"), [("v1.2.0", None), ("v1.3.0", None), ("instanovo_with_refinement", True)])
def test_inference_configs_leave_refine_to_the_command(config_name: str, refine: bool | None) -> None:
    """The release configs leave `refine` unset for each command to decide, `instanovo_with_refinement` refines."""
    assert cli_utils.compose_inference_config(config_name=config_name).refine == refine


def test_diffusion_predict_refines_by_default(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    """With `refine` unset, `instanovo diffusion predict` refines the predictions in `refinement_path`, as it always did."""
    output_path = tmp_path / "refined.csv"
    with caplog.at_level("INFO"):
        cmd_args = [
            "diffusion",
            "predict",
            "--config-name",
            "instanovoplus_unit_test",
            "refine=null",
            "refinement_path=tests/instanovo_test_resources/instanovoplus/sample_predictions.csv",
            f"output_path={output_path}",
        ]
        if torch.backends.mps.is_available():
            cmd_args.extend(["mps=true"])
        result: Result = runner.invoke(combined_cli, cmd_args)
    assert result.exit_code == 0, result.output
    assert "refine: true" in caplog.text


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            [
                "predict",
                "--instanovo-model",
                "nonexisting",
                "--output-path",
                "predictions.csv",
            ],
            "InstaNovo",
        ),
        (["predict", "--instanovo-plus-model", "nonexisting", "--output-path", "predictions.csv"], "InstaNovo+"),
        (
            [
                "predict",
                "--instanovo-model",
                "nonexisting",
                "--instanovo-plus-model",
                "nonexisting",
                "--output-path",
                "predictions.csv",
            ],
            "InstaNovo",
        ),
        (
            [
                "transformer",
                "predict",
                "--instanovo-model",
                "nonexisting",
                "--output-path",
                "predictions.csv",
            ],
            "InstaNovo",
        ),
        (["diffusion", "predict", "--instanovo-plus-model", "nonexisting", "--output-path", "predictions.csv"], "InstaNovo+"),
    ],
)
def test_model(
    args: list[str],
    expected: str,
    dir_paths: tuple[str, str],
) -> None:
    """Test the 'predict' command of the instanovo_cli with a nonexisting instanovo model."""
    _, data_dir = dir_paths
    with pytest.raises(ValueError, match=re.escape(f"{expected} model ID 'nonexisting' is not supported.")):
        runner.invoke(
            combined_cli,
            args + ["--data-path", data_dir + "/example.mgf"],
            catch_exceptions=False,
        )


@pytest.mark.parametrize(
    "args",
    [
        [
            "predict",
            "--instanovo-model",
            "checkpoint.invalid",
            "--output-path",
            "predictions.csv",
        ],
        [
            "transformer",
            "predict",
            "--instanovo-model",
            "checkpoint.invalid",
            "--output-path",
            "predictions.csv",
        ],
    ],
)
def test_instanovo_model_suffix(args: list[str], dir_paths: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the 'predict' command of the instanovo cli with a file with a non-supported suffix."""
    _, data_dir = dir_paths
    monkeypatch.chdir(tmp_path)
    with open("checkpoint.invalid", "w") as f:
        f.write("dummy checkpoint file")
    with pytest.raises(
        ValueError,
        match="Checkpoint file 'checkpoint.invalid' should end with extension '.ckpt'.",
    ):
        runner.invoke(
            combined_cli,
            args + ["--data-path", data_dir + "/example.mgf"],
            catch_exceptions=False,
        )


@pytest.mark.parametrize(
    "args",
    [
        [
            "predict",
            "--instanovo-model",
            "nonexistent/checkpoint.ckpt",
            "--output-path",
            "predictions.csv",
        ],
        [
            "transformer",
            "predict",
            "--instanovo-model",
            "nonexistent/checkpoint.ckpt",
            "--output-path",
            "predictions.csv",
        ],
    ],
)
def test_instanovo_model_missing_path_reports_file_not_found(args: list[str], dir_paths: tuple[str, str]) -> None:
    """A path-shaped value that doesn't resolve must surface as FileNotFoundError, not a misleading 'model ID not supported'."""
    _, data_dir = dir_paths
    with pytest.raises(
        FileNotFoundError,
        match=r"Checkpoint file 'nonexistent/checkpoint\.ckpt' was not found\.",
    ):
        runner.invoke(
            combined_cli,
            args + ["--data-path", data_dir + "/example.mgf"],
            catch_exceptions=False,
        )


@pytest.mark.parametrize(
    ("extension", "expected"),
    [
        (".ckpt", r"\*.yaml, \*.pt"),
        (".yaml", r"\*.ckpt, \*.pt"),
        (".pt", r"\*.ckpt, \*.yaml"),
        (".txt", r"\*.ckpt, \*.yaml, \*.pt"),
    ],
)
@pytest.mark.parametrize(
    "args",
    [
        ["predict", "--instanovo-plus-model", "checkpoint_dir", "--output-path", "predictions.csv"],
        [
            "diffusion",
            "predict",
            "--instanovo-plus-model",
            "checkpoint_dir",
            "--output-path",
            "predictions.csv",
        ],
    ],
)
def test_instanovoplus_model(
    args: list[str],
    extension: str,
    expected: str,
    dir_paths: tuple[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the 'predict' command of the instanovo plus cli with a non existing file."""
    _, data_dir = dir_paths
    monkeypatch.chdir(tmp_path)
    os.mkdir("checkpoint_dir")
    with open(f"checkpoint_dir/file.{extension}", "w") as f:
        f.write("dummy checkpoint file")

    with pytest.raises(
        ValueError,
        match=(
            r"The directory 'checkpoint_dir' is missing the following required file\(s\): "
            f"{expected}."
        ),
    ):
        runner.invoke(
            combined_cli,
            args + ["--data-path", data_dir + "/example.mgf"],
            catch_exceptions=False,
        )


@pytest.mark.parametrize(
    "args",
    [
        ["predict", "--data-path", "*.mgf", "--output-path", "output.csv"],
        ["transformer", "predict", "--data-path", "*.mgf", "--output-path", "output.csv"],
        ["diffusion", "predict", "--data-path", "*.mgf", "--output-path", "output.csv"],
    ],
)
def test_nonexisting_data_path(args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the 'predict' command of the instanovo_cli with a nonexisting data path."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        ValueError,
        match=r"The data_path '\*.mgf' doesn't correspond to any file\(s\).",
    ):
        runner.invoke(combined_cli, args, catch_exceptions=False)


@pytest.mark.parametrize("version", INFERENCE_VERSIONS)
@pytest.mark.parametrize("command", [["predict"], ["transformer", "predict"], ["diffusion", "predict"]])
def test_no_data_path(command: list[str], version: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the 'predict' command of the instanovo_cli with no data path, for every release's inference config."""
    args = [*command, "--config-name", version, "--output-path", "output.csv"]
    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        ValueError,
        match=(
            r"Expected 'data_path' but found None. Please specify it in the "
            r"`config/inference/<your_config>.yaml` configuration file or with the cli flag "
            r"`--data-path='path/to/data'`. Allows `.mgf`, `.mzml`, `.mzxml`, a directory, or a"
            r" `.parquet` file. Glob notation is supported:  eg.: "
            r"`--data-path='./experiment/\*.mgf'`."
        ),
    ):
        runner.invoke(combined_cli, args, catch_exceptions=False)


@pytest.mark.parametrize("version", INFERENCE_VERSIONS)
@pytest.mark.parametrize("command", [["predict"], ["transformer", "predict"], ["diffusion", "predict"]])
def test_no_output_path(command: list[str], version: str, dir_paths: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the 'predict' command of the instanovo_cli with no output path, for every release's inference config."""
    args = [*command, "--config-name", version]
    _, data_dir = dir_paths

    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        ValueError,
        match=(
            r"Expected 'output_path' but found None (when refining|in denovo mode|"
            r"in denovo or refine mode). Please specify it in the "
            r"`config/inference/<your_config>.yaml` configuration "
            r"file or with the cli flag `--output-path=path/to/output_file`."
        ),
    ):
        runner.invoke(
            combined_cli,
            args + ["--data-path", data_dir + "/example.mgf"],
            catch_exceptions=False,
        )


def test_version_command() -> None:
    """Test the version command."""
    result: Result = runner.invoke(combined_cli, ["version"])
    assert result.exit_code == 0
    assert "InstaNovo" in result.stdout
    assert "InstaNovo+" in result.stdout
    assert "PyTorch" in result.stdout


def test_main_callback_takes_a_typer_context() -> None:
    """Typer finds the context parameter by its `typer.Context` annotation, recent versions don't accept `click.Context`."""
    assert inspect.signature(main).parameters["ctx"].annotation in (typer.Context, "typer.Context")


def test_repeated_instanovo_model_flags_make_an_ensemble(tmp_path: Path) -> None:
    """The first --instanovo-model is the primary model, the others join it as ensemble_models."""
    from omegaconf import OmegaConf

    from instanovo.utils.cli_utils import apply_instanovo_model

    checkpoints = []
    for seed in (101, 102, 103):
        path = tmp_path / f"seed{seed}.ckpt"
        path.write_bytes(b"")
        checkpoints.append(str(path))
    config = OmegaConf.create({"instanovo_model": None, "ensemble_models": []})
    apply_instanovo_model(config, checkpoints, command="instanovo transformer predict")
    assert config.instanovo_model == checkpoints[0]
    assert list(config.ensemble_models) == checkpoints[1:]

    # One flag sets the primary model and keeps an ensemble a config file gives.
    config = OmegaConf.create({"instanovo_model": None, "ensemble_models": checkpoints[1:]})
    apply_instanovo_model(config, checkpoints[:1], command="instanovo transformer predict")
    assert (config.instanovo_model, list(config.ensemble_models)) == (checkpoints[0], checkpoints[1:])

    # An ensemble given both ways is refused.
    with pytest.raises(ValueError, match="ensemble twice"):
        apply_instanovo_model(config, checkpoints, command="instanovo transformer predict")

    # Every value is checked, not only the first.
    config = OmegaConf.create({"instanovo_model": None, "ensemble_models": []})
    with pytest.raises(FileNotFoundError, match="missing.ckpt"):
        apply_instanovo_model(config, [checkpoints[0], str(tmp_path / "missing.ckpt")], command="instanovo transformer predict")
