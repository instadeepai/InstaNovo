import os
import tempfile
from typing import Any
from unittest.mock import MagicMock, patch

import polars as pl
import pytest
from s3fs.core import S3FileSystem

from instanovo.utils.s3 import S3FileHandler


@patch("instanovo.utils.s3.S3FileHandler.s3_enabled", return_value=True, autospec=True)
@patch("instanovo.utils.s3.S3FileHandler._create_s3fs", autospec=True)
def test_s3_file_handler_upload(mock_create_s3fs: Any, mock_s3_enabled: Any) -> None:
    """Test uploading local file to s3 using S3FileHandler."""
    mock_s3 = MagicMock()
    mock_create_s3fs.return_value = mock_s3

    handler = S3FileHandler()
    handler.upload("source.txt", "s3://bucket/target.txt")

    mock_s3.put.assert_called_once_with("source.txt", "bucket/target.txt")


@patch("instanovo.utils.s3.S3FileHandler.s3_enabled", return_value=True, autospec=True)
@patch("instanovo.utils.s3.S3FileHandler._create_s3fs", autospec=True)
def test_s3_file_handler_download(mock_create_s3fs: Any, mock_s3_enabled: Any) -> None:
    """Test downloading file from s3 using S3FileHandler."""
    mock_s3 = MagicMock()
    mock_create_s3fs.return_value = mock_s3

    handler = S3FileHandler()
    handler.download("s3://bucket/source.txt", "target.txt")

    mock_s3.get.assert_called_once_with("bucket/source.txt", "target.txt")


@patch("instanovo.utils.s3.S3FileHandler.s3_enabled", return_value=True, autospec=True)
@patch("instanovo.utils.s3.S3FileHandler._create_s3fs", autospec=True)
def test_s3_file_handler_get_local_path(mock_create_s3fs: Any, mock_s3_enabled: Any) -> None:
    """Test getting local path for s3 file using S3FileHandler."""
    mock_s3 = MagicMock()
    mock_create_s3fs.return_value = mock_s3
    mock_s3.exists.return_value = True

    handler = S3FileHandler()
    local_path = handler.get_local_path("s3://bucket/source.txt")

    assert local_path is not None
    assert local_path.startswith(tempfile.gettempdir())
    mock_s3.get.assert_called_once()


@patch("instanovo.utils.s3.S3FileHandler.s3_enabled", return_value=True, autospec=True)
@patch("instanovo.utils.s3.S3FileHandler._create_s3fs", autospec=True)
def test_s3_file_handler_get_local_path_missing(mock_create_s3fs: Any, mock_s3_enabled: Any) -> None:
    """Test getting local path for missing s3 file using S3FileHandler."""
    mock_s3 = MagicMock()
    mock_create_s3fs.return_value = mock_s3
    mock_s3.exists.return_value = False

    handler = S3FileHandler()
    with pytest.raises(FileNotFoundError):
        handler.get_local_path("s3://bucket/source.txt")


@patch("instanovo.utils.s3.S3FileHandler.s3_enabled", return_value=True, autospec=True)
@patch("instanovo.utils.s3.S3FileHandler._create_s3fs", autospec=True)
def test_s3_file_handler_get_local_path_missing_ok(mock_create_s3fs: Any, mock_s3_enabled: Any) -> None:
    """Test getting local path for missing s3 file with missing_ok=True using S3FileHandler."""
    mock_s3 = MagicMock()
    mock_create_s3fs.return_value = mock_s3
    mock_s3.exists.return_value = False

    handler = S3FileHandler()
    local_path = handler.get_local_path("s3://bucket/source.txt", missing_ok=True)
    assert local_path is None


@patch("instanovo.utils.s3.S3FileHandler._aichor_enabled", return_value=True, autospec=True)
@patch.dict(os.environ, {"AICHOR_OUTPUT_PATH": "s3://output/"})
def test_s3_file_handler_convert_to_s3_output(mock_aichor_enabled: Any) -> None:
    """Tests conversion of local directory to s3 output path using S3FileHandler."""
    result = S3FileHandler.convert_to_s3_output("/local/path")
    # Normalize path separators for cross-platform compatibility
    result = result.replace("\\", "/")
    assert result == "s3://output/local/path"


def test_aichor_enabled_uses_experiment_id() -> None:
    """Detection uses AICHOR_EXPERIMENT_ID, the documented and stable marker."""
    with patch.dict(os.environ, {}, clear=True):
        assert not S3FileHandler._aichor_enabled()

    with patch.dict(
        os.environ,
        {"AICHOR_EXPERIMENT_ID": "013f843b", "AWS_ENDPOINT_URL": "example/end_point"},
        clear=True,
    ):
        assert S3FileHandler._aichor_enabled()


def test_aichor_enabled_ignores_logs_path() -> None:
    """AICHOR_LOGS_PATH is not a detection marker."""
    with patch.dict(
        os.environ,
        {"AICHOR_LOGS_PATH": "s3://bucket/tensorboard/", "AWS_ENDPOINT_URL": "example/end_point"},
        clear=True,
    ):
        assert not S3FileHandler._aichor_enabled()


def test_aichor_enabled_requires_an_endpoint() -> None:
    """On AIchor without AWS_ENDPOINT_URL, fail loudly and name both variables."""
    with patch.dict(os.environ, {"AICHOR_EXPERIMENT_ID": "013f843b"}, clear=True):
        with pytest.raises(AssertionError, match="AICHOR_EXPERIMENT_ID is set but AWS_ENDPOINT_URL is not"):
            S3FileHandler._aichor_enabled()


def test_s3_enabled() -> None:
    """s3 is enabled when AWS_ENDPOINT_URL is set."""
    with patch.dict(os.environ, {}, clear=True):
        assert not S3FileHandler.s3_enabled()

    with patch.dict(os.environ, {"AWS_ENDPOINT_URL": "example/end_point"}, clear=True):
        assert S3FileHandler.s3_enabled()


@patch.dict(
    os.environ,
    {
        "AWS_ENDPOINT_URL": "example/end_point",
        "AWS_ACCESS_KEY_ID": "example/key",
        "AWS_SECRET_ACCESS_KEY": "example/secret",
    },
    clear=True,
)
@patch("s3fs.core.S3FileSystem", autospec=True)
def test_create_s3fs(mock_s3_file_system: Any) -> None:
    """AWS_* env vars drive S3 client construction."""
    mock_s3_instance = MagicMock(spec=S3FileSystem)
    mock_s3_file_system.return_value = mock_s3_instance

    s3_instance = S3FileHandler._create_s3fs()

    mock_s3_file_system.assert_called_once_with(
        key="example/key",
        secret="example/secret",
        client_kwargs={"endpoint_url": "example/end_point"},
    )
    assert s3_instance == mock_s3_instance


@pytest.fixture
def s3_handler() -> Any:
    """A handler whose S3 filesystem is a mock."""
    with patch("instanovo.utils.s3.S3FileHandler._create_s3fs", return_value=MagicMock()):
        handler = S3FileHandler(verbose=True)
    yield handler
    handler.cleanup()


@pytest.fixture
def local_handler() -> Any:
    """A handler without S3."""
    with patch.dict(os.environ, {}, clear=True):
        handler = S3FileHandler()
    assert handler.s3 is None
    yield handler
    handler.cleanup()


def test_upload_to_s3_wrapper_saves_then_uploads(s3_handler: Any) -> None:
    """An S3 target is saved to the temporary directory, then uploaded."""
    saved: list[str] = []

    def save(path: str, content: str) -> str:
        saved.append(path)
        with open(path, "w") as f:
            f.write(content)
        return "result"

    result = s3_handler.upload_to_s3_wrapper(save, "s3://bucket/run/model.ckpt", "weights")

    assert result == "result"
    assert saved == [os.path.join(s3_handler.temp_dir.name, "model.ckpt")]
    s3_handler.s3.put.assert_called_once_with(saved[0], "bucket/run/model.ckpt")


def test_upload_to_s3_wrapper_saves_a_local_path_in_place(local_handler: Any, tmp_path: Any) -> None:
    """A local target is saved where it points, creating its directory."""
    target = tmp_path / "nested" / "model.ckpt"

    def save(path: str) -> str:
        open(path, "w").close()
        return "done"

    result = local_handler.upload_to_s3_wrapper(save, str(target))

    assert result == "done"
    assert target.exists()


@pytest.mark.parametrize("target", ["s3://bucket/run/splits.csv", "local"])
def test_upload_to_s3_wrapper_takes_polars_write_csv(s3_handler: Any, tmp_path: Any, target: str) -> None:
    """A polars frame's `write_csv` is a save function, as the trainer uses it for `splits.csv`."""
    splits = pl.DataFrame({"sequence": ["PEPTIDE", "ACDEK"], "split": ["train", "valid"]})
    path = str(tmp_path / "run" / "splits.csv") if target == "local" else target

    s3_handler.upload_to_s3_wrapper(splits.write_csv, path)

    written = path if target == "local" else os.path.join(s3_handler.temp_dir.name, "splits.csv")
    assert pl.read_csv(written).equals(splits)


def test_listdir(s3_handler: Any) -> None:
    """S3 directories are listed, local paths are not."""
    s3_handler.s3.listdir.return_value = ["bucket/run/a", "bucket/run/b"]

    assert s3_handler.listdir("s3://bucket/run") == ["bucket/run/a", "bucket/run/b"]
    s3_handler.s3.listdir.assert_called_once_with("bucket/run", detail=False)
    assert s3_handler.listdir("/local/run") == []


def test_download_creates_the_local_directory(s3_handler: Any, tmp_path: Any) -> None:
    """Downloading into a missing directory creates it first."""
    target = tmp_path / "a" / "b" / "file.txt"

    s3_handler.download("s3://bucket/file.txt", str(target))

    assert target.parent.is_dir()
    s3_handler.s3.get.assert_called_once_with("bucket/file.txt", str(target))


def test_without_s3_transfers_do_nothing(local_handler: Any) -> None:
    """Without S3, uploads and downloads are skipped and local paths pass through."""
    local_handler.upload("source.txt", "s3://bucket/target.txt")
    local_handler.download("s3://bucket/source.txt", "target.txt")

    assert local_handler.get_local_path("s3://bucket/source.txt") == "s3://bucket/source.txt"
    assert local_handler.listdir("s3://bucket/run") == []


def test_non_s3_paths_are_not_transferred(s3_handler: Any) -> None:
    """Paths that are not s3:// URLs are left alone even with S3 configured."""
    s3_handler.upload("source.txt", "/local/target.txt")
    s3_handler.download("/local/source.txt", "target.txt")

    assert s3_handler.get_local_path("/local/source.txt") == "/local/source.txt"
    s3_handler.s3.put.assert_not_called()
    s3_handler.s3.get.assert_not_called()


@pytest.mark.parametrize(
    ("output_path", "path", "expected"),
    [
        ("bucket/experiment", "/checkpoints/model.ckpt", "s3://bucket/experiment/output/checkpoints/model.ckpt"),
        ("s3://bucket/output", "checkpoints", "s3://bucket/output/checkpoints"),
    ],
)
def test_convert_to_s3_output_on_aichor(output_path: str, path: str, expected: str) -> None:
    """On AIchor, local paths move under AICHOR_OUTPUT_PATH."""
    environment = {"AICHOR_EXPERIMENT_ID": "013f843b", "AWS_ENDPOINT_URL": "example/end_point", "AICHOR_OUTPUT_PATH": output_path}
    with patch.dict(os.environ, environment, clear=True):
        assert S3FileHandler.convert_to_s3_output(path).replace("\\", "/") == expected


def test_convert_to_s3_output_off_aichor() -> None:
    """Off AIchor, paths are unchanged."""
    with patch.dict(os.environ, {}, clear=True):
        assert S3FileHandler.convert_to_s3_output("/checkpoints/model.ckpt") == "/checkpoints/model.ckpt"


@patch.dict(os.environ, {}, clear=True)
@patch("s3fs.core.S3FileSystem", autospec=True)
def test_create_s3fs_with_explicit_credentials(mock_s3_file_system: Any) -> None:
    """Explicit arguments configure S3 without any AWS_* variables."""
    S3FileHandler._create_s3fs(verbose=True, s3_endpoint="http://minio:9000", aws_access_key_id="key", aws_secret_access_key="secret")

    mock_s3_file_system.assert_called_once_with(key="key", secret="secret", client_kwargs={"endpoint_url": "http://minio:9000"})
