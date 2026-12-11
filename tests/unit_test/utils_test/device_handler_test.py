from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from instanovo.utils import device_handler
from instanovo.utils.device_handler import (
    apply_device_config,
    apply_requested_device,
    build_supports,
    check_device,
    cuda_problem,
    cuda_usable,
    detect_device,
    get_device_capabilities,
    get_device_config_updates,
    mixed_precision,
    nvidia_driver_version,
    validate_and_configure_device,
)


class TestGetDeviceCapabilities:
    """Test the get_device_capabilities function."""

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_cuda_available(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test when CUDA is available."""
        mock_cuda.return_value = True
        mock_mps.return_value = False

        capabilities = get_device_capabilities()

        assert capabilities == {"cuda": True, "mps": False}
        mock_cuda.assert_called_once()
        mock_mps.assert_called_once()

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_mps_available(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test when MPS is available."""
        mock_cuda.return_value = False
        mock_mps.return_value = True

        capabilities = get_device_capabilities()

        assert capabilities == {"cuda": False, "mps": True}

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_both_available(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test when both CUDA and MPS are available."""
        mock_cuda.return_value = True
        mock_mps.return_value = True

        capabilities = get_device_capabilities()

        assert capabilities == {"cuda": True, "mps": True}

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_neither_available(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test when neither CUDA nor MPS are available."""
        mock_cuda.return_value = False
        mock_mps.return_value = False

        capabilities = get_device_capabilities()

        assert capabilities == {"cuda": False, "mps": False}


class TestDetectDevice:
    """Test the detect_device function."""

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_detect_cuda(self, mock_capabilities: MagicMock) -> None:
        """Test device detection when CUDA is available."""
        mock_capabilities.return_value = {"cuda": True, "mps": False}

        device = detect_device()

        assert device == "cuda"

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_detect_mps(self, mock_capabilities: MagicMock) -> None:
        """Test device detection when only MPS is available."""
        mock_capabilities.return_value = {"cuda": False, "mps": True}

        device = detect_device()

        assert device == "mps"

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_detect_cpu(self, mock_capabilities: MagicMock) -> None:
        """Test device detection when neither CUDA nor MPS are available."""
        mock_capabilities.return_value = {"cuda": False, "mps": False}

        device = detect_device()

        assert device == "cpu"

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_cuda_priority_over_mps(self, mock_capabilities: MagicMock) -> None:
        """Test that CUDA is preferred over MPS when both are available."""
        mock_capabilities.return_value = {"cuda": True, "mps": True}

        device = detect_device()

        assert device == "cuda"


class TestGetDeviceConfigUpdates:
    """Test the get_device_config_updates function."""

    def test_cuda_config_updates(self) -> None:
        """Test configuration updates for CUDA device."""
        updates = get_device_config_updates("cuda")

        expected = {
            "mps": False,
            "force_cpu": False,
        }
        assert updates == expected

    def test_mps_config_updates(self) -> None:
        """Test configuration updates for MPS device."""
        updates = get_device_config_updates("mps")

        expected = {"mps": True, "force_fp32": True, "force_cpu": False, "model": {"peak_embedding_dtype": "float32"}}
        assert updates == expected

    def test_cpu_config_updates(self) -> None:
        """Test configuration updates for CPU device."""
        updates = get_device_config_updates("cpu")

        expected = {"force_cpu": True}
        assert updates == expected

    def test_unknown_device(self) -> None:
        """Test configuration updates for unknown device."""
        with pytest.raises(ValueError):
            get_device_config_updates("unknown")


class TestApplyDeviceConfig:
    """Test the apply_device_config function."""

    @patch("instanovo.utils.device_handler.detect_device", autospec=True)
    def test_apply_config_auto_detect(self, mock_detect: MagicMock) -> None:
        """Test applying config with auto-detected device."""
        mock_detect.return_value = "cuda"
        config = DictConfig({})

        device = apply_device_config(config)

        assert device == "cuda"
        assert not config["mps"]
        assert not config["force_cpu"]

    def test_apply_config_specified_device(self) -> None:
        """Test applying config with specified device."""
        config = DictConfig({})

        device = apply_device_config(config, "mps")

        assert device == "mps"
        assert config["mps"]
        assert config["force_fp32"]
        assert not config["force_cpu"]

    def test_apply_config_existing_model_section(self) -> None:
        """Test applying config when model section already exists."""
        config = DictConfig({"model": {"peak_embedding_dtype": "float64"}})

        device = apply_device_config(config, "mps")

        assert device == "mps"
        assert config["model"]["peak_embedding_dtype"] == "float32"

    def test_apply_config_cpu_device(self) -> None:
        """Test applying config for CPU device."""
        config = DictConfig({})

        device = apply_device_config(config, "cpu")

        assert device == "cpu"
        assert config["force_cpu"]


class TestValidateAndConfigureDevice:
    """Test the validate_and_configure_device function."""

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_mps_available_and_requested(self, mock_capabilities: MagicMock, caplog: Any) -> None:
        """Test when MPS is available and requested."""
        mock_capabilities.return_value = {"cuda": False, "mps": True}
        config = DictConfig({"device": "auto", "mps": True, "force_cpu": False})

        validate_and_configure_device(config)

        assert config["force_fp32"]
        assert not config["force_cpu"]
        assert "MPS is set to True, forcing fp32. Note that performance on MPS may differ to performance on CUDA." in caplog.text

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_mps_not_available_but_requested(self, mock_capabilities: MagicMock, caplog: Any) -> None:
        """Test when MPS is requested but not available."""
        mock_capabilities.return_value = {"cuda": False, "mps": False}
        config = DictConfig({"device": "auto", "mps": True, "force_cpu": False})

        validate_and_configure_device(config)

        assert not config["mps"]
        assert "MPS is not available, setting mps to False." in caplog.text

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_mps_requested_but_force_cpu_set(self, mock_capabilities: MagicMock, caplog: Any) -> None:
        """Test when MPS is requested but force_cpu is True."""
        mock_capabilities.return_value = {"cuda": False, "mps": True}
        config = DictConfig({"device": "auto", "mps": True, "force_cpu": True})

        validate_and_configure_device(config)

        assert not config["mps"]
        assert "Force CPU is set to True, setting mps to False." in caplog.text

    @patch("instanovo.utils.device_handler.get_device_capabilities", autospec=True)
    def test_cuda_not_available_no_force_cpu(self, mock_capabilities: MagicMock, caplog: Any) -> None:
        """Test when CUDA is not available and force_cpu is False."""
        mock_capabilities.return_value = {"cuda": False, "mps": False}
        config = DictConfig({"device": "auto", "mps": False, "force_cpu": False})

        validate_and_configure_device(config)

        assert config["force_cpu"]
        assert "CUDA is not available, setting force_cpu to True." in caplog.text


class TestCheckDeviceBackwardCompatibility:
    """Test the check_device function for backward compatibility."""

    @patch("instanovo.utils.device_handler.detect_device", autospec=True)
    def test_check_device_no_config(self, mock_detect: MagicMock) -> None:
        """Test check_device without config parameter."""
        mock_detect.return_value = "cuda"

        device = check_device()

        assert device == "cuda"
        mock_detect.assert_called_once()

    @patch("instanovo.utils.device_handler.apply_device_config", autospec=True)
    def test_check_device_with_config(self, mock_apply: MagicMock) -> None:
        """Test check_device with config parameter."""
        mock_apply.return_value = "mps"
        config = DictConfig({})

        device = check_device(config)

        assert device == "mps"
        mock_apply.assert_called_once_with(config)

    def test_check_device_none_config(self) -> None:
        """Test check_device with None config."""
        with patch("instanovo.utils.device_handler.detect_device", autospec=True) as mock_detect:
            mock_detect.return_value = "cpu"

            device = check_device(None)

            assert device == "cpu"


class TestIntegration:
    """Integration tests for device handler functions."""

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_full_workflow_cuda_system(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test full workflow on a system with CUDA."""
        mock_cuda.return_value = True
        mock_mps.return_value = False

        # Test device detection
        device = detect_device()
        assert device == "cuda"

        # Test config application
        config = DictConfig({})
        applied_device = apply_device_config(config, device)
        assert applied_device == "cuda"
        assert not config["mps"]
        assert not config["force_cpu"]

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_full_workflow_mps_system(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test full workflow on a system with MPS."""
        mock_cuda.return_value = False
        mock_mps.return_value = True

        # Test device detection
        device = detect_device()
        assert device == "mps"

        # Test config application
        config = DictConfig({})
        applied_device = apply_device_config(config, device)
        assert applied_device == "mps"
        assert config["mps"]
        assert config["force_fp32"]
        assert not config["force_cpu"]

    @patch("torch.cuda.is_available", autospec=True)
    @patch("torch.backends.mps.is_available", autospec=True)
    def test_full_workflow_cpu_only_system(self, mock_mps: MagicMock, mock_cuda: MagicMock) -> None:
        """Test full workflow on a CPU-only system."""
        mock_cuda.return_value = False
        mock_mps.return_value = False

        # Test device detection
        device = detect_device()
        assert device == "cpu"

        # Test config application
        config = DictConfig({})
        applied_device = apply_device_config(config, device)
        assert applied_device == "cpu"
        assert config["force_cpu"]


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_config(self) -> None:
        """Test with empty configuration."""
        config = DictConfig({})
        device = apply_device_config(config, "cuda")

        assert device == "cuda"
        assert "mps" in config
        assert "force_cpu" in config

    def test_config_with_existing_values(self) -> None:
        """Test with configuration that has existing values."""
        config = DictConfig({"mps": True, "force_cpu": True, "existing_param": "value"})

        device = apply_device_config(config, "cuda")

        assert device == "cuda"
        assert not config["mps"]  # Should be overwritten
        assert not config["force_cpu"]  # Should be overwritten
        assert config["existing_param"] == "value"  # Should be preserved

    def test_model_config_skip_when_missing(self) -> None:
        """Test that model config is skipped when model section doesn't exist."""
        config = DictConfig({})

        device = apply_device_config(config, "mps")

        assert device == "mps"
        assert config["mps"]
        assert config["force_fp32"]
        assert not config["force_cpu"]


CU126_ARCHS = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
CU130_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]


@pytest.mark.parametrize(
    ("capability", "arch_list", "supported"),
    [
        ((9, 0), CU126_ARCHS, True),  # H100 on the CUDA 12.6 build
        ((12, 0), CU126_ARCHS, False),  # RTX 50xx on the CUDA 12.6 build
        ((12, 0), CU130_ARCHS, True),  # RTX 50xx on the CUDA 13.0 build
        ((7, 0), CU130_ARCHS, False),  # V100 on the CUDA 13.0 build
        ((8, 9), CU126_ARCHS, True),  # sm_86 kernels run on 8.9
        ((12, 0), ["sm_90", "compute_90"], True),  # PTX compiles for newer GPUs
    ],
)
def test_build_supports(capability: tuple[int, int], arch_list: list[str], supported: bool) -> None:
    """A build runs on a GPU with kernels of its major version at or below its minor, or with older PTX."""
    assert build_supports(capability, arch_list) == supported


@pytest.mark.parametrize(
    ("line", "version"),
    [
        ("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.71.05  Release Build  (dvs-builder@host)", "595.71.05"),
        ("NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.104.05  Sat Aug 19 01:15:15 UTC 2023", "535.104.05"),
    ],
)
def test_nvidia_driver_version(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, line: str, version: str) -> None:
    """The driver version is read from the kernel module's version line, open or proprietary."""
    path = tmp_path / "version"
    path.write_text(line + "\nGCC version: gcc 12\n")
    monkeypatch.setattr(device_handler, "NVIDIA_DRIVER_FILE", path)
    assert nvidia_driver_version() == version


def test_no_driver_no_problem(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine without an NVIDIA driver and without CUDA has nothing to warn about."""
    monkeypatch.setattr(device_handler, "NVIDIA_DRIVER_FILE", tmp_path / "missing")
    with patch("torch.cuda.is_available", return_value=False):
        assert cuda_problem() is None


def test_driver_without_cuda_names_the_driver_and_the_build(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A loaded driver that PyTorch can't use is reported with the driver version and the build's CUDA version."""
    path = tmp_path / "version"
    path.write_text("NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.15  Tue Mar 5 2024\n")
    monkeypatch.setattr(device_handler, "NVIDIA_DRIVER_FILE", path)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    with patch("torch.cuda.is_available", return_value=False):
        problem = cuda_problem()
    assert problem is not None and "550.54.15" in problem and "CUDA 13.0" in problem and "580" in problem
    monkeypatch.setattr(torch.version, "cuda", None)
    with patch("torch.cuda.is_available", return_value=False):
        assert "CPU-only build" in (cuda_problem() or "")


def test_gpu_without_kernels_is_reported() -> None:
    """A GPU the build has no kernels for is named with its capability and the build's architectures."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("torch.cuda.get_arch_list", return_value=CU126_ARCHS),
        patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 5060 Ti"),
    ):
        problem = cuda_problem()
    assert problem is not None and "RTX 5060 Ti" in problem and "12.0" in problem and "cu130" in problem


def test_validate_logs_the_problem() -> None:
    """Device validation logs why the GPU can't be used before falling back to the CPU."""
    with (
        patch.object(device_handler, "cuda_problem", return_value="the reason"),
        patch.object(device_handler.logger, "warning") as warning,
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=False),
    ):
        config = DictConfig({"device": "auto", "mps": False, "force_cpu": False})
        validate_and_configure_device(config)
    assert warning.call_args_list[0].args == ("the reason",)
    assert config["force_cpu"] is True


@pytest.fixture
def gpu_without_kernels() -> Iterator[None]:
    """An RTX 5060 Ti under the CUDA 12.6 build: CUDA is available, but the build has no kernels for the GPU."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("torch.cuda.get_arch_list", return_value=CU126_ARCHS),
        patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 5060 Ti"),
        patch("torch.backends.mps.is_available", return_value=False),
    ):
        yield


@pytest.mark.usefixtures("gpu_without_kernels")
class TestGpuWithoutKernels:
    """A GPU the build has no kernels for counts as no CUDA, so runs fall back to the CPU instead of crashing.

    On such a GPU `torch.cuda.is_available()` is true and the first kernel fails with "no kernel image is
    available for execution on the device".
    """

    def test_cuda_is_not_usable(self) -> None:
        """Neither the capabilities nor the detected device offer CUDA."""
        assert not cuda_usable()
        assert get_device_capabilities() == {"cuda": False, "mps": False}
        assert detect_device() == "cpu"

    def test_validate_falls_back_to_the_cpu(self) -> None:
        """`device=auto` logs why the GPU can't be used and sets force_cpu."""
        config = DictConfig({"device": "auto", "mps": False, "force_cpu": False})
        with patch.object(device_handler.logger, "warning") as warning:
            validate_and_configure_device(config)
        assert "no kernels for the NVIDIA GeForce RTX 5060 Ti" in warning.call_args_list[0].args[0]
        assert config["force_cpu"] is True

    def test_requested_cuda_fails_with_the_reason(self) -> None:
        """`device=cuda` fails before the first kernel, naming the GPU and the build to install."""
        with pytest.raises(RuntimeError, match=r"device=cuda was requested.*no kernels for the NVIDIA GeForce RTX 5060 Ti.*cu130"):
            apply_requested_device(DictConfig({"device": "cuda"}))

    def test_mixed_precision_is_off(self) -> None:
        """Without a usable GPU the run is fp32, even before force_cpu is set."""
        assert mixed_precision(DictConfig({"precision": "fp16", "force_cpu": False})) == "no"


class TestMixedPrecision:
    """Test the mixed_precision function."""

    @pytest.mark.parametrize(
        ("cuda", "bf16", "config", "expected"),
        [
            (True, True, {"precision": "fp16", "force_cpu": False}, "fp16"),
            (True, True, {"precision": "bf16", "force_cpu": False}, "bf16"),
            (True, False, {"precision": "bf16", "force_cpu": False}, "fp16"),
            (True, True, {"precision": "fp32", "force_cpu": False}, "no"),
            (True, True, {"precision": "bf16", "force_cpu": True}, "no"),
            (False, False, {"precision": "fp16", "force_cpu": False}, "no"),
        ],
    )
    def test_mode(self, cuda: bool, bf16: bool, config: dict[str, Any], expected: str) -> None:
        """Mixed precision needs CUDA and an unforced device, bf16 falls back to fp16 without hardware support."""
        with patch("torch.cuda.is_available", return_value=cuda), patch("torch.cuda.is_bf16_supported", return_value=bf16):
            assert mixed_precision(DictConfig(config)) == expected

    @pytest.mark.parametrize("precision", ["fp8", "no", False])
    def test_an_unknown_precision_is_rejected(self, precision: Any) -> None:
        """A misspelt precision, or accelerate's own "no", fails instead of silently running in another precision."""
        with patch("torch.cuda.is_available", return_value=True), pytest.raises(ValueError, match="precision must be one of"):
            mixed_precision(DictConfig({"precision": precision, "force_cpu": False}))

    def test_the_replaced_fp16_flag_is_rejected(self) -> None:
        """A config that still sets `fp16` fails rather than having the flag ignored."""
        with pytest.raises(ValueError, match="replaced by `precision`"):
            mixed_precision(DictConfig({"fp16": False, "precision": "fp16", "force_cpu": False}))

    @pytest.mark.parametrize("missing", ["precision", "force_cpu"])
    def test_a_config_without_a_setting_fails(self, missing: str) -> None:
        """Both settings are declared in the base configs, so a config without one is an error, not a default."""
        config = {"precision": "fp16", "force_cpu": False}
        del config[missing]
        with patch("torch.cuda.is_available", return_value=False), pytest.raises(KeyError, match=missing):
            mixed_precision(DictConfig(config))


class TestApplyRequestedDevice:
    """Test the apply_requested_device function."""

    def test_auto_leaves_the_flags_alone(self) -> None:
        """`auto` keeps force_cpu and mps as configured."""
        settings = DictConfig({"device": "auto", "force_cpu": False})
        apply_requested_device(settings)
        assert settings.force_cpu is False

    def test_a_config_without_device_fails(self) -> None:
        """`device` is declared in the base configs, so a config without it is an error, not a default."""
        with pytest.raises(KeyError, match="device"):
            apply_requested_device(DictConfig({"force_cpu": False}))

    def test_cpu_forces_the_cpu(self) -> None:
        """`cpu` needs no hardware and sets force_cpu."""
        config = DictConfig({"device": "cpu", "force_cpu": False})
        apply_requested_device(config)
        assert config.force_cpu is True

    @patch("instanovo.utils.device_handler.get_device_capabilities", return_value={"cuda": True, "mps": False})
    def test_cuda_clears_force_cpu(self, mock_capabilities: MagicMock) -> None:
        """`cuda` on a machine with CUDA turns off force_cpu and mps."""
        config = DictConfig({"device": "cuda", "force_cpu": True, "mps": True})
        apply_requested_device(config)
        assert (config.force_cpu, config.mps) == (False, False)

    @patch("instanovo.utils.device_handler.get_device_capabilities", return_value={"cuda": False, "mps": False})
    def test_unavailable_device_fails(self, mock_capabilities: MagicMock) -> None:
        """A requested device that isn't there fails instead of quietly running elsewhere."""
        with pytest.raises(RuntimeError, match="device=cuda was requested"):
            apply_requested_device(DictConfig({"device": "cuda"}))

    def test_unknown_device_is_rejected(self) -> None:
        """A misspelt device fails."""
        with pytest.raises(ValueError, match="device must be one of"):
            apply_requested_device(DictConfig({"device": "gpu"}))


@pytest.mark.parametrize("config_fixture", ["instanovo_config", "instanovoplus_config"])
def test_mps_for_training_adds_no_force_fp32(config_fixture: str, request: pytest.FixtureRequest) -> None:
    """Selecting MPS for training works, although a training config has no `force_fp32`.

    Only inference reads `force_fp32`. A training config composed by Hydra takes no new keys, so
    setting it stopped training on Apple silicon with `Key 'force_fp32' is not in struct`.
    """
    config = request.getfixturevalue(config_fixture)
    assert OmegaConf.is_struct(config)
    assert "force_fp32" not in config

    apply_device_config(config, "mps")
    assert config["mps"]

    with patch.object(device_handler, "get_device_capabilities", return_value={"cuda": False, "mps": True}):
        validate_and_configure_device(config)
    assert config["mps"]
    assert "force_fp32" not in config
