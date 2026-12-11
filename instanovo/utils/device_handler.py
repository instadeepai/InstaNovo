import re
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

NVIDIA_DRIVER_FILE = Path("/proc/driver/nvidia/version")
INSTALL_GUIDE = "https://instadeepai.github.io/InstaNovo/tutorials/getting_started#installation"


def nvidia_driver_version() -> str | None:
    """The version of the NVIDIA kernel driver (Linux), or None when no NVIDIA driver is loaded."""
    try:
        text = NVIDIA_DRIVER_FILE.read_text()
    except OSError:
        return None
    match = re.search(r"Kernel Module(?: for \S+)?\s+(\d+(?:\.\d+)+)", text)
    return match.group(1) if match else "of unknown version"


def build_supports(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Whether a PyTorch build with kernels for ``arch_list`` runs on a GPU of compute ``capability``.

    Kernels built for ``sm_XY`` run on GPUs of major version X and minor version Y or above, PTX (``compute_XY``)
    is compiled for any GPU of capability XY or above.
    """
    major, minor = capability
    for arch in arch_list:
        match = re.fullmatch(r"(sm|compute)_(\d+)(\d)a?", arch)
        if not match:
            continue
        kind, arch_major, arch_minor = match.group(1), int(match.group(2)), int(match.group(3))
        if kind == "sm" and arch_major == major and arch_minor <= minor:
            return True
        if kind == "compute" and (arch_major, arch_minor) <= (major, minor):
            return True
    return False


def unsupported_gpu() -> tuple[str, tuple[int, int], list[str]] | None:
    """The name, compute capability and the build's architectures when PyTorch has no kernels for the GPU, else None.

    Call it only when ``torch.cuda.is_available()``.
    """
    try:
        capability = torch.cuda.get_device_capability(0)
        arch_list = torch.cuda.get_arch_list()
        name = torch.cuda.get_device_name(0)
    except (AssertionError, RuntimeError):
        return None
    if arch_list and not build_supports(capability, arch_list):
        return name, capability, arch_list
    return None


def cuda_usable() -> bool:
    """Whether PyTorch can run on the NVIDIA GPU: CUDA is available and the build has kernels for the GPU.

    ``torch.cuda.is_available()`` is also true for a GPU the build has no kernels for, such as a Blackwell GPU
    under a CUDA 12.6 build. The first kernel launched on it fails with "no kernel image is available".
    """
    return torch.cuda.is_available() and unsupported_gpu() is None


def cuda_problem() -> str | None:
    """Why PyTorch can't use the NVIDIA GPU of this machine, or None when it can or there is none."""
    if not torch.cuda.is_available():
        driver = nvidia_driver_version()
        if driver is None:
            return None
        if torch.version.cuda is None:
            return (
                f"An NVIDIA GPU driver ({driver}) is loaded, but PyTorch {torch.__version__} is a CPU-only build. "
                f"Install a CUDA build of PyTorch to use the GPU: {INSTALL_GUIDE}"
            )
        return (
            f"An NVIDIA GPU driver ({driver}) is loaded, but PyTorch {torch.__version__}, built for CUDA "
            f"{torch.version.cuda}, can't use it. The driver may be too old for this build: CUDA 13 builds need driver "
            f"580 or newer, CUDA 12 builds 525 or newer. Install the PyTorch build that matches your driver: {INSTALL_GUIDE}"
        )
    unsupported = unsupported_gpu()
    if unsupported:
        name, capability, arch_list = unsupported
        return (
            f"PyTorch {torch.__version__} has no kernels for the {name} (compute capability "
            f"{capability[0]}.{capability[1]}); it was built for {', '.join(arch_list)}. Install a build for a newer "
            f"CUDA version (the cu130 extra, for example): {INSTALL_GUIDE}"
        )
    return None


def get_device_capabilities() -> dict[str, bool]:
    """Check device capabilities.

    CUDA counts as available only when the PyTorch build has kernels for the GPU, see `cuda_usable`.

    Returns:
        Dict containing availability flags for different device types.
    """
    return {
        "cuda": cuda_usable(),
        "mps": torch.backends.mps.is_available(),
    }


def detect_device() -> str:
    """Detect the best available device for computation.

    Returns:
        The selected device ('cpu', 'cuda', 'mps').
    """
    capabilities = get_device_capabilities()

    if capabilities["cuda"]:
        return "cuda"
    elif capabilities["mps"]:
        return "mps"
    else:
        return "cpu"


def get_device_config_updates(device: str) -> dict[str, Any]:
    """Get configuration updates needed for the specified device.

    Args:
        device: The device type ('cpu', 'cuda', 'mps').

    Returns:
        Dict containing configuration updates for the device.
    """
    config_updates: dict[str, Any] = {}

    if device == "cuda":
        config_updates.update(
            {
                "mps": False,
                "force_cpu": False,
            }
        )
    elif device == "mps":
        config_updates.update(
            {
                "mps": True,
                "force_fp32": True,
                "force_cpu": False,
            }
        )
        config_updates["model"] = {"peak_embedding_dtype": "float32"}
    elif device == "cpu":
        config_updates["force_cpu"] = True
    else:
        raise ValueError(f"Unknown device: {device}, no configuration updates applied.")

    return config_updates


def _force_fp32(config: DictConfig) -> None:
    """Set ``force_fp32``, which makes inference decode in float32.

    Only inference reads it. A training config has no such key and, composed by Hydra, takes no new
    keys, so a closed config without it is left as it is.

    Args:
        config: The configuration object to update.
    """
    if "force_fp32" in config or not OmegaConf.is_struct(config):
        config["force_fp32"] = True


def apply_device_config(config: DictConfig, device: str | None = None) -> str:
    """Apply device-specific configuration to the provided config.

    Args:
        config: The configuration object to update.
        device: Optional device to use. If None, will auto-detect.

    Returns:
        The device that was applied.
    """
    if device is None:
        device = detect_device()

    config_updates = get_device_config_updates(device)

    for key, value in config_updates.items():
        if key == "model" and isinstance(value, dict):
            if "model" in config:
                for model_key, model_value in value.items():
                    config["model"][model_key] = model_value
        elif key == "force_fp32":
            _force_fp32(config)
        else:
            config[key] = value

    return device


DEVICES = ("auto", "cuda", "mps", "cpu")


def apply_requested_device(config: DictConfig) -> None:
    """Apply the config's ``device`` setting to ``force_cpu`` and ``mps``.

    ``auto`` leaves them as they are. ``cuda``, ``mps`` and ``cpu`` select that device, and
    fail when it isn't available rather than falling back to another.

    Args:
        config: The configuration object to update.
    """
    device = config["device"]
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    if device == "auto":
        return
    if device != "cpu" and not get_device_capabilities()[device]:
        message = f"device={device} was requested, but {device} is not available on this machine. Use device=auto or cpu."
        problem = cuda_problem() if device == "cuda" else None
        raise RuntimeError(f"{message} {problem}" if problem else message)
    apply_device_config(config, device)


def validate_and_configure_device(config: DictConfig) -> None:
    """Validate device configuration and apply necessary updates.

    Args:
        config: The configuration object to validate and update.
    """
    apply_requested_device(config)
    capabilities = get_device_capabilities()

    problem = cuda_problem()
    if problem:
        logger.warning(problem)

    if capabilities["mps"] and not config.get("mps", False):
        logger.warning(
            "The Metal Performance Shaders (MPS) backend for Apple silicon devices is available, but not requested. "
            "See https://developer.apple.com/documentation/metalperformanceshaders for more information. "
            "Please set 'mps' to True in the configuration if you would like to use MPS."
        )

    if config.get("mps", False):
        if not capabilities["mps"]:
            logger.warning("MPS is not available, setting mps to False.")
            config["mps"] = False
        elif config["force_cpu"]:
            logger.warning("Force CPU is set to True, setting mps to False.")
            config["mps"] = False
        else:
            logger.info("MPS is set to True, forcing fp32. Note that performance on MPS may differ to performance on CUDA.")
            _force_fp32(config)

    elif not config["force_cpu"] and not capabilities["cuda"]:
        logger.warning("CUDA is not available, setting force_cpu to True.")
        config["force_cpu"] = True


PRECISIONS = ("fp16", "bf16", "fp32")


def mixed_precision(config: DictConfig) -> str:
    """The accelerate mixed-precision mode for a config's ``precision`` setting.

    ``precision`` is ``fp16``, ``bf16`` or ``fp32``. Mixed precision needs CUDA, so without it, or with
    ``force_cpu``, the run is fp32. ``bf16`` needs an Ampere or newer GPU, on older ones it falls back to
    ``fp16`` with a warning.

    Args:
        config: The training or inference configuration, after `validate_and_configure_device`.

    Returns:
        str: The mode accelerate takes: ``"fp16"``, ``"bf16"``, or ``"no"`` for fp32.

    Raises:
        ValueError: If ``precision`` is not one of `PRECISIONS`, or the config sets the ``fp16`` flag
            that ``precision`` replaces.
    """
    if "fp16" in config:
        raise ValueError("`fp16` is replaced by `precision`: set it to fp16, bf16 or fp32 instead.")
    precision, force_cpu = config["precision"], config["force_cpu"]
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")

    if precision == "fp32" or not cuda_usable() or force_cpu:
        mode = "no"
    elif precision == "bf16" and not torch.cuda.is_bf16_supported():
        logger.warning("bf16 needs an Ampere or newer GPU, which this one is not, using fp16 instead.")
        mode = "fp16"
    else:
        mode = precision
    logger.info(f"Mixed precision: {mode}")
    return mode


def check_device(config: DictConfig | None = None) -> str:
    """Legacy function for backward compatibility.

    Args:
        config: Optional configuration object to update.

    Returns:
        The selected device.
    """
    if config is not None:
        return apply_device_config(config)
    else:
        return detect_device()
