from pathlib import Path
from typing import Any

import pytest
import torch

from scripts.average_checkpoints import average, main


def _ckpt(step: int, weight: float, counter: int = 0, config: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "state_dict": {"layer.weight": torch.full((2, 2), weight), "layer.counter": torch.tensor(counter)},
        "config": config or {"dim_model": 4},
        "residues": {"A": 71.03711},
        "epoch": 0,
        "global_step": step,
    }


def test_float_weights_are_averaged_and_the_rest_comes_from_the_latest() -> None:
    """Weights are the mean over all inputs, integer buffers and metadata follow the highest global_step."""
    result = average([_ckpt(300, 3.0, counter=3), _ckpt(100, 1.0, counter=1), _ckpt(200, 2.0, counter=2)])
    torch.testing.assert_close(result["state_dict"]["layer.weight"], torch.full((2, 2), 2.0))
    assert int(result["state_dict"]["layer.counter"]) == 3
    assert result["global_step"] == 300
    assert result["averaged_from"] == [100, 200, 300]


def test_checkpoints_from_different_runs_are_refused() -> None:
    """Different model configs, parameter names or shapes mean different runs."""
    with pytest.raises(ValueError, match="config"):
        average([_ckpt(1, 1.0), _ckpt(2, 2.0, config={"dim_model": 8})])
    other = _ckpt(2, 2.0)
    other["state_dict"]["extra"] = torch.zeros(1)
    with pytest.raises(ValueError, match="different parameters"):
        average([_ckpt(1, 1.0), other])
    wide = _ckpt(2, 2.0)
    wide["state_dict"]["layer.weight"] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="shapes"):
        average([_ckpt(1, 1.0), wide])


def test_cli_averages_the_last_n(tmp_path: Path) -> None:
    """--last N keeps the N latest checkpoints by global_step, whatever order they are given in."""
    paths = []
    for step, weight in ((300, 3.0), (100, 1.0), (200, 2.0)):
        path = tmp_path / f"model_step_{step}.ckpt"
        torch.save(_ckpt(step, weight), path)
        paths.append(str(path))
    out = tmp_path / "averaged.ckpt"
    main([str(out), *paths, "--last", "2"])
    result = torch.load(out, weights_only=True)
    torch.testing.assert_close(result["state_dict"]["layer.weight"], torch.full((2, 2), 2.5))
    assert result["averaged_from"] == [200, 300]
