"""Load InstaNovo checkpoints without unpickling arbitrary code."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.base import ContainerMetadata, Metadata, Node
from omegaconf.nodes import AnyNode
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


def _plain_dict(default_factory: Any = None) -> dict:
    """Stand-in for `collections.defaultdict` while unpickling.

    torch's weights-only unpickler only fills `dict`, `OrderedDict` and `Counter`, but OmegaConf
    stores a `defaultdict(dict)` resolver cache in every config node. The cache is unpickled as a
    plain dict and turned back into a `defaultdict(dict)` by `_restore_resolver_caches`.
    """
    return {}


# Everything a checkpoint may contain besides tensors: OmegaConf configs and built-in containers.
SAFE_GLOBALS: list[Any] = [
    DictConfig,
    ListConfig,
    ContainerMetadata,
    Metadata,
    AnyNode,
    Any,  # Only used for type hinting in omegaconf.
    dict,
    list,
    int,
    (_plain_dict, "collections.defaultdict"),
]


def _restore_resolver_caches(obj: Any, seen: set[int] | None = None) -> None:
    """Give every OmegaConf node in `obj` back its `defaultdict(dict)` resolver cache."""
    seen = set() if seen is None else seen
    if id(obj) in seen or isinstance(obj, torch.Tensor):
        return
    seen.add(id(obj))

    if isinstance(obj, Metadata):
        if not isinstance(obj.resolver_cache, defaultdict):
            obj.resolver_cache = defaultdict(dict, obj.resolver_cache)
    elif isinstance(obj, dict):
        for value in obj.values():
            _restore_resolver_caches(value, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _restore_resolver_caches(value, seen)
    elif isinstance(obj, Node):
        for value in vars(obj).values():
            _restore_resolver_caches(value, seen)


def load_checkpoint(path: str | os.PathLike, map_location: str | torch.device = "cpu") -> Any:
    """Load a checkpoint with `weights_only=True`, allowing the OmegaConf types InstaNovo saves.

    Args:
        path: Path to the checkpoint file.
        map_location: Device to map the tensors to.

    Returns:
        The unpickled checkpoint.
    """
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    _restore_resolver_caches(checkpoint)
    return checkpoint


def read_model_checkpoint(checkpoint: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, float], DictConfig]:
    """The weights, residues and config of a loaded checkpoint, whichever format saved it.

    Model loading (`InstaNovo.load`) and resuming training (`AccelerateDeNovoTrainer.load_model_state`) both read
    checkpoints through this, so a format they both accept is handled in one place:

    - the weights under `state_dict`, or under `model` (pre-release builds of the Accelerate trainer),
    - weights keys with the `model.` prefix of Lightning checkpoints, or the `_orig_mod.` prefix of a model trained with
      `torch.compile`, both removed,
    - the residues at the top level (v1.2.0 and later), or in the config (Lightning checkpoints: v1.0.0, v1.1.0 and
      phospho-v1.0.0),
    - the config as a `DictConfig` or a plain dict (released checkpoints).

    Args:
        checkpoint: A checkpoint as `load_checkpoint` returns it.

    Returns:
        The weights, the residues (token to mass) and the config.
    """
    config = checkpoint["config"] if isinstance(checkpoint["config"], DictConfig) else OmegaConf.create(checkpoint["config"])
    state = dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint["model"])
    consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
    if state and all(key.startswith("model.") for key in state):
        state = {key[len("model.") :]: value for key, value in state.items()}
    residues = dict(checkpoint["residues"]) if "residues" in checkpoint else dict(config["residues"])
    return state, residues, config
