"""Average the weights of several checkpoints from one training run into one checkpoint.

Usage:
    python scripts/average_checkpoints.py OUTPUT CHECKPOINT [CHECKPOINT ...] [--last N]

Run training with ``keep_model_every_interval=True`` to keep a checkpoint at every ``checkpoint_interval``, then average
the last few. The inputs must come from the same run: same parameter names and shapes, same model config and residues.
Floating-point tensors are averaged with equal weights, anything else (integer buffers) and the metadata are taken
from the checkpoint with the highest ``global_step``. The output records which checkpoints went in under
``averaged_from``. Paths may be local or ``s3://``.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Any

import torch

from instanovo.utils.checkpoint import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("average_checkpoints")


def _local(path: str, tmp: Path) -> str:
    """A local copy of an ``s3://`` path, or the path itself."""
    if not path.startswith("s3://"):
        return path
    from instanovo.utils.s3 import S3FileHandler

    local = str(tmp / f"{len(list(tmp.iterdir()))}_{Path(path).name}")
    S3FileHandler().download(path, local)
    return local


def average(checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """The checkpoint with the highest global_step, with its floating-point weights replaced by the mean over all."""
    if not checkpoints:
        raise ValueError("No checkpoints to average")
    ordered = sorted(checkpoints, key=lambda c: int(c.get("global_step", 0)))
    last = ordered[-1]
    keys = set(last["state_dict"])
    for ckpt in ordered[:-1]:
        if set(ckpt["state_dict"]) != keys:
            raise ValueError("Checkpoints have different parameters, they must come from the same run")
        for name in ("config", "residues"):
            if ckpt.get(name) != last.get(name):
                raise ValueError(f"Checkpoints differ in {name}; they must come from the same run")
    state: dict[str, torch.Tensor] = {}
    for key, tensor in last["state_dict"].items():
        tensors = [c["state_dict"][key] for c in ordered]
        if any(t.shape != tensor.shape for t in tensors):
            raise ValueError(f"{key} has different shapes across checkpoints")
        if tensor.is_floating_point():
            state[key] = torch.stack([t.double() for t in tensors]).mean(dim=0).to(tensor.dtype)
        else:
            state[key] = tensor.clone()
    return {**last, "state_dict": state, "averaged_from": [int(c.get("global_step", 0)) for c in ordered]}


def main(argv: list[str] | None = None) -> None:
    """Average the given checkpoints and write the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="where to write the averaged checkpoint (local or s3://)")
    parser.add_argument("checkpoints", nargs="+", help="checkpoints of one run (local or s3://)")
    parser.add_argument("--last", type=int, default=None, help="average only the N with the highest global_step")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        loaded = []
        for path in args.checkpoints:
            ckpt = load_checkpoint(_local(path, Path(tmp)))
            loaded.append(ckpt)
            logger.info(f"Loaded {path} (step {ckpt.get('global_step')})")
        if args.last is not None:
            loaded = sorted(loaded, key=lambda c: int(c.get("global_step", 0)))[-args.last :]
        result = average(loaded)
        target = args.output if not args.output.startswith("s3://") else str(Path(tmp) / Path(args.output).name)
        torch.save(result, target)
        if args.output.startswith("s3://"):
            from instanovo.utils.s3 import S3FileHandler

            S3FileHandler().upload(target, args.output)
    logger.info(f"Averaged steps {result['averaged_from']} into {args.output}")


if __name__ == "__main__":
    main()
