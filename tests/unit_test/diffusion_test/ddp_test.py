"""InstaNovo+ training under DistributedDataParallel, on two CPU processes."""

from __future__ import annotations

import socket
from pathlib import Path

import torch
import torch.distributed.distributed_c10d as dist
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from torch import nn

from instanovo.diffusion.multinomial_diffusion import DiffusionLoss, InstaNovoPlus, MassSpectrumTransFusion, cosine_beta_schedule
from instanovo.diffusion.train import DiffusionTrainer
from instanovo.utils.residues import ResidueSet

CONFIG_DIR = Path(__file__).parents[3] / "instanovo" / "configs"


def _model() -> InstaNovoPlus:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="instanovoplus_unit_test")
    residue_set = ResidueSet(residue_masses=config.residues.residues)
    model_config = config.model
    with open_dict(model_config):
        model_config.vocab_size = len(residue_set)
    torch.manual_seed(0)
    return InstaNovoPlus(
        config=model_config,
        transition_model=MassSpectrumTransFusion(cfg=model_config, max_transcript_len=model_config.max_length),
        diffusion_schedule=cosine_beta_schedule(timesteps=model_config.time_steps),
        residue_set=residue_set,
    )


def _loss(loss_fn: DiffusionLoss, model: InstaNovoPlus, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    batch, n_peaks, length = 4, 20, model.config.max_length
    peptides = torch.randint(3, len(model.residue_set), (batch, length), generator=generator)
    peptides_mask = torch.zeros(batch, length, dtype=torch.bool)
    peptides_mask[:, 8:] = True
    peptides[peptides_mask] = model.residue_set.PAD_INDEX
    spectra = torch.rand(batch, n_peaks, 2, generator=generator) * torch.tensor([1500.0, 1.0])
    return loss_fn(
        peptides,
        spectra=spectra,
        spectra_padding_mask=torch.zeros(batch, n_peaks, dtype=torch.bool),
        precursors=torch.tensor([[1200.0, 2.0, 601.0]] * batch),
        x_padding_mask=peptides_mask,
    )


def _gradient(parameter: nn.Parameter) -> torch.Tensor:
    assert parameter.grad is not None
    return parameter.grad


def _train_step(rank: int, port: int, results: dict[int, tuple[bool, float]]) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        wrapped = nn.parallel.DistributedDataParallel(_model(), find_unused_parameters=DiffusionTrainer.ddp_find_unused_parameters)
        loss_fn = DiffusionLoss(model=wrapped)
        torch.manual_seed(rank)  # each rank samples its own time steps
        _loss(loss_fn, wrapped.module, seed=rank).backward()
        gradients = torch.cat([_gradient(parameter).flatten() for parameter in wrapped.parameters()])
        # Compared here, so only two numbers go back through the manager, not tensors in shared memory.
        both = [torch.zeros_like(gradients) for _ in range(2)]
        dist.all_gather(both, gradients)
        results[rank] = (torch.allclose(both[0], both[1]), gradients.abs().sum().item())
    finally:
        dist.destroy_process_group()


def test_every_parameter_gets_a_gradient() -> None:
    """Each step gives every parameter a gradient, which DDP without a search for unused parameters needs."""
    model = _model()
    for seed in range(3):
        model.zero_grad()
        _loss(DiffusionLoss(model=model), model, seed=seed).backward()
        assert [name for name, parameter in model.named_parameters() if parameter.grad is None] == []


def test_distributed_step_averages_the_gradients() -> None:
    """Two processes with different batches run a backward pass and end with the same, averaged gradients."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_train_step, args=(port, results), nprocs=2)
        outcome = dict(results)

    assert outcome[0][0] and outcome[1][0], "gradients differ between the processes"
    assert outcome[0][1] > 0
