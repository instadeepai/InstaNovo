"""A small InstaNovo+ model for tests that compile or copy it."""

from __future__ import annotations

from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus, MassSpectrumTransFusion, cosine_beta_schedule
from instanovo.utils.residues import ResidueSet

CONFIG_DIR = Path(__file__).parents[3] / "instanovo" / "configs"
SMALL = [
    "model.encoder_layers=1",
    "model.decoder_layers=2",
    "model.dim_model=32",
    "model.n_head=4",
    "model.dim_feedforward=64",
    "model.t_emb_dim=32",
    "model.cond_emb_dim=32",
    "model.cond_cross_attn_layers=[0]",
]


def small_instanovoplus() -> InstaNovoPlus:
    """The unit-test InstaNovo+ configuration at a few layers of width 32, with the same weights on every call."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="instanovoplus_unit_test", overrides=SMALL)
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
