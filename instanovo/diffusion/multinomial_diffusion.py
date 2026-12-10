from __future__ import annotations

import math
import os
import shutil
import tempfile
from typing import Any, cast

import torch
from jaxtyping import Float, Integer
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn
from torch.distributions import Categorical
from torch.nn.functional import log_softmax, one_hot
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from instanovo.__init__ import console
from instanovo.diffusion.model import MassSpectrumTransFusion
from instanovo.transformer.model import IncompleteCheckpointError, load_checkpoint_state, rename_legacy_config_keys
from instanovo.types import DiffusionSchedule, Peptide, ResidueLogProbabilities, TimeStep
from instanovo.utils.checkpoint import load_checkpoint
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.pretrained import get_pretrained, load_remote, model_entry
from instanovo.utils.residues import ResidueSet
from instanovo.utils.s3 import S3FileHandler

MODEL_TYPE = "diffusion"

logger = ColorLog(console, __name__).logger


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> DiffusionSchedule:
    """Cosine schedule as proposed in https://arxiv.org/abs/2102.09672 .

    Returns alpha parameters, NOT Beta
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
    alphas = torch.clamp(alphas, 0.001, 1.0)
    return torch.sqrt(alphas)


class InstaNovoPlus(nn.Module):
    r"""This class implements Multinomial Diffusion as described in Hoogeboom et al. 2021.

    Args:
        config:
            The model configuration. This should have keys:
                - 'name': the model name identifier.
                - 'time_steps': the number of time steps in the diffusion process
                - 'max_length': the maximum sequence for the model
                - 'device': the device where the `Pytorch` model should be
                            loaded e.g. `cpu`, `cuda:0` etc.
                - 'vocab_size': the number of tokens in the residue set, special tokens included
                - 'transition_model': the `DictConfig` for the transition model

            This information is necessary for saving and loading the model.

        transition_model:
            The model that predictions the initial sequence given
            the sequence sampled the current time step and the
            sequence sampled the previous time step. This is
            just a sequence tagging model.

        diffusion_schedule:
            The sequence of diffusion probabilities. Note
            that `diffusion_schedule[t]` is \alpha_t in
            the paper's terminology, not \beta_t.

        residue_set:
            The residue vocabulary. This holds a mapping between
            residues and indices and residue masses.
    """

    config_path: str
    schedule_path: str
    checkpoint_path: str

    diffusion_schedule: torch.Tensor
    diffusion_schedule_complement: torch.Tensor
    cumulative_schedule: torch.Tensor
    cumulative_schedule_complement: torch.Tensor

    # The checkpoint file or directory `load` read the model from, if any.
    loaded_from: str | None = None

    def __init__(
        self,
        config: DictConfig,
        transition_model: nn.Module,
        diffusion_schedule: DiffusionSchedule,
        residue_set: ResidueSet,
    ) -> None:
        super().__init__()
        self.config = config
        self.time_steps = config.time_steps
        self.residue_set = residue_set
        self.transition_model = transition_model
        # Set by `load`: model keys the checkpoint did not supply, and checkpoint keys the model lacks.
        self.missing_state_keys: set[str] = set()
        self.unexpected_state_keys: set[str] = set()
        self.register_buffer("diffusion_schedule", torch.log(diffusion_schedule))
        self.register_buffer("diffusion_schedule_complement", torch.log(1 - diffusion_schedule))
        self.register_buffer("cumulative_schedule", torch.cumsum(self.diffusion_schedule, -1))
        self.register_buffer(
            "cumulative_schedule_complement",
            torch.log(1 - torch.exp(self.cumulative_schedule)),
        )

    def checkpoint_state(self) -> dict[str, Any]:
        """The model's checkpoint contents, as `load` reads them and the trainer writes them."""
        return {
            "state_dict": self.state_dict(),
            "diffusion_schedule": torch.exp(self.diffusion_schedule).tolist(),
            "config": OmegaConf.to_container(self.config),
            "residues": self.residue_set.residue_masses,
        }

    def save(
        self,
        path: str,
        ckpt_details: str,
        overwrite: bool = False,
        temp_dir: str | None = None,
    ) -> None:
        """Save the model as a single checkpoint file that `load` reads.

        Under AIchor, or when `path` is an `s3://` URI, the file is uploaded to S3:
        under AIchor to `S3FileHandler.convert_to_s3_output` of the destination.

        Args:
            path:
                Directory to save the checkpoint in.

            ckpt_details:
                File name of the checkpoint within `path`.

            overwrite:
                Whether to replace an existing file or directory at the
                destination. Defaults to False.

            temp_dir:
                Directory to write the file in first. When it is uploaded,
                the destination gets no local copy, otherwise the file is
                moved to the destination. Defaults to None.

        Raises:
            FileExistsError: If `overwrite` is `False` and the destination exists locally.
        """
        destination = os.path.join(path, ckpt_details)
        s3_destination = destination if destination.startswith("s3://") else S3FileHandler.convert_to_s3_output(destination)
        upload = s3_destination.startswith("s3://")
        if upload and not S3FileHandler.s3_enabled():
            raise ValueError(f"Cannot upload the checkpoint to {s3_destination}: AWS_ENDPOINT_URL is not set.")
        keep_local = not destination.startswith("s3://") and not (upload and temp_dir is not None)

        if keep_local:
            if os.path.exists(destination):
                if not overwrite:
                    raise FileExistsError(f"{destination} already exists; pass overwrite=True to replace it.")
                if os.path.isdir(destination):
                    shutil.rmtree(destination)
            if os.path.dirname(destination):
                os.makedirs(os.path.dirname(destination), exist_ok=True)
        if temp_dir is not None:
            os.makedirs(temp_dir, exist_ok=True)

        with tempfile.TemporaryDirectory() as scratch_dir:
            if keep_local and temp_dir is None:
                write_path = destination
            else:
                write_path = os.path.join(temp_dir or scratch_dir, os.path.basename(destination))
            torch.save(self.checkpoint_state(), write_path)

            if upload:
                S3FileHandler(verbose=False).upload(write_path, s3_destination)
            if keep_local and write_path != destination:
                shutil.move(write_path, destination)

    @classmethod
    def load(cls, path: str, override_config: DictConfig | dict | None = None, strict: bool = True) -> tuple[InstaNovoPlus, DictConfig]:
        """Load a saved model.

        Args:
            path:
                Path to model checkpoint file or directory where model is saved.
            override_config: Optional override config values with a DictConfig or dict, defaults to None.
            strict: Refuse a checkpoint whose keys don't match the model's, defaults to True. When False,
                the mismatched keys are recorded in `missing_state_keys` and `unexpected_state_keys`.

        Returns:
            (InstaNovoPlus, DictConfig): The loaded model and config.

        Raises:
            IncompleteCheckpointError: If `strict` and the checkpoint's keys don't match the model's.
        """
        # The checkpoint's residues, which only the current single-file format stores.
        residues: dict[str, float] | None = None
        if os.path.isdir(path):
            # Load config
            cls.config_path = os.path.join(path, "config.yaml")
            config = cast(DictConfig, OmegaConf.load(cls.config_path))
            rename_legacy_config_keys(config)
            if override_config is not None:
                with open_dict(config):
                    config.update(override_config)

            cls.schedule_path = os.path.join(path, "diffusion_schedule.pt")
            diffusion_schedule = torch.load(cls.schedule_path, map_location=torch.device("cpu"), weights_only=True)

            cls.checkpoint_path = os.path.join(path, "transition_model.ckpt")
            transition_model_state = torch.load(cls.checkpoint_path, map_location=torch.device("cpu"), weights_only=True)
        else:
            # Load model from checkpoint file
            try:
                model_data = load_checkpoint(path)
            except Exception as e:
                raise ValueError(f"Failed to load model from {path}: {str(e)}") from e

            config = cast(DictConfig, OmegaConf.create(model_data["config"]))
            rename_legacy_config_keys(config)
            if override_config is not None:
                with open_dict(config):
                    config.update(override_config)

            diffusion_schedule = torch.tensor(model_data["diffusion_schedule"])
            if "transition_model" in model_data:
                transition_model_state = model_data["transition_model"]
            else:
                transition_model_state = model_data["state_dict"]
                residues = model_data["residues"]

        if residues is None:
            # Load residues
            residue_set = ResidueSet(
                residue_masses=config["residues"],
                residue_remapping=config["residue_remapping"],
            )

            # Load transition model
            transition_model = MassSpectrumTransFusion(
                config,
                config.max_length,
            )
            missing, unexpected = load_checkpoint_state(transition_model, transition_model_state, path, strict=strict)

            model = cls(
                config=config,
                transition_model=transition_model,
                diffusion_schedule=diffusion_schedule,
                residue_set=residue_set,
            )
            model.missing_state_keys = {f"transition_model.{key}" for key in missing}
            model.unexpected_state_keys = {f"transition_model.{key}" for key in unexpected}
            model.loaded_from = path
            return model, config
        else:
            residue_set = ResidueSet(
                residue_masses=residues,
            )
            transition_model = MassSpectrumTransFusion(
                config,
                config.max_length,
            )

            model = cls(
                config=config,
                transition_model=transition_model,
                diffusion_schedule=diffusion_schedule,
                residue_set=residue_set,
            )
            # A model trained with torch.compile saved every key with an `_orig_mod.` prefix.
            consume_prefix_in_state_dict_if_present(transition_model_state, "_orig_mod.")
            model.missing_state_keys, model.unexpected_state_keys = load_checkpoint_state(model, transition_model_state, path, strict=strict)
            model.loaded_from = path

            return model, config

    @staticmethod
    def get_pretrained() -> list[str]:
        """Get a list of pretrained model ids."""
        return get_pretrained(MODEL_TYPE)

    @classmethod
    def from_pretrained(
        cls, model_id: str, override_config: DictConfig | dict | None = None, strict: bool = True
    ) -> tuple[InstaNovoPlus, DictConfig]:
        """Download and load by model id or model path.

        `strict` refuses a checkpoint whose keys don't match the model's, see `load`.
        """
        # Check if model_id is a local directory
        expected_files = ["config.yaml", "diffusion_schedule.pt", "transition_model.ckpt"]
        if os.path.isdir(model_id):
            if all(os.path.exists(os.path.join(model_id, fn)) for fn in expected_files):
                return cls.load(model_id, override_config=override_config, strict=strict)
            else:
                missing_files = [fn for fn in expected_files if not os.path.exists(os.path.join(model_id, fn))]
                raise FileNotFoundError(f"InstaNovo+ model directory {model_id} is missing the expected file(s): {', '.join(missing_files)}.")
        elif os.path.exists(model_id):
            return cls.load(model_id, override_config=override_config, strict=strict)

        model_info = model_entry(MODEL_TYPE, model_id)

        if "remote" in model_info:
            return load_remote(
                model_id,
                model_info,
                lambda path: cls.load(path, override_config=override_config, strict=strict),
                # A download that loads but doesn't match the model is not corrupted, so it isn't refetched.
                not_corrupt=(IncompleteCheckpointError,),
            )

        elif "local" in model_info:
            instanovo_plus_model = model_info["local"]
            if os.path.isdir(instanovo_plus_model):
                if all(os.path.exists(os.path.join(instanovo_plus_model, fn)) for fn in expected_files):
                    logger.info(f"Loading model {model_id} (local)")
                    return cls.load(instanovo_plus_model, override_config=override_config, strict=strict)
                else:
                    missing_files = [fn for fn in expected_files if not os.path.exists(os.path.join(instanovo_plus_model, fn))]
                    raise FileNotFoundError(
                        f"InstaNovo+ model directory {instanovo_plus_model} is missing the expected file(s): {', '.join(missing_files)}."
                    )
            elif os.path.exists(instanovo_plus_model):
                return cls.load(instanovo_plus_model, override_config=override_config, strict=strict)
            else:
                raise ValueError(
                    f"Local model path '{instanovo_plus_model}' must exist, be a directory and containing the files {', '.join(expected_files)}."
                )
        else:
            raise ValueError(f"Model {model_id} does not have a valid 'remote', 'local' entry in models.json")

    def mixture_categorical(
        self,
        log_x: Float[ResidueLogProbabilities, "batch token"],
        log_alpha: float | Float[torch.Tensor, "..."],
        log_alpha_complement: Float[torch.Tensor, "..."],
    ) -> Float[ResidueLogProbabilities, "batch token"]:
        """A categorical mixture between a base distribution and a uniform distribution.

        Args:
            log_x:
                The base distribution.

            log_alpha:
                The log of the mixture weight, as a number or a tensor broadcastable to `log_x`.

            log_alpha_complement:
                The log of 1 minus the mixture weight, as a tensor broadcastable to `log_x`.

        Returns:
            The log-probabilities of the mixture.
        """
        return torch.logaddexp(
            log_x + log_alpha,
            log_alpha_complement - math.log(len(self.residue_set)),
        )

    def forward(
        self,
        log_x_t: Float[ResidueLogProbabilities, "batch token"],
        log_x_0: Float[ResidueLogProbabilities, "batch token"],
        t: Integer[TimeStep, " batch"],
    ) -> Float[ResidueLogProbabilities, "batch token"]:
        """Calculate the log-posterior of `t-1`-th process values given the 0-th and t-th values.

        Args:
            log_x_t:
                The log one-hot representation of the process values at the `t`-th time step.

            log_x_0:
                The log one-hot representation of the process values at the `t`-th time step.
            t:
                The time step of each sequence.

        Returns:
            The log-posterior probabilities of the process values at the `t-1`-th
            time step given the values at the 0-th and `t`-th time step
            i.e. q( x_{t-1} | x_{t}, x_0 ).
        """
        log_prior = self.mixture_categorical(
            log_x=log_x_0,
            log_alpha=self.cumulative_schedule[t - 1].unsqueeze(-1).unsqueeze(-1),
            log_alpha_complement=self.cumulative_schedule_complement[t - 1].unsqueeze(-1).unsqueeze(-1),
        )
        log_likelihood = self.mixture_categorical(
            log_x=log_x_t,
            log_alpha=self.diffusion_schedule[t].unsqueeze(-1).unsqueeze(-1),
            log_alpha_complement=self.diffusion_schedule_complement[t].unsqueeze(-1).unsqueeze(-1),
        )
        t_mask = (t == 0).unsqueeze(-1).unsqueeze(-1).expand_as(log_x_0)
        prior_term = torch.where(t_mask, log_x_0, log_prior)
        logits = log_likelihood + prior_term
        return torch.log_softmax(logits, -1)

    def reverse_distribution(
        self,
        x_t: Integer[Peptide, " batch"],
        time: Integer[TimeStep, " batch"],
        x_0_mask: Float[torch.Tensor, "token residue"] | None = None,
        **kwargs: Any,
    ) -> Float[ResidueLogProbabilities, "batch token"]:
        """Calculate the reverse transition distribution of the diffusion process.

        Args:
            x_t:
                The values at the `t`-th time step of the reverse process.

            time:
                The time step of each sequence.

            x_0_mask:
                Added to the model's log-probabilities of the clean sequence before the posterior is
                formed: 0 where a residue is allowed at a position, -inf where it is not. The noise
                is left as in training, and the sample drawn at `t=0` takes these log-probabilities
                directly, so it contains no forbidden residue.

            **kwargs:
                The conditioning passed on to the transition model: the spectra, their
                padding mask, the precursors and the peptide padding mask.

        Returns:
            The log-probabilities of values for the `t-1`-th time step given
            values at the `t`-th time step i.e. `log p( x_{t-1} | x_{t} )`.
        """
        log_x_0 = log_softmax(self.transition_model(x_t, t=time, **kwargs), dim=-1)
        if x_0_mask is not None:
            # The mask is -inf for forbidden residues and 0 elsewhere: adding it sends their log-probability
            # to -inf, and log_softmax over the residue axis renormalises the rest.
            log_x_0 = log_softmax(log_x_0 + x_0_mask.to(log_x_0.device, log_x_0.dtype), dim=-1)
        return self.forward(log_x_t=torch.log(one_hot(x_t, len(self.residue_set))), log_x_0=log_x_0, t=time)


class DiffusionLoss(nn.Module):
    """Holds logic for calculating the diffusion loss.

    Args:
        model:
            The multinomial diffusion class, or the module `torch.compile` wraps it in.
    """

    def __init__(self, model: InstaNovoPlus | nn.Module) -> None:
        super().__init__()
        self.model = model

        self.base_model = cast(InstaNovoPlus, model.module if hasattr(model, "module") else model)

        self.time_steps = self.base_model.time_steps

    @staticmethod
    def kl_divergence(
        log_probs_first: Float[ResidueLogProbabilities, "..."],
        log_probs_second: Float[ResidueLogProbabilities, "..."],
    ) -> Float[torch.Tensor, "..."]:
        """Calculate the Kullback-Liebler divergence between two multinomial distributions.

        Args:
            log_probs_first:
                 The log-probabilities of the base distribution.

            log_probs_second:
                 The log-probabilities of the comparison distribution.

        Returns:
            The KL-divergence averaged over all but the final dimension.
        """
        return (torch.exp(log_probs_first) * (log_probs_first - log_probs_second)).sum(-1).sum(-1)

    def forward(self, x_0: Integer[Peptide, " batch"], **kwargs: Any) -> Float[torch.Tensor, ""]:
        """Calculate a single Monte Carlo estimate of the multinomial diffusion loss (-ELBO).

        Args:
            x_0:
                A batch of padded sequences.

            **kwargs:
                The conditioning passed on to the transition model, as for
                `InstaNovoPlus.reverse_distribution`.

        Returns:
            The loss estimate.
        """
        # 1. Sample time step
        t = torch.randint(0, self.time_steps - 1, (x_0.shape[0],)).to(x_0.device)

        # 2. Compute L_t
        loss = self._compute_loss(t=t, x_0=x_0, **kwargs).mean()

        # 3. Calculate prior KL term
        log_x_0 = torch.log(one_hot(x_0, num_classes=len(self.base_model.residue_set)))
        final_log_probs = self.base_model.mixture_categorical(
            log_x=log_x_0,
            log_alpha=self.base_model.cumulative_schedule[self.time_steps - 1].unsqueeze(-1).unsqueeze(-1),
            log_alpha_complement=self.base_model.cumulative_schedule_complement[self.time_steps - 1].unsqueeze(-1).unsqueeze(-1),
        )
        uniform_log_probs = torch.log(torch.ones_like(final_log_probs) / len(self.base_model.residue_set))
        kl_loss = self.kl_divergence(final_log_probs, uniform_log_probs).mean()
        return loss + kl_loss

    def _compute_loss(
        self,
        x_0: Integer[Peptide, " batch"],
        t: Integer[TimeStep, " batch"],
        **kwargs: Any,
    ) -> Float[torch.Tensor, " batch"]:
        # 1. sample x_{t+1}
        log_x_0 = torch.log(one_hot(x_0, num_classes=len(self.base_model.residue_set)))
        log_probs = self.base_model.mixture_categorical(
            log_x=log_x_0,
            log_alpha=self.base_model.cumulative_schedule[t].unsqueeze(-1).unsqueeze(-1),
            log_alpha_complement=self.base_model.cumulative_schedule_complement[t].unsqueeze(-1).unsqueeze(-1),
        )
        x_next = Categorical(logits=log_probs).sample()

        # 2. Calculate loss
        log_dist = self.base_model.reverse_distribution(x_t=x_next, time=t, **kwargs)

        nll_loss = -(one_hot(x_0, num_classes=len(self.base_model.residue_set)) * log_dist).sum(-1).sum(-1)

        log_posterior = self.model(log_x_0=log_x_0, log_x_t=torch.log(one_hot(x_next, log_probs.size(-1))), t=t)
        denoising_loss = self.kl_divergence(log_posterior, log_dist)
        loss = torch.where(t == 0, nll_loss, denoising_loss)
        return loss
