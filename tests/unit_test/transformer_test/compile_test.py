import copy
from unittest.mock import patch

import pytest
import torch
from omegaconf import DictConfig, open_dict

from instanovo.transformer.train import TransformerTrainer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the trainer compiles only on a GPU")
@patch.dict("os.environ")
def test_compiled_model_trains_on_peptides_of_different_lengths(instanovo_config: DictConfig) -> None:
    """A new peptide length makes Inductor recompile with dynamic shapes, which failed on some GPUs."""
    import os

    os.environ.pop("TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION", None)
    config = copy.deepcopy(instanovo_config)
    with open_dict(config):
        config["compile_model"] = True
        config["mlflow_enabled"] = False  # Only train() closes the MLflow run.
        config["model"]["dropout"] = 0.1  # As in the base model, without dropout the failing kernel is not generated.
    trainer = TransformerTrainer(config)
    assert isinstance(trainer.model, torch._dynamo.eval_frame.OptimizedModule)

    torch._dynamo.reset()
    batch, n_peaks = 32, 50
    for length in (12, 17):
        spectra = torch.rand(batch, n_peaks, 2, device="cuda") * torch.tensor([1000.0, 1.0], device="cuda")
        precursors = torch.tensor([[1000.0, 2.0, 501.0]], device="cuda").repeat(batch, 1)
        peptides = torch.randint(3, len(trainer.residue_set), (batch, length), device="cuda")
        with trainer.accelerator.autocast():
            logits = trainer.model(spectra, precursors, peptides)
        trainer.accelerator.backward(logits.float().sum())
        assert logits.shape[:2] == (batch, length + 1)
