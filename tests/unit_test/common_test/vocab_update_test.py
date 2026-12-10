import copy
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from instanovo.common.trainer import AccelerateDeNovoTrainer, describe_vocab_change, remap_rows_by_name
from instanovo.diffusion.train import DiffusionTrainer
from instanovo.transformer.train import TransformerTrainer

SPECIAL = ["[PAD]", "[SOS]", "[EOS]"]
VOCAB_LAYERS = {
    "transformer": ["head.weight", "head.bias", "aa_embed.weight"],
    "diffusion": ["transition_model.head.1.weight", "transition_model.head.1.bias", "transition_model.char_embedding.weight"],
}


def labelled_rows(vocab: list[str], width: int) -> torch.Tensor:
    """One row per token, every entry equal to the token's position in `vocab` plus one."""
    return torch.arange(1, len(vocab) + 1, dtype=torch.float32).unsqueeze(1).repeat(1, width)


def test_remap_rows_by_name_follows_the_tokens() -> None:
    """Shared tokens keep their rows at their new index, new tokens keep the fresh row."""
    source = SPECIAL + ["A", "B", "C"]
    target = SPECIAL + ["C", "D", "A"]  # C and A swapped, B dropped, D new
    rows = labelled_rows(source, 2)
    fresh = torch.full((len(target), 2), -1.0)

    remapped = remap_rows_by_name(rows, fresh, source, target)

    assert remapped[:, 0].tolist() == [1.0, 2.0, 3.0, 6.0, -1.0, 4.0]


def test_remap_rows_by_name_handles_a_bias_vector() -> None:
    """A 1-D layer such as `head.bias` is remapped the same way."""
    remapped = remap_rows_by_name(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.zeros(4), SPECIAL + ["A"], SPECIAL[:2] + ["A", "[EOS]"])

    assert remapped.tolist() == [1.0, 2.0, 4.0, 3.0]


def test_describe_vocab_change_reports_moved_residues() -> None:
    """A reorder with the same residues is reported as such."""
    description = describe_vocab_change(SPECIAL + ["A", "B"], SPECIAL + ["B", "A"])

    assert description == "2 at a different index ['B', 'A']"


Loaded = tuple[AccelerateDeNovoTrainer, list[str]]


@pytest.fixture(params=list(VOCAB_LAYERS))
def trainer(request: pytest.FixtureRequest, instanovo_config: DictConfig, instanovoplus_config: DictConfig) -> Iterator[Loaded]:
    """A transformer or InstaNovo+ trainer on the unit-test vocabulary, and its vocabulary-sized layers.

    Compilation is off: these tests load a checkpoint after construction, when a compiled model's
    keys would carry the `_orig_mod.` prefix, whereas the trainer itself loads before compiling.
    """
    config = copy.deepcopy(instanovo_config if request.param == "transformer" else instanovoplus_config)
    config["compile_model"] = False
    if request.param == "transformer":
        trainer: AccelerateDeNovoTrainer = TransformerTrainer(config)
    else:
        trainer = DiffusionTrainer(config)
    yield trainer, VOCAB_LAYERS[request.param]
    if trainer.tracker is not None:
        trainer.tracker.close()


def save_checkpoint(trainer: AccelerateDeNovoTrainer, layers: list[str], residues: dict[str, float], path: Path) -> None:
    """Save the trainer's model with its vocabulary-sized rows labelled in the order of `residues`."""
    state = {key: value.clone() for key, value in trainer.model.state_dict().items()}
    vocab = SPECIAL + list(residues)
    for layer in layers:
        width = state[layer].shape[1] if state[layer].dim() == 2 else 1
        state[layer] = labelled_rows(vocab, width).reshape(state[layer].shape)
    torch.save(
        {"state_dict": state, "config": OmegaConf.to_container(trainer.config.model, resolve=True), "residues": residues},
        path,
    )
    trainer.config["resume_checkpoint_path"] = str(path)


def row_labels(trainer: AccelerateDeNovoTrainer, layer: str) -> dict[str, float]:
    """The label each configured token's row carries after loading."""
    rows = trainer.model.state_dict()[layer]
    return {token: float(rows[index].flatten()[0]) for index, token in enumerate(trainer.residue_set.vocab)}


def test_reordered_checkpoint_residues_are_moved_to_their_configured_rows(trainer: Loaded, tmp_path: Path) -> None:
    """A checkpoint with the configured residues in another order loads each row under its own residue."""
    model_trainer, layers = trainer
    reordered = dict(reversed(list(model_trainer.residue_set.residue_masses.items())))
    save_checkpoint(model_trainer, layers, reordered, tmp_path / "reordered.ckpt")

    model_trainer.load_model_state()

    checkpoint_vocab = SPECIAL + list(reordered)
    expected = {token: float(checkpoint_vocab.index(token) + 1) for token in model_trainer.residue_set.vocab}
    for layer in layers:
        assert row_labels(model_trainer, layer) == expected, layer


def test_mass_only_difference_loads_rows_unchanged(trainer: Loaded, tmp_path: Path) -> None:
    """Different masses with the same vocabulary leave every row where it was."""
    model_trainer, layers = trainer
    shifted = {residue: mass + 0.001 for residue, mass in model_trainer.residue_set.residue_masses.items()}
    save_checkpoint(model_trainer, layers, shifted, tmp_path / "shifted.ckpt")

    model_trainer.load_model_state()

    expected = {token: float(index + 1) for index, token in enumerate(model_trainer.residue_set.vocab)}
    for layer in layers:
        assert row_labels(model_trainer, layer) == expected, layer


def test_inserted_and_removed_residues_load_by_name(trainer: Loaded, tmp_path: Path) -> None:
    """A checkpoint with an extra residue in the middle and one missing loads each shared row by name.

    The configured residue the checkpoint lacks gets a fresh row, with a bias at the mean of the
    checkpoint's residue biases.
    """
    model_trainer, layers = trainer
    configured = list(model_trainer.residue_set.residue_masses.items())
    removed = configured[1][0]
    checkpoint = [item for item in configured if item[0] != removed]
    checkpoint.insert(len(checkpoint) // 2, ("X", 123.4))
    residues = dict(checkpoint)
    save_checkpoint(model_trainer, layers, residues, tmp_path / "changed.ckpt")

    model_trainer.load_model_state()

    checkpoint_vocab = SPECIAL + list(residues)
    residue_labels = [float(index + 1) for index, token in enumerate(checkpoint_vocab) if token not in SPECIAL]
    for layer in layers:
        labels = row_labels(model_trainer, layer)
        for token in model_trainer.residue_set.vocab:
            if token == removed:
                if "bias" in layer:
                    assert labels[token] == pytest.approx(sum(residue_labels) / len(residue_labels)), layer
                else:
                    assert labels[token] not in range(1, len(checkpoint_vocab) + 1), layer
            else:
                assert labels[token] == float(checkpoint_vocab.index(token) + 1), (layer, token)


def test_a_residue_whose_mass_changed_a_lot_starts_fresh(trainer: Loaded, tmp_path: Path) -> None:
    """A label reused for a residue of a different mass doesn't keep the old residue's rows."""
    model_trainer, layers = trainer
    residues = dict(model_trainer.residue_set.residue_masses)
    changed = next(iter(residues))
    residues[changed] += 57.021464
    save_checkpoint(model_trainer, layers, residues, tmp_path / "relabelled.ckpt")

    model_trainer.load_model_state()

    for layer in layers:
        labels = row_labels(model_trainer, layer)
        position = model_trainer.residue_set.vocab.index(changed)
        if "bias" not in layer:
            assert labels[changed] != float(position + 1), layer
        others = {token: label for token, label in labels.items() if token != changed}
        assert others == {token: float(model_trainer.residue_set.vocab.index(token) + 1) for token in others}, layer


def test_a_layer_with_unexpected_rows_fails_loudly(trainer: Loaded, tmp_path: Path) -> None:
    """Rows that don't match the checkpoint's vocabulary can't be assigned to residues, so loading stops."""
    model_trainer, layers = trainer
    residues = dict(reversed(list(model_trainer.residue_set.residue_masses.items())))
    save_checkpoint(model_trainer, layers, residues, tmp_path / "extra_row.ckpt")
    checkpoint = torch.load(tmp_path / "extra_row.ckpt", weights_only=False)
    layer = layers[0]
    checkpoint["state_dict"][layer] = torch.cat([checkpoint["state_dict"][layer], checkpoint["state_dict"][layer][:1]])
    torch.save(checkpoint, tmp_path / "extra_row.ckpt")

    with pytest.raises(ValueError, match=f"{layer} has"):
        model_trainer.load_model_state()


def test_a_matching_checkpoint_records_no_dropped_keys(trainer: Loaded, tmp_path: Path) -> None:
    """A checkpoint that supplies every parameter leaves nothing recorded."""
    model_trainer, layers = trainer
    save_checkpoint(model_trainer, layers, dict(model_trainer.residue_set.residue_masses), tmp_path / "same.ckpt")

    model_trainer.load_model_state()

    assert model_trainer.missing_state_keys == set()
    assert model_trainer.unexpected_state_keys == set()
    assert model_trainer.reinitialised_state_keys == set()


@pytest.mark.parametrize(
    ("resolution", "missing", "reinitialised"),
    [("delete", True, False), ("random", False, True), ("name", False, True)],
)
def test_a_vocabulary_change_records_the_layers_the_checkpoint_did_not_supply(
    trainer: Loaded, tmp_path: Path, resolution: str, missing: bool, reinitialised: bool
) -> None:
    """Fine-tuning onto a new residue still loads, and records the layers left untrained.

    `delete` leaves the layers at the model's initialisation, `random` and `name` fill all or some
    of their rows fresh.
    """
    model_trainer, layers = trainer
    model_trainer.residue_conflict_resolution = resolution
    # The checkpoint has X in place of the first configured residue.
    residues = {"X": 123.4} | dict(list(model_trainer.residue_set.residue_masses.items())[1:])
    save_checkpoint(model_trainer, layers, residues, tmp_path / "swapped.ckpt")

    model_trainer.load_model_state()

    assert model_trainer.missing_state_keys == (set(layers) if missing else set())
    assert model_trainer.reinitialised_state_keys == (set(layers) if reinitialised else set())
    assert model_trainer.unexpected_state_keys == set()


def test_unknown_checkpoint_entries_are_recorded(trainer: Loaded, tmp_path: Path) -> None:
    """A checkpoint entry the model has no parameter for is ignored and recorded."""
    model_trainer, layers = trainer
    save_checkpoint(model_trainer, layers, dict(model_trainer.residue_set.residue_masses), tmp_path / "extra.ckpt")
    checkpoint = torch.load(tmp_path / "extra.ckpt", weights_only=False)
    checkpoint["state_dict"]["old_head.weight"] = torch.zeros(1)
    torch.save(checkpoint, tmp_path / "extra.ckpt")

    model_trainer.load_model_state()

    assert model_trainer.unexpected_state_keys == {"old_head.weight"}
    assert model_trainer.missing_state_keys == set()


@pytest.mark.parametrize("resolution", ["partial", "names"])
def test_an_unknown_resolution_is_rejected_at_startup(instanovo_config: DictConfig, resolution: str) -> None:
    """A typo or a removed option fails when the trainer starts, not at the first vocabulary change."""
    config = copy.deepcopy(instanovo_config)
    config["residue_conflict_resolution"] = resolution

    with pytest.raises(ValueError, match="residue_conflict_resolution must be one of"):
        TransformerTrainer(config)
