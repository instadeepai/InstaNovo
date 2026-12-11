"""inference/nine_species_v2 evaluates on the public ProteoBench MGF under $INSTANOVO_DATA_DIR."""

import re
from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from instanovo.scripts.download_nine_species_v2 import data_dir, destination
from instanovo.utils.residues import ResidueSet

CONFIG_DIR = Path(__file__).parents[3] / "instanovo" / "configs"

# A SEQ= line of the MGF for every modification it writes: as residue offsets, as N-terminal offsets, and both
# N-terminal offsets of a carbamylated peptide that lost ammonia.
SEQUENCES = {
    "GATVHGHSVR": ["G", "A", "T", "V", "H", "G", "H", "S", "V", "R"],
    "M+15.995PEPC+57.021K": ["M[UNIMOD:35]", "P", "E", "P", "C[UNIMOD:4]", "K"],
    "N+0.984AQ+0.984K": ["N[UNIMOD:7]", "A", "Q[UNIMOD:7]", "K"],
    "+42.011PEPTIDEK": ["[UNIMOD:1]", "P", "E", "P", "T", "I", "D", "E", "K"],
    "+43.006PEPK": ["[UNIMOD:5]", "P", "E", "P", "K"],
    "-17.027QPEPK": ["[UNIMOD:385]", "Q", "P", "E", "P", "K"],
    # The two offsets together are carbamylation + NH3 loss, which v1.3.0 has as one composite token.
    "+43.006-17.027QPEPK": ["[UNIMOD:5][UNIMOD:385]", "Q", "P", "E", "P", "K"],
}


def _compose() -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR / "inference"), version_base=None):
        return compose(config_name="nine_species_v2")


def test_reads_the_downloaded_mgf_under_the_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """The data path follows INSTANOVO_DATA_DIR, which `make download_nine_species_v2` downloads into."""
    monkeypatch.setenv("INSTANOVO_DATA_DIR", "/data/public")
    config = _compose()
    assert config.data_path == "/data/public/nine_species_v2/nine_species_balanced_De_Novo.mgf"
    assert not config.denovo

    monkeypatch.delenv("INSTANOVO_DATA_DIR")
    assert _compose().data_path == "data/nine_species_v2/nine_species_balanced_De_Novo.mgf"


def test_the_downloader_writes_the_file_the_config_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The download module and the config agree on the path, on every platform."""
    monkeypatch.setenv("INSTANOVO_DATA_DIR", "/data/public")
    assert destination(data_dir()) == Path(_compose().data_path)


def test_the_make_target_calls_the_downloader() -> None:
    """`make download_nine_species_v2` runs that module, so the two cannot drift apart."""
    makefile = (CONFIG_DIR.parents[1] / "Makefile").read_text()
    assert "\ndownload_nine_species_v2:\n\tuv run python -m instanovo.scripts.download_nine_species_v2" in makefile


@pytest.mark.parametrize("sequence", sorted(SEQUENCES))
def test_every_modification_maps_onto_the_v130_residues(sequence: str) -> None:
    """Each mass offset the MGF writes is remapped onto a v1.3.0 token of the same mass."""
    config = _compose()
    masses = yaml.safe_load((CONFIG_DIR / "residues" / "v1.3.0.yaml").read_text())["residues"]
    residues = ResidueSet(masses, residue_remapping=dict(config.residue_remapping))

    tokens = residues.tokenize(sequence)
    mapped = [residues.residue_remapping.get(token, token) for token in tokens]
    assert mapped == SEQUENCES[sequence]
    for token, residue in zip(tokens, mapped, strict=True):
        assert residue in masses
        if token in masses:
            # Already a vocabulary token: the tokenizer merged the offsets into a composite.
            continue
        offset = token.lstrip("ACDEFGHIKLMNPQRSTVWY")
        base = token[: len(token) - len(offset)]
        expected = (masses[base] if base else 0.0) + (float(offset) if offset else 0.0)
        assert residues.get_mass(token) == pytest.approx(expected, abs=1e-3)
    # A merged N-terminal composite still carries the mass the label's leading offsets add up to.
    leading = re.match(r"(?:[+-]\d+\.\d+)+", sequence)
    if leading:
        offsets = sum(float(o) for o in re.findall(r"[+-]\d+\.\d+", leading.group(0)))
        n_terminal = sum(residues.get_mass(t) for t in tokens if not t[0].isalpha())
        assert n_terminal == pytest.approx(offsets, abs=1e-3)
