"""InstaNovo's peptide registry, which assigns every peptide in the training corpus to train, validation or test.

The registry is ``peptide_registry.parquet`` in the ``InstaDeepAI/InstaNovo-data`` dataset repo on Hugging Face, with
the columns ``peptide``, ``split`` and ``training_releases``, the InstaNovo releases whose training data holds the
peptide. It is keyed on a peptide's identity rather than its spelling: modifications are
stripped and isoleucine is written as leucine, because the two are isobaric.

New training data needs its peptides in the registry before training: ``scripts/splitting/split_labelled_data.py``
assigns new peptides a split and keeps the existing assignments.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.s3 import S3FileHandler

logger = ColorLog(console, __name__).logger

REGISTRY_FILENAME = "peptide_registry.parquet"
HELD_OUT_SPLITS = ("validation", "test")
UNREGISTERED_ACTIONS = ("warn", "error")
HF_DATASET_PATH = re.compile(r"^hf://datasets/(?P<repo_id>[^/@]+/[^/@]+)(?:@(?P<revision>[^/]+))?/(?P<filename>.+)$")
NUM_EXAMPLES = 5


def registry_key(sequences: pl.Expr) -> pl.Expr:
    """The registry's key for each peptide: its residues without modifications, with I written as L.

    Drops bracketed modifications (``[UNIMOD:35]``, ``(+25.98)``, ``[Acetyl]``), then anything that isn't an
    upper-case letter. The splitting scripts that build the registry use the same key.
    """
    return sequences.str.replace_all(r"\[[^\]]*\]|\([^)]*\)", "").str.replace_all("[^A-Z]", "").str.replace_all("I", "L", literal=True)


@dataclass(frozen=True)
class RegistryFile:
    """A local copy of the registry, and which version it is."""

    path: str
    sha256: str
    """Hash of the file's contents."""
    revision: str | None = None
    """The Hugging Face commit it was downloaded from."""


def fetch_registry(source: str, s3: S3FileHandler | None = None) -> RegistryFile:
    """Get a local copy of the registry.

    Args:
        source: ``hf://datasets/<repo_id>[@<revision>]/<filename>``, an ``s3://`` path, or a local path.
        s3: Downloads ``s3://`` paths.

    Returns:
        The local copy.
    """
    match = HF_DATASET_PATH.match(source)
    if match is None:
        resolved = s3.get_local_path(source) if s3 is not None else source
        assert resolved is not None
        return RegistryFile(path=resolved, sha256=_sha256(resolved))

    from huggingface_hub import hf_hub_download

    # Only this one file: the dataset repo also holds the spectra, about a terabyte.
    try:
        local_path: str = hf_hub_download(
            repo_id=match["repo_id"],
            filename=match["filename"],
            repo_type="dataset",
            revision=match["revision"],
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not download the peptide registry {source}: {error}. "
            "Set `dataset.peptide_registry` to a local copy, or to null to skip the check."
        ) from error

    # The Hugging Face cache keeps each download under snapshots/<commit>/.
    parts = Path(local_path).parts
    revision = parts[parts.index("snapshots") + 1] if "snapshots" in parts else match["revision"]
    return RegistryFile(path=local_path, sha256=_sha256(local_path), revision=revision)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class RegistryOverlap:
    """How the training peptides relate to the registry."""

    num_peptides: int
    """Unique training peptides, by registry key."""
    num_registered: int
    """Of those, the ones in the registry."""
    held_out: list[str]
    """The registered ones in a validation or test split."""
    unregistered_examples: list[str]
    """A few of the ones not in the registry."""

    @property
    def num_unregistered(self) -> int:
        """Training peptides missing from the registry."""
        return self.num_peptides - self.num_registered


def find_held_out_peptides(sequences: pl.Series, registry_path: str) -> RegistryOverlap:
    """Find the training peptides that the registry assigns to validation or test, or doesn't know.

    Args:
        sequences: The training peptides, with or without modifications.
        registry_path: A local copy of the registry.

    Returns:
        The overlap.
    """
    registry = pl.scan_parquet(registry_path).select("peptide", "split")
    peptides = sequences.to_frame("sequence").lazy().select(registry_key(pl.col("sequence")).alias("peptide")).unique().collect().lazy()
    matched = peptides.join(registry, on="peptide", how="inner").collect()
    held_out = matched.filter(pl.col("split").is_in(HELD_OUT_SPLITS))["peptide"].unique().sort()
    unregistered = peptides.join(registry, on="peptide", how="anti").select(pl.col("peptide").bottom_k(NUM_EXAMPLES).sort()).collect()["peptide"]
    return RegistryOverlap(
        num_peptides=peptides.select(pl.len()).collect().item(),
        num_registered=matched["peptide"].n_unique(),
        held_out=held_out.to_list(),
        unregistered_examples=unregistered.to_list(),
    )
