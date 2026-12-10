from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from typing import Any, Literal, cast, overload

import torch
from jaxtyping import Bool, Float, Integer
from omegaconf import DictConfig, open_dict
from torch import Tensor, nn

from instanovo.__init__ import console
from instanovo.constants import LEGACY_MODEL_CONFIG_KEYS, LEGACY_PTM_TO_UNIMOD, MAX_SEQUENCE_LENGTH
from instanovo.inference import Decodable
from instanovo.transformer.kv_cache import DecoderCache, decode_step
from instanovo.transformer.kv_cache import init_decoder_cache as _init_decoder_cache
from instanovo.transformer.layers import (
    MultiScalePeakEmbedding,
    PositionalEncoding,
)
from instanovo.types import (
    DiscretizedMass,
    EncodedSpectrum,
    EncodedSpectrumMask,
    Peptide,
    PeptideMask,
    PrecursorFeatures,
    ResidueLogits,
    ResidueLogProbabilities,
    Spectrum,
    SpectrumMask,
)
from instanovo.types.sequences import PeptideSequences, Token
from instanovo.utils.checkpoint import load_checkpoint, read_model_checkpoint
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.pretrained import get_pretrained, load_remote, model_entry
from instanovo.utils.residues import ResidueSet

MODEL_TYPE = "transformer"


logger = ColorLog(console, __name__).logger


class IncompleteCheckpointError(RuntimeError):
    """A checkpoint's keys don't match the model's parameters and buffers."""


def load_checkpoint_state(model: nn.Module, state_dict: Mapping[str, Tensor], source: str, strict: bool = True) -> tuple[set[str], set[str]]:
    """Load `state_dict` into `model`, refusing a partial match unless `strict` is False.

    Args:
        model: The model to load into.
        state_dict: The checkpoint's parameters and buffers.
        source: Where the checkpoint came from, for messages.
        strict: Whether a missing or unexpected key raises. When False, they are logged, and missing
            parameters keep the model's random initialisation.

    Returns:
        The model's keys the checkpoint does not supply, and the checkpoint's keys the model does not have.

    Raises:
        IncompleteCheckpointError: If `strict` and a key is missing or unexpected.
    """
    result = model.load_state_dict(state_dict, strict=False)
    missing, unexpected = set(result.missing_keys), set(result.unexpected_keys)
    if missing or unexpected:
        details = ", ".join(f"{kind}: {sorted(keys)}" for kind, keys in (("missing", missing), ("unexpected", unexpected)) if keys)
        if strict:
            raise IncompleteCheckpointError(
                f"Checkpoint {source} does not match the model ({details}). Missing parameters would keep their random "
                "initialisation, so predictions would not reflect the trained model. Load with strict=False to accept that."
            )
        logger.warning(f"Checkpoint {source} does not match the model ({details}). Missing parameters keep their random initialisation.")
    return missing, unexpected


class InstaNovo(nn.Module, Decodable):
    """The Instanovo model."""

    # The checkpoint file `load` read the model from, if any.
    loaded_from: str | None = None

    def __init__(
        self,
        residue_set: ResidueSet,
        dim_model: int = 768,
        n_head: int = 16,
        dim_feedforward: int = 2048,
        encoder_layers: int = 9,
        decoder_layers: int = 9,
        dropout: float = 0.1,
        max_charge: int = 5,
        use_flash_attention: bool = False,
        peak_embedding_dtype: torch.dtype | str = torch.float64,
    ) -> None:
        super().__init__()
        self._residue_set = residue_set
        self.vocab_size = len(residue_set)
        # Set by `load`: model keys the checkpoint did not supply, and checkpoint keys the model lacks.
        self.missing_state_keys: set[str] = set()
        self.unexpected_state_keys: set[str] = set()
        self.use_flash_attention = use_flash_attention

        self.latent_spectrum = nn.Parameter(torch.randn(1, 1, dim_model))

        if self.use_flash_attention:
            # All input spectra are padded to some max length
            # Pad spectrum replaces zeros in input spectra
            # This is for flash attention (no masks allowed)
            self.pad_spectrum = nn.Parameter(torch.randn(1, 1, dim_model))

        # Encoder
        self.peak_encoder = MultiScalePeakEmbedding(dim_model, dropout=dropout, float_dtype=peak_embedding_dtype)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=0 if self.use_flash_attention else dropout,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=encoder_layers,
            # With nested tensors (the default), inference skips padded peaks and returns zeros for them.
            # Every reader of the encoder output masks padded peaks, so the result is the same either way.
        )

        # Decoder
        self.aa_embed = nn.Embedding(self.vocab_size, dim_model, padding_idx=0)

        self.aa_pos_embed = PositionalEncoding(dim_model, dropout, max_len=MAX_SEQUENCE_LENGTH)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=0 if self.use_flash_attention else dropout,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=decoder_layers,
        )

        self.head = nn.Linear(dim_model, self.vocab_size)
        self.charge_encoder = nn.Embedding(max_charge, dim_model)

    @property
    def residue_set(self) -> ResidueSet:
        """Every model must have a `residue_set` attribute."""
        return self._residue_set

    @staticmethod
    def _get_causal_mask(seq_len: int, return_float: bool = False) -> Bool[Tensor, "token token"] | Float[Tensor, "token token"]:
        mask = (torch.triu(torch.ones(seq_len, seq_len)) == 1).transpose(0, 1)
        if return_float:
            return mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)
        return ~mask.bool()

    @staticmethod
    def get_pretrained() -> list[str]:
        """Get a list of pretrained model ids."""
        return get_pretrained(MODEL_TYPE)

    @classmethod
    def load(
        cls, path: str, update_residues_to_unimod: bool = True, override_config: DictConfig | dict | None = None, strict: bool = True
    ) -> tuple[InstaNovo, DictConfig]:
        """Load model from checkpoint path.

        Args:
            path: Path to checkpoint file.
            update_residues_to_unimod: Update residues to unimod, defaults to True.
            override_config: Optional override config values with a DictConfig or dict, defaults to None.
            strict: Refuse a checkpoint whose keys don't match the model's, defaults to True. When False,
                the mismatched keys are recorded in `missing_state_keys` and `unexpected_state_keys`.

        Returns:
            Tuple of model and config.

        Raises:
            IncompleteCheckpointError: If `strict` and the checkpoint's keys don't match the model's.
        """
        state_dict, residues, config = read_model_checkpoint(load_checkpoint(path))
        rename_legacy_config_keys(config)

        if override_config is not None:
            with open_dict(config):
                config.update(override_config)

        if update_residues_to_unimod:
            residues = {LEGACY_PTM_TO_UNIMOD[k] if k in LEGACY_PTM_TO_UNIMOD else k: v for k, v in residues.items()}

        residue_set = ResidueSet(residues)

        if config.get("conv_peak_encoder", False):
            raise ValueError("This model config enables the convolutional peak encoder, which InstaNovo no longer supports.")

        model = cls(
            residue_set=residue_set,
            dim_model=config["dim_model"],
            n_head=config["n_head"],
            dim_feedforward=config["dim_feedforward"],
            encoder_layers=config.get("encoder_layers", config.get("n_layers", 9)),
            decoder_layers=config.get("decoder_layers", config.get("n_layers", 9)),
            dropout=config["dropout"],
            max_charge=config["max_charge"],
            use_flash_attention=config.get("use_flash_attention", False),
            peak_embedding_dtype=config.get("peak_embedding_dtype", torch.float64),
        )
        model.missing_state_keys, model.unexpected_state_keys = load_checkpoint_state(model, state_dict, path, strict=strict)
        model.loaded_from = path

        return model, config

    @classmethod
    def from_pretrained(
        cls, model_id: str, update_residues_to_unimod: bool = True, override_config: DictConfig | dict | None = None, strict: bool = True
    ) -> tuple[InstaNovo, DictConfig]:
        """Download and load by model id or model path.

        Args:
            model_id: Model id or model path.
            update_residues_to_unimod: Update residues to unimod, defaults to True.
            override_config: Optional override config values with a DictConfig or dict, defaults to None.
            strict: Refuse a checkpoint whose keys don't match the model's, defaults to True. See `load`.

        Returns:
            Tuple of model and config.
        """
        # Check if model_id is a local file path
        if "/" in model_id or "\\" in model_id or model_id.endswith(".ckpt"):
            if os.path.isfile(model_id):
                return cls.load(model_id, update_residues_to_unimod=update_residues_to_unimod, override_config=override_config, strict=strict)
            else:
                raise FileNotFoundError(f"No file found at path: {model_id}")

        return load_remote(
            model_id,
            model_entry(MODEL_TYPE, model_id),
            lambda path: cls.load(path, update_residues_to_unimod=update_residues_to_unimod, override_config=override_config, strict=strict),
            # A download that loads but doesn't match the model is not corrupted, so it isn't refetched.
            not_corrupt=(IncompleteCheckpointError,),
        )

    # `forward` returns either the logits alone or a tuple containing the logits and the
    # encoder output when `return_encoder_output=True`. The implementation is annotated with
    # the union of these return types because runtime type checks inspect that annotation,
    # and the tuple must be included to pass validation.
    #
    # However, the union alone would force every caller using the default behavior to treat
    # the result as a union and narrow it before using the logits as a tensor. The two
    # overloads solve this by associating each return type with its corresponding flag value.
    # This allows type checkers and editors to infer plain logits for `model(x, p, y)` and
    # the tuple for `model(x, p, y, return_encoder_output=True)`. Overloads are only used
    # for static type checking, the final definition remains the actual runtime method.
    #
    # In the second overload, `return_encoder_output` is keyword-only because it has no
    # default value and therefore cannot appear after parameters that do. Callers must
    # explicitly name the argument in that overload.
    @overload
    def forward(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"],
        y: Integer[Peptide, " batch"],
        x_mask: Bool[SpectrumMask, " batch"] | None = None,
        y_mask: Bool[PeptideMask, " batch"] | None = None,
        add_bos: bool = True,
        return_encoder_output: Literal[False] = False,
    ) -> Float[ResidueLogits, "batch token+1"]: ...

    @overload
    def forward(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"],
        y: Integer[Peptide, " batch"],
        x_mask: Bool[SpectrumMask, " batch"] | None = None,
        y_mask: Bool[PeptideMask, " batch"] | None = None,
        add_bos: bool = True,
        *,
        return_encoder_output: Literal[True],
    ) -> tuple[Float[ResidueLogits, "batch token+1"], Float[Tensor, "batch position embedding"]]: ...

    def forward(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"],
        y: Integer[Peptide, " batch"],
        x_mask: Bool[SpectrumMask, " batch"] | None = None,
        y_mask: Bool[PeptideMask, " batch"] | None = None,
        add_bos: bool = True,
        return_encoder_output: bool = False,
    ) -> Float[ResidueLogits, "batch token+1"] | tuple[Float[ResidueLogits, "batch token+1"], Float[Tensor, "batch position embedding"]]:
        """Model forward pass.

        Args:
            x: Spectra, as (m/z, intensity) pairs per peak.
            p: Precursor mass, charge and m/z.
            y: Peptide residue indices.
            x_mask: Spectra padding mask, True for padded peaks.
            y_mask: Peptide padding mask, True for padded positions.
            add_bos: Prefix y with a start-of-sequence token.
            return_encoder_output: Also return the encoder output.

        Returns:
            The residue logits for each position, with one more position than `y` when
            `add_bos`. With `return_encoder_output`, a tuple of the logits and the encoder output.
        """
        if self.use_flash_attention:
            x, x_mask = self._flash_encoder(x, p, x_mask)
            y = self._flash_decoder(x, y, x_mask, y_mask, add_bos)
        else:
            x, x_mask = self._encoder(x, p, x_mask)
            y = self._decoder(x, y, x_mask, y_mask, add_bos)
        if return_encoder_output:
            return y, x
        return y

    def init(
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        spectra_mask: Bool[SpectrumMask, " batch"] | None = None,
    ) -> tuple[
        tuple[Float[EncodedSpectrum, " batch"], Bool[EncodedSpectrumMask, " batch"]],
        Float[ResidueLogProbabilities, " batch"],
    ]:
        """Initialise model encoder."""
        if self.use_flash_attention:
            spectra, _ = self._flash_encoder(spectra, precursors)
            logits = self._flash_decoder(spectra, None, None, add_bos=False)
            return (
                spectra,
                torch.zeros(spectra.shape[0], spectra.shape[1], dtype=torch.bool, device=spectra.device),
            ), torch.log_softmax(logits[:, -1, :], -1)

        spectra, spectra_mask = self._encoder(spectra, precursors, spectra_mask)
        logits = self._decoder(spectra, None, spectra_mask, None, add_bos=False)
        return (spectra, spectra_mask), torch.log_softmax(logits[:, -1, :], -1)

    def score_candidates(
        self,
        sequences: Integer[Peptide, " batch"],
        precursor_mass_charge: Float[PrecursorFeatures, " batch"],
        spectra: Float[EncodedSpectrum, " batch"],
        spectra_mask: Bool[EncodedSpectrumMask, " batch"],
    ) -> Float[ResidueLogProbabilities, " batch"]:
        """Score a set of candidate sequences, given the encoder output from `init`."""
        if self.use_flash_attention:
            logits = self._flash_decoder(spectra, sequences, None, None, add_bos=True)
        else:
            logits = self._decoder(spectra, sequences, spectra_mask, None, add_bos=True)

        return torch.log_softmax(logits[:, -1, :], -1)

    def init_decoder_cache(
        self,
        spectra_encoding: Float[EncodedSpectrum, " batch"],
        spectra_mask: Bool[EncodedSpectrumMask, " batch"],
        group_size: int = 1,
    ) -> DecoderCache | None:
        """Start an incremental-decoding cache for spectra encoded by `init`.

        Returns None for flash-attention models, whose decoder takes no masks, decoders then fall back
        to `score_candidates`.
        """
        if self.use_flash_attention:
            return None
        return _init_decoder_cache(self.decoder, spectra_encoding, spectra_mask, group_size)

    def score_next(
        self,
        sequences: Integer[Peptide, " batch"],
        cache: DecoderCache,
    ) -> Float[ResidueLogProbabilities, " batch"]:
        """Score the next token of every sequence, as `score_candidates` does, from a decoder cache.

        The cache must hold one token fewer than ``sequences + 1``: the start token and every token of
        ``sequences`` except the last. Only that last token, or the start token on the first step, is
        run through the decoder, and its keys and values are added to the cache.
        """
        if sequences.shape[1] != cache.length:
            raise ValueError(f"The decoder cache holds {cache.length} tokens per sequence, but the sequences have {sequences.shape[1]}.")
        if sequences.shape[1] == 0:
            tokens = torch.full((sequences.shape[0],), self.residue_set.SOS_INDEX, dtype=torch.long, device=sequences.device)
        else:
            tokens = sequences[:, -1]

        # A zero embedding marks padding, as in `_decoder`.
        padding_idx = cast(int, self.aa_embed.padding_idx)  # set when aa_embed is built
        cache.token_mask = torch.cat([cache.token_mask, (tokens != padding_idx)[:, None]], dim=1)
        position = cache.length - 1
        x = self.aa_embed(tokens)[:, None, :] + self.aa_pos_embed.pe[:, position : position + 1]
        x = decode_step(self.decoder, self.aa_pos_embed.dropout(x), cache)
        return torch.log_softmax(self.head(x[:, 0, :]), -1)

    def get_residue_masses(self, mass_scale: int) -> Integer[DiscretizedMass, " residue"]:
        """Get the scaled masses of all residues."""
        residue_masses = torch.zeros(len(self.residue_set), dtype=torch.int64)
        for index, residue in self.residue_set.index_to_residue.items():
            if residue in self.residue_set.residue_masses:
                residue_masses[index] = round(mass_scale * self.residue_set.get_mass(residue))
        return residue_masses

    def get_eos_index(self) -> int:
        """Get the EOS token ID."""
        return int(self.residue_set.EOS_INDEX)

    def get_empty_index(self) -> int:
        """Get the PAD token ID."""
        return int(self.residue_set.PAD_INDEX)

    def decode(self, sequence: Peptide) -> list[Token]:
        """Decode a single sequence of AA IDs."""
        # Note: Sequence is reversed as InstaNovo predicts right-to-left.
        # We reverse the sequence again when decoding to ensure
        # the decoder outputs forward sequences.
        return self.residue_set.decode(sequence, reverse=True)

    def score_sequences(
        self,
        peptides: Integer[Peptide, " batch"] | PeptideSequences,
        peptides_mask: Bool[PeptideMask, " batch"] | None = None,
        spectra: Float[Spectrum, " batch"] | None = None,
        precursors: Float[PrecursorFeatures, " batch"] | None = None,
        # The mask of `spectra`, or of `spectra_embedding` when that is given instead.
        spectra_mask: Bool[SpectrumMask, " batch"] | Bool[EncodedSpectrumMask, " batch"] | None = None,
        spectra_embedding: Float[EncodedSpectrum, " batch"] | None = None,
        max_batch_size: int = 256,
    ) -> Float[Tensor, " batch"]:
        """Score a set of peptides against their spectra.

        Args:
            peptides: The peptides, as residue strings or token lists, or already encoded
                (reversed, with EOS) as indices.
            peptides_mask: Padding mask for encoded `peptides`, True where padded.
            spectra: The spectra, needed unless `spectra_embedding` is given.
            precursors: Precursor mass, charge and m/z, needed with `spectra`.
            spectra_mask: Padding mask for `spectra`, True where padded.
            spectra_embedding: Precomputed encoder output, used instead of `spectra`.
            max_batch_size: Larger inputs are scored in batches of this size.

        Returns:
            The log-probability of each whole peptide, end-of-sequence token included, on the CPU.
        """
        if (spectra is None and precursors is None) and spectra_embedding is None:
            raise ValueError("Either spectra and precursors or spectra_embedding must be provided")

        if not isinstance(peptides, Tensor):
            encoded = [
                self.residue_set.encode(
                    self.residue_set.tokenize(x)[::-1],  # ensure reversed
                    add_eos=True,
                    return_tensor="pt",
                )
                for x in peptides
            ]

            ll = torch.tensor([x.shape[0] for x in encoded], dtype=torch.long)
            peptides = nn.utils.rnn.pad_sequence(encoded, batch_first=True)
            peptides_mask = torch.arange(peptides.shape[1], dtype=torch.long)[None, :] >= ll[:, None]

            device = spectra.device if spectra is not None else cast(Tensor, spectra_embedding).device

            peptides = peptides.to(device)
            peptides_mask = peptides_mask.to(device)

        # Automatically handle batching if the number of peptides is too large
        if peptides.shape[0] > max_batch_size:
            sequence_scores = []

            def sub_batch(x: Tensor | None, start: int) -> Tensor | None:
                return x[start : start + max_batch_size] if x is not None else None

            for i in range(0, peptides.shape[0], max_batch_size):
                sequence_scores.append(
                    self.score_sequences(
                        peptides[i : i + max_batch_size],
                        sub_batch(peptides_mask, i),
                        sub_batch(spectra, i),
                        sub_batch(precursors, i),
                        sub_batch(spectra_mask, i),
                        sub_batch(spectra_embedding, i),
                    )
                )
            return torch.cat(sequence_scores, dim=0)

        with torch.no_grad():
            if spectra_embedding is None:
                if spectra is None:
                    raise ValueError("spectra are needed when spectra_embedding is not given")
                if self.use_flash_attention:
                    if precursors is None:
                        raise ValueError("The flash attention encoder needs precursors")
                    spectra_embedding, spectra_mask = self._flash_encoder(spectra, precursors, spectra_mask)
                else:
                    spectra_embedding, spectra_mask = self._encoder(spectra, precursors, spectra_mask)

            if self.use_flash_attention:
                logits = self._flash_decoder(spectra_embedding, peptides, spectra_mask, peptides_mask, add_bos=True)
            else:
                logits = self._decoder(spectra_embedding, peptides, spectra_mask, peptides_mask, add_bos=True)

        # Get log probabilities for all positions
        log_probs = torch.log_softmax(logits, -1)

        # Gather log probabilities for each token in the sequence
        sequence_log_prob = torch.gather(log_probs, -1, peptides.unsqueeze(-1)).squeeze(-1)

        # Zero out masked positions
        if peptides_mask is not None:
            sequence_log_prob = sequence_log_prob.masked_fill(peptides_mask, 0.0)

        # Sum log probabilities across sequence length
        sequence_log_prob = sequence_log_prob.sum(dim=-1)

        return sequence_log_prob.cpu()

    def _encoder(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"] | None = None,
        x_mask: Bool[SpectrumMask, " batch"] | None = None,
    ) -> tuple[Float[EncodedSpectrum, " batch"], Bool[EncodedSpectrumMask, " batch"]]:
        # The encoder prepends a latent position, and a precursor position when p is given, so its output has
        # more positions than the input has peaks.
        if x_mask is None:
            x_mask = ~x.sum(dim=2).bool()
        x = self.peak_encoder(x)

        # Self-attention on latent spectra AND peaks
        latent_spectra = self.latent_spectrum.expand(x.shape[0], -1, -1)
        x = torch.cat([latent_spectra, x], dim=1)
        latent_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
        x_mask = torch.cat([latent_mask, x_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=x_mask)

        # Prepare precursors
        if p is not None:
            masses = self.peak_encoder.encode_mass(p[:, None, [0]])
            charges = self.charge_encoder(p[:, 1].int() - 1)
            precursors = masses + charges[:, None, :]

            # Concatenate precursors
            x = torch.cat([precursors, x], dim=1)
            prec_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
            x_mask = torch.cat([prec_mask, x_mask], dim=1)

        return x, x_mask

    def _decoder(
        self,
        x: Float[EncodedSpectrum, " batch"],
        y: Integer[Peptide, " batch"] | None,
        x_mask: Bool[EncodedSpectrumMask, " batch"] | None,
        y_mask: Bool[PeptideMask, " batch"] | None = None,
        add_bos: bool = True,
    ) -> Float[ResidueLogits, "batch output_token"]:  # token + 1 when add_bos
        if y is None:
            y = torch.full((x.shape[0], 1), self.residue_set.SOS_INDEX, device=x.device)
        elif add_bos:
            bos = torch.ones((y.shape[0], 1), dtype=y.dtype, device=y.device) * self.residue_set.SOS_INDEX
            y = torch.cat([bos, y], dim=1)

            if y_mask is not None:
                bos_mask = torch.zeros((y_mask.shape[0], 1), dtype=torch.bool, device=y_mask.device)
                y_mask = torch.cat([bos_mask, y_mask], dim=1)

        y = self.aa_embed(y)
        if y_mask is None:
            y_mask = ~y.sum(dim=2).bool()

        # concat bos
        y = self.aa_pos_embed(y)

        c_mask = self._get_causal_mask(y.shape[1]).to(y.device)

        y_hat = self.decoder(
            y,
            x,
            tgt_mask=c_mask,
            tgt_key_padding_mask=y_mask,
            memory_key_padding_mask=x_mask,
        )

        return self.head(y_hat)

    def _flash_encoder(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"],
        x_mask: Bool[SpectrumMask, " batch"] | None = None,
    ) -> tuple[Float[EncodedSpectrum, " batch"], None]:
        # Special mask for zero-indices
        # One is padded, zero is normal
        x_mask = (~x.sum(dim=2).bool()).float()

        x = self.peak_encoder(x)
        pad_spectrum = self.pad_spectrum.expand(x.shape[0], x.shape[1], -1)

        # Blend in the padding embedding rather than assign it through the mask: torch.compile
        # does not allow the dynamic sizes that mask indexing returns.
        x = x * (1 - x_mask[:, :, None]) + pad_spectrum * (x_mask[:, :, None])

        # Self-attention on latent spectra AND peaks
        latent_spectra = self.latent_spectrum.expand(x.shape[0], -1, -1)
        x = torch.cat([latent_spectra, x], dim=1).contiguous()

        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            raise ImportError(
                "Training InstaNovo with Flash attention enabled requires at least pytorch v2.3. Please upgrade your pytorch version"
            ) from None

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            x = self.encoder(x)

        # Prepare precursors
        masses = self.peak_encoder.encode_mass(p[:, None, [0]])
        charges = self.charge_encoder(p[:, 1].int() - 1)
        precursors = masses + charges[:, None, :]

        # Concatenate precursors
        x = torch.cat([precursors, x], dim=1).contiguous()

        return x, None

    def _flash_decoder(
        self,
        x: Float[EncodedSpectrum, " batch"],
        y: Integer[Peptide, " batch"] | None,
        x_mask: Bool[EncodedSpectrumMask, " batch"] | None,
        y_mask: Bool[PeptideMask, " batch"] | None = None,
        add_bos: bool = True,
    ) -> Float[ResidueLogits, "batch output_token"]:  # token + 1 when add_bos
        if y is None:
            y = torch.full((x.shape[0], 1), self.residue_set.SOS_INDEX, device=x.device)
        elif add_bos:
            bos = torch.ones((y.shape[0], 1), dtype=y.dtype, device=y.device) * self.residue_set.SOS_INDEX
            y = torch.cat([bos, y], dim=1)

        y = self.aa_embed(y)

        # concat bos
        y = self.aa_pos_embed(y)

        c_mask = self._get_causal_mask(y.shape[1]).to(y.device)

        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            raise ImportError(
                "Training InstaNovo with Flash attention enabled requires at least pytorch v2.3. Please upgrade your pytorch version"
            ) from None

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            y_hat = self.decoder(y, x, tgt_mask=c_mask)

        return self.head(y_hat)


def rename_legacy_config_keys(config: DictConfig | dict[str, Any]) -> None:
    """Rename, in place, the model config keys that older checkpoints store under a previous name.

    A key present under both names keeps its current name's value. A legacy key with several current
    names sets each one that is not already present.

    Args:
        config: A checkpoint's model config.
    """
    legacy_keys = [key for key in LEGACY_MODEL_CONFIG_KEYS if key in config]
    with open_dict(config) if isinstance(config, DictConfig) else contextlib.nullcontext():
        for legacy_key in legacy_keys:
            value = config.pop(legacy_key)
            for current_key in LEGACY_MODEL_CONFIG_KEYS[legacy_key]:
                config.setdefault(current_key, value)
