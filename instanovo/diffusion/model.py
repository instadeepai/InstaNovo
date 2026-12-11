from __future__ import annotations

from typing import cast

import torch
from jaxtyping import Bool, Float, Integer
from omegaconf import DictConfig, open_dict
from torch import Tensor, nn
from transfusion.model import Pogfuse, TransFusion, timestep_embedding

from instanovo.diffusion.layers import TransformerEncoder
from instanovo.types import (
    EncodedSpectrum,
    EncodedSpectrumMask,
    Peptide,
    PeptideEmbedding,
    PeptideMask,
    PrecursorFeatures,
    ResidueLogits,
    Spectrum,
    SpectrumMask,
    TimeEmbedding,
    TimeStep,
)


class MassSpectrumTransformer(Pogfuse):
    """A transformer model specialised for encoding mass spectra."""

    def forward(  # ty: ignore[incompatible-method-override]  # takes the precursor embedding where Pogfuse takes a pooled one
        self,
        x: Float[PeptideEmbedding, " batch"],
        t_emb: Float[TimeEmbedding, " batch"],
        precursor_emb: Float[Tensor, "..."],
        cond_emb: Float[EncodedSpectrum, " batch"] | None = None,
        x_padding_mask: Bool[PeptideMask, " batch"] | None = None,
        cond_padding_mask: Bool[EncodedSpectrumMask, " batch"] | None = None,
        pos_bias: Float[Tensor, "..."] | None = None,
    ) -> tuple[Float[PeptideEmbedding, " batch"], Float[Tensor, "..."] | None]:
        """Run one decoder layer on the peptide embeddings.

        The timestep and precursor embeddings are added to `x` before the self-attention. With
        `add_cond_seq`, the layer also attends to the spectrum embedding `cond_emb`.

        Args:
            x: The peptide embeddings, (bs, seq_len, dim).
            t_emb: The timestep embedding, (bs, t_emb_dim).
            precursor_emb: The precursor embedding, (bs, 1, dim).
            cond_emb: The spectrum embedding, (bs, seq_len2, cond_emb_dim).
            x_padding_mask: True at padded positions of `x`, (bs, seq_len). Defaults to no padding.
            cond_padding_mask: True at padded positions of `cond_emb`, (bs, seq_len2). Defaults to no padding.
            pos_bias: The relative position bias of WavLM-style attention, passed from layer to layer.

        Returns:
            `x` with the same shape, (bs, seq_len, dim), and `pos_bias`.
        """
        # -----------------------
        # 1. Get and add timestep embedding
        t = self.t_layers(t_emb)[:, None]  # (bs, 1, dim)
        p = self.cond_pooled_layers(precursor_emb)  # (bs, 1, dim)
        x += t + p  # (bs, seq_len, dim)
        # -----------------------
        # 2. Get and append conditioning embeddings
        if self.add_cond_seq:
            c = self.cond_layers(cond_emb)  # (bs, seq_len2, dim)
        else:
            c = None
        # -----------------------
        # 3. Do transformer layer
        # -- Self-attention block
        x1, pos_bias = self._sa_block(
            x,
            c,
            x_padding_mask=x_padding_mask,
            c_padding_mask=cond_padding_mask,
            pos_bias=pos_bias,
        )

        # -- Layer-norm with residual connection
        x = self.norm1(x + x1)

        # -- Layer-norm with feedfoward block and residual connection
        x = self.norm2(x + self._ff_block(x))

        return x, pos_bias


def _transfusion_config(cfg: DictConfig) -> DictConfig:
    """A copy of `cfg` that also holds the width, heads and decoder depth under TransFusion's names.

    TransFusion, from the transfusion package, builds its layers from ``dim``, ``nheads`` and ``layers``.
    InstaNovo+ configs name these ``dim_model``, ``n_head`` and ``decoder_layers``, as the transformer's do.
    """
    transfusion_cfg = cfg.copy()
    with open_dict(transfusion_cfg):
        transfusion_cfg.dim = cfg.dim_model
        transfusion_cfg.nheads = cfg.n_head
        transfusion_cfg.layers = cfg.decoder_layers
    return transfusion_cfg


class MassSpectrumTransFusion(TransFusion):
    """Diffusion reconstruction model conditioned on mass spectra."""

    def __init__(
        self,
        cfg: DictConfig,  # ModelConfig,
        max_transcript_len: int = 200,
    ) -> None:
        # TransFusion reads its config by attribute, which a DictConfig provides.
        super().__init__(_transfusion_config(cfg), max_transcript_len)  # ty: ignore[invalid-argument-type]
        self.cfg = cfg
        layers = []
        for i in range(cfg.decoder_layers):
            add_cond_cross_attn = i in list(self.cfg.cond_cross_attn_layers)
            layer = MassSpectrumTransformer(
                self.cfg.dim_model,
                self.cfg.t_emb_dim,
                self.cfg.cond_emb_dim,
                self.cfg.n_head,
                add_cond_seq=add_cond_cross_attn,
                dropout=self.cfg.dropout,
                use_wavlm_attn=cfg.attention_type == "wavlm" and not add_cond_cross_attn,
                wavlm_num_bucket=cfg.wavlm_num_bucket,
                wavlm_max_dist=cfg.wavlm_max_dist,
                has_rel_attn_bias=(cfg.attention_type == "wavlm" and i == 1),
            )
            # add relative attn bias at i=1 as that is first attn where we do not use
            # cross attention.
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

        # Drops the base class's convolutional positional encoder, which this model never uses
        # and its checkpoints don't contain.
        self.conditioning_pos_emb = None

        if cfg.get("conv_peak_encoder", False):
            raise ValueError("This model config enables the convolutional peak encoder, which InstaNovo no longer supports.")

        self.encoder = TransformerEncoder(
            dim_model=cfg.dim_model,
            n_head=cfg.n_head,
            dim_feedforward=cfg.dim_feedforward,
            n_layers=cfg.encoder_layers,
            dropout=cfg.dropout,
            use_flash_attention=cfg.get("use_flash_attention", False),
            peak_embedding_dtype=cfg.get("peak_embedding_dtype", torch.float64),
        )

        # precursor embedding
        self.charge_encoder = torch.nn.Embedding(cfg.max_charge, cfg.dim_model)
        self.peak_encoder = self.encoder.peak_encoder

        self.cache_spectra: Tensor | None = None
        self.cache_cond_emb: Tensor | None = None
        self.cache_cond_padding_mask: Tensor | None = None

    def forward(  # ty: ignore[incompatible-method-override]  # conditions on spectra and precursors instead of an embedding
        self,
        x: Integer[Peptide, " batch"],
        t: Integer[TimeStep, " batch"],
        spectra: Float[Spectrum, " batch"],
        spectra_padding_mask: Bool[SpectrumMask, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        x_padding_mask: Bool[PeptideMask, " batch"] | None = None,
    ) -> Float[ResidueLogits, "batch token"]:
        """Predict the residue at every position of the noised peptides.

        Args:
            x: The noised peptides as residue indices, (bs, seq_len).
            t: The diffusion timestep of each peptide, (bs,).
            spectra: The peaks of each spectrum as (m/z, intensity) pairs, (bs, n_peaks, 2).
            spectra_padding_mask: True at padded peaks, (bs, n_peaks).
            precursors: The precursor mass, charge and m/z of each spectrum, (bs, 3).
            x_padding_mask: True at padded positions of `x`, (bs, seq_len).

        Returns:
            The residue logits, (bs, seq_len, vocab_size).
        """
        # 1. Base: character, timestep embeddings and zeroing
        bs = x.shape[0]
        x = self.char_embedding(x)  # (bs, seq_len, dim)

        if self.cfg.pos_encoding == "relative":
            x = self.pos_embedding(x)
        else:
            pos_emb = cast(nn.Embedding, self.pos_embedding).weight[None].expand(bs, -1, -1)  # (seq_len, dim) --> (bs, seq_len, dim)
            x = x + pos_emb

        t_emb = timestep_embedding(t, self.cfg.t_emb_dim, self.cfg.t_emb_max_period, dtype=spectra.dtype)  # (bs, t_dim)
        # 2. Classifier-free guidance: with prob cfg.drop_cond_prob, zero out
        # and drop conditional probability
        if self.training:
            zero_cond_inds = torch.rand_like(t, dtype=spectra.dtype) < self.cfg.drop_cond_prob
        else:
            # never randomly zero when in eval mode
            zero_cond_inds = torch.zeros_like(t, dtype=torch.bool)
            if spectra_padding_mask.all():
                # BUT, if all cond information is padded then we are
                # obviously doing unconditional synthesis,
                # so, force zero_cond_inds to be all ones
                zero_cond_inds = ~zero_cond_inds

        # 3. DENOVO calculate spectrum embedding here
        if self.training:
            cond_emb, cond_padding_mask = self.encoder(spectra, spectra_padding_mask)
        else:
            if (
                self.cache_spectra is not None
                and self.cache_cond_emb is not None
                and self.cache_cond_padding_mask is not None
                and torch.equal(self.cache_spectra, spectra)
            ):
                cond_emb, cond_padding_mask = (
                    self.cache_cond_emb,
                    self.cache_cond_padding_mask,
                )
            else:
                cond_emb, cond_padding_mask = self.encoder(spectra, spectra_padding_mask)
                self.cache_spectra = spectra
                self.cache_cond_emb = cond_emb
                self.cache_cond_padding_mask = cond_padding_mask

        # set mask for these conditional entries to true everywhere (i.e. mask them out)
        masses = self.peak_encoder.encode_mass(precursors[:, None, [0]])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursor_emb = masses + charges[:, None, :]

        cond_padding_mask[zero_cond_inds] = True
        cond_emb[zero_cond_inds] = 0

        # 4. Iterate through layers
        pos_bias = None
        for layer in self.layers:
            x, pos_bias = layer(
                x,
                t_emb,
                precursor_emb,
                cond_emb,
                x_padding_mask,
                cond_padding_mask,
                pos_bias=pos_bias,
            )
        # 5. Pass through head to get logits
        x = self.head(x)  # (bs, seq_len, vocab size)

        return x
