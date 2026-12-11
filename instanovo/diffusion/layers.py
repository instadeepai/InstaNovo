from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Bool, Float

from instanovo.__init__ import console
from instanovo.transformer.layers import MultiScalePeakEmbedding
from instanovo.types import EncodedSpectrum, EncodedSpectrumMask, Spectrum, SpectrumMask
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger


class TransformerEncoder(nn.Module):
    """A Transformer encoder for input mass spectra.

    Args:
        dim_model: The latent dimensionality to represent peaks in the mass spectrum.
        n_head: The number of attention heads in each layer. ``dim_model`` must be
            divisible by ``n_head``.
        dim_feedforward: The dimensionality of the fully connected layers in the Transformer
            layers of the model.
        n_layers: The number of Transformer layers.
        dropout: The dropout probability for all layers.
        use_flash_attention: Whether to use flash attention.
        peak_embedding_dtype: The floating point dtype of the peak embedding.
    """

    def __init__(
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0.0,
        use_flash_attention: bool = False,
        peak_embedding_dtype: torch.dtype | str = torch.float64,
    ) -> None:
        super().__init__()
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
            num_layers=n_layers,
            # With nested tensors (the default), inference skips padded peaks and returns zeros for them.
            # Every reader of the encoder output masks padded peaks, so the result is the same either way.
        )

    def forward(
        self,
        x: Float[Spectrum, " batch"],
        x_mask: Bool[SpectrumMask, " batch"] | None = None,
    ) -> tuple[Float[EncodedSpectrum, " batch"], Bool[EncodedSpectrumMask, " batch"]]:
        """The forward pass.

        Args:
            x: The spectra to embed, as (m/z, intensity) pairs per peak. These should be
                zero-padded, such that all of the spectra in the batch are the same length.
            x_mask: Spectra padding mask, True for padded peaks.

        Returns:
            The latent representations for the spectrum and each of its peaks, and the
            memory mask specifying which positions are padding. There is one more position
            than there are peaks.
        """
        if x_mask is None:
            x_mask = ~x.sum(dim=2).bool()
        x = self.peak_encoder(x)

        # Self-attention on latent spectra AND peaks
        latent_spectra = self.latent_spectrum.expand(x.shape[0], -1, -1)
        x = torch.cat([latent_spectra, x], dim=1)
        latent_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
        x_mask = torch.cat([latent_mask, x_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=x_mask)

        return x, x_mask
