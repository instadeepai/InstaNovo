"""Incremental decoding for the InstaNovo transformer.

Each decoding step appends one token to every sequence. Without a cache the decoder reprocesses the
whole prefix every step, and recomputes every layer's cross-attention keys and values from the
unchanged spectrum encoding. `DecoderCache` keeps both:

- the self-attention keys and values of the tokens decoded so far, one entry per sequence,
- the cross-attention keys and values of each spectrum, computed once.

So each step only runs the new token through the decoder.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


@dataclass
class DecoderCache:
    """Keys and values the decoder has already computed.

    Sequences are grouped by spectrum: rows ``g * group_size`` to ``(g + 1) * group_size - 1`` decode
    spectrum ``g``, for example the beams of a beam search. The cross-attention keys and values are
    stored once per spectrum and shared by the rows of its group.

    Attributes:
        group_size: Number of sequence rows per spectrum.
        cross_keys: Per decoder layer, ``(spectra, heads, peaks, head_dim)``.
        cross_values: Per decoder layer, ``(spectra, heads, peaks, head_dim)``.
        memory_mask: ``(spectra, 1, 1, peaks)``, True where a peak can be attended to.
        self_keys: Per decoder layer, ``(rows, heads, tokens, head_dim)``.
        self_values: Per decoder layer, ``(rows, heads, tokens, head_dim)``.
        token_mask: ``(rows, tokens)``, True where a cached token can be attended to.
    """

    group_size: int
    cross_keys: list[Tensor]
    cross_values: list[Tensor]
    memory_mask: Tensor
    self_keys: list[Tensor]
    self_values: list[Tensor]
    token_mask: Tensor

    @property
    def length(self) -> int:
        """Number of tokens cached per row, the start token included."""
        return int(self.token_mask.shape[1])

    def reorder(self, indices: Tensor) -> None:
        """Make row ``i`` continue the cached tokens of row ``indices[i]``, as after a beam selection.

        Each row must take its tokens from a row that decodes the same spectrum, because the
        cross-attention keys and values are shared within a spectrum's group and are not reordered.
        """
        rows = torch.arange(indices.shape[0], device=indices.device)
        if not torch.equal(indices // self.group_size, rows // self.group_size):
            raise ValueError("A decoder cache can only reorder rows within the group of rows that decode the same spectrum.")
        self.self_keys = [keys[indices] for keys in self.self_keys]
        self.self_values = [values[indices] for values in self.self_values]
        self.token_mask = self.token_mask[indices]

    def select(self, spectra: Tensor) -> None:
        """Keep only the given spectra, with every row of their groups, in the given order.

        For example, ``select(torch.tensor([0, 2]))`` on a cache of three spectra drops the rows of
        spectrum 1. The cache then holds two spectra, and the rows of the old spectrum 2 become the
        rows of spectrum 1.

        Args:
            spectra: Indices of the spectra to keep, counted in the cache as it stands.
        """
        offsets = torch.arange(self.group_size, device=spectra.device)
        rows = (spectra[:, None] * self.group_size + offsets).view(-1)
        self.cross_keys = [keys[spectra] for keys in self.cross_keys]
        self.cross_values = [values[spectra] for values in self.cross_values]
        self.memory_mask = self.memory_mask[spectra]
        self.self_keys = [keys[rows] for keys in self.self_keys]
        self.self_values = [values[rows] for values in self.self_values]
        self.token_mask = self.token_mask[rows]


def _split_heads(x: Tensor, heads: int) -> Tensor:
    """``(batch, tokens, heads * head_dim)`` to ``(batch, heads, tokens, head_dim)``."""
    batch, tokens, dim = x.shape
    return x.view(batch, tokens, heads, dim // heads).transpose(1, 2)


def _merge_heads(x: Tensor) -> Tensor:
    """``(batch, heads, tokens, head_dim)`` to ``(batch, tokens, heads * head_dim)``."""
    batch, heads, tokens, head_dim = x.shape
    return x.transpose(1, 2).reshape(batch, tokens, heads * head_dim)


def _check_attention(attention: nn.MultiheadAttention) -> None:
    if not attention._qkv_same_embed_dim or attention.in_proj_weight is None or not attention.batch_first:
        raise ValueError("The decoder cache needs batch-first attention with a packed input projection.")


def init_decoder_cache(
    decoder: nn.TransformerDecoder,
    memory: Tensor,
    memory_padding_mask: Tensor,
    group_size: int,
) -> DecoderCache:
    """Compute every layer's cross-attention keys and values for a batch of encoded spectra.

    Args:
        decoder: The model's decoder.
        memory: Encoded spectra, ``(spectra, peaks, dim)``.
        memory_padding_mask: ``(spectra, peaks)``, True for padded peaks.
        group_size: Number of sequence rows that will decode each spectrum.

    Returns:
        The cache, holding each layer's cross-attention keys and values.
    """
    cross_keys, cross_values = [], []
    for layer in decoder.layers:
        attention = layer.multihead_attn
        _check_attention(attention)
        _check_attention(layer.self_attn)
        dim = attention.embed_dim
        bias = attention.in_proj_bias
        weight = attention.in_proj_weight
        keys = F.linear(memory, weight[dim : 2 * dim], None if bias is None else bias[dim : 2 * dim])
        values = F.linear(memory, weight[2 * dim :], None if bias is None else bias[2 * dim :])
        cross_keys.append(_split_heads(keys, attention.num_heads))
        cross_values.append(_split_heads(values, attention.num_heads))

    rows = memory.shape[0] * group_size
    first = decoder.layers[0].self_attn
    empty = memory.new_empty((rows, first.num_heads, 0, first.embed_dim // first.num_heads))
    return DecoderCache(
        group_size=group_size,
        cross_keys=cross_keys,
        cross_values=cross_values,
        memory_mask=~memory_padding_mask[:, None, None, :],
        self_keys=[empty] * len(decoder.layers),
        self_values=[empty] * len(decoder.layers),
        token_mask=torch.zeros((rows, 0), dtype=torch.bool, device=memory.device),
    )


def _self_attention(layer: nn.TransformerDecoderLayer, index: int, x: Tensor, cache: DecoderCache) -> Tensor:
    attention = layer.self_attn
    query, keys, values = (
        _split_heads(part, attention.num_heads) for part in F.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
    )
    if cache.self_keys[index].shape[2] > 0:
        keys = torch.cat([cache.self_keys[index], keys.to(cache.self_keys[index].dtype)], dim=2)
        values = torch.cat([cache.self_values[index], values.to(cache.self_values[index].dtype)], dim=2)
    cache.self_keys[index], cache.self_values[index] = keys, values
    keys, values = keys.to(query.dtype), values.to(query.dtype)
    out = F.scaled_dot_product_attention(query, keys, values, attn_mask=cache.token_mask[:, None, None, :])
    return attention.out_proj(_merge_heads(out))


def _cross_attention(layer: nn.TransformerDecoderLayer, index: int, x: Tensor, cache: DecoderCache) -> Tensor:
    attention = layer.multihead_attn
    dim = attention.embed_dim
    bias = attention.in_proj_bias
    query = F.linear(x, attention.in_proj_weight[:dim], None if bias is None else bias[:dim])
    # The rows of one spectrum become queries of one attention call against that spectrum's keys.
    spectra = cache.cross_keys[index].shape[0]
    query = query.view(spectra, cache.group_size, attention.num_heads, dim // attention.num_heads).transpose(1, 2)
    keys, values = cache.cross_keys[index].to(query.dtype), cache.cross_values[index].to(query.dtype)
    out = F.scaled_dot_product_attention(query, keys, values, attn_mask=cache.memory_mask)
    out = out.transpose(1, 2).reshape(spectra * cache.group_size, 1, dim)
    return attention.out_proj(out)


def _feed_forward(layer: nn.TransformerDecoderLayer, x: Tensor) -> Tensor:
    return layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(x)))))


def decode_step(decoder: nn.TransformerDecoder, x: Tensor, cache: DecoderCache) -> Tensor:
    """Run one new token per row through the decoder, attending to the cached tokens and spectra.

    The new token's mask entry must already be appended to ``cache.token_mask``.

    Args:
        decoder: The model's decoder.
        x: Embedded new tokens, ``(rows, 1, dim)``.
        cache: The decoder cache, each layer's keys and values for the new token are appended to it.

    Returns:
        The decoder output for the new tokens, ``(rows, 1, dim)``.
    """
    for index, layer in enumerate(decoder.layers):
        if layer.norm_first:
            x = x + layer.dropout1(_self_attention(layer, index, layer.norm1(x), cache))
            x = x + layer.dropout2(_cross_attention(layer, index, layer.norm2(x), cache))
            x = x + _feed_forward(layer, layer.norm3(x))
        else:
            x = layer.norm1(x + layer.dropout1(_self_attention(layer, index, x, cache)))
            x = layer.norm2(x + layer.dropout2(_cross_attention(layer, index, x, cache)))
            x = layer.norm3(x + _feed_forward(layer, x))
    if decoder.norm is not None:
        x = decoder.norm(x)
    return x
