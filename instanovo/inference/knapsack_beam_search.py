from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from instanovo.__init__ import console
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.interfaces import Decodable
from instanovo.inference.knapsack import Knapsack
from instanovo.types import Mass
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

# The longest gap the filter's table stores, the largest value of its one-byte entries
MAX_GAP = 255
# Chart entries moved to the device at a time while the gap table is built
_GAP_BLOCK_ELEMENTS = 1 << 24


class KnapsackBeamSearchDecoder(BeamSearchDecoder):
    """Beam search that also only allows residues from which the precursor mass stays reachable.

    A precomputed knapsack chart records, for every mass up to `knapsack.max_mass`, which residues
    can end a peptide of that mass. Beam search allows a residue when the remaining mass can still
    be matched, this decoder further requires the remaining mass to be one the chart can fill.
    """

    def __init__(
        self,
        model: Decodable,
        knapsack: Knapsack,
        suppressed_residues: Sequence[Token] | None = None,
        keep_invalid_mass_sequences: bool = True,
        float_dtype: torch.dtype = torch.float64,
        use_kv_cache: bool = False,
    ):
        super().__init__(
            model,
            suppressed_residues=suppressed_residues,
            mass_scale=knapsack.mass_scale,
            keep_invalid_mass_sequences=keep_invalid_mass_sequences,
            float_dtype=float_dtype,
            use_kv_cache=use_kv_cache,
        )
        self.knapsack = knapsack
        # Shares the knapsack's memory rather than copying it: the chart of a large
        # vocabulary is several gigabytes.
        self.chart = torch.from_numpy(self.knapsack.chart)
        # The chart in the form the filter reads, see `_gaps_on`
        self._gaps: Tensor | None = None
        self._residue_columns: Tensor | None = None
        self._warned_beyond_chart = False

    @classmethod
    def from_file(
        cls,
        model: Decodable,
        path: str,
        suppressed_residues: Sequence[Token] | None = None,
        float_dtype: torch.dtype = torch.float64,
        use_kv_cache: bool = False,
    ) -> KnapsackBeamSearchDecoder:
        """Initialize a decoder by loading a saved knapsack.

        Args:
            model: The model to be decoded from.
            path: The path to the directory where the knapsack
                        was saved to.
            suppressed_residues: Residues to forbid at inference, passed on to the constructor.
            float_dtype: The floating point dtype to use.
            use_kv_cache: Whether to decode incrementally from a key/value cache.

        Returns:
            The decoder.
        """
        knapsack = Knapsack.from_file(path=path)
        return cls(
            model=model,
            knapsack=knapsack,
            suppressed_residues=suppressed_residues,
            float_dtype=float_dtype,
            use_kv_cache=use_kv_cache,
        )

    def _gaps_on(self, device: torch.device) -> Tensor:
        """The chart as gap lengths, built on `device` the first time it is needed there.

        `gaps[m, r]` is how far above mass `m` the next mass with `chart[m, r]` set lies, so it is 0
        where the chart is set. A gap of `MAX_GAP` or more is stored as `MAX_GAP`. The table takes one
        byte per entry, like the chart.

        The table is built in blocks of rows, so the whole chart is never on the device at once. Each
        block also reads the `MAX_GAP` rows above it. Its gaps start as 0 or `MAX_GAP` and are then
        shortened with the gaps 1, 2, 4, ..., 128 rows higher up, which covers every gap below `MAX_GAP`.
        """
        if self._gaps is not None and self._gaps.device == device:
            return self._gaps
        self._gaps = None
        mass_dim, vocab_size = self.chart.shape
        gaps = torch.empty((mass_dim, vocab_size), dtype=torch.uint8, device=device)
        block_rows = max(1, _GAP_BLOCK_ELEMENTS // vocab_size)
        for start in range(0, mass_dim, block_rows):
            stop = min(mass_dim, start + block_rows)
            block = self.chart[start : min(mass_dim, stop + MAX_GAP)].to(device)
            block_gaps = torch.full((stop - start + MAX_GAP, vocab_size), MAX_GAP, dtype=torch.int16, device=device)
            # Rows past the chart's last row hold no set mass, so they keep `MAX_GAP`
            block_gaps[: block.shape[0]].masked_fill_(block, 0)
            shift = 1
            while shift < MAX_GAP:
                block_gaps[:-shift] = torch.minimum(block_gaps[:-shift], block_gaps[shift:] + shift)
                shift *= 2
            gaps[start:stop] = block_gaps[: stop - start].clamp(max=MAX_GAP)
        self._gaps = gaps
        self._residue_columns = torch.arange(vocab_size, device=device).view(1, -1)
        return gaps

    def _filter_knapsack(
        self,
        remaining_mass: Float[Mass, " batch"],
        tolerance_da: Float[Mass, " batch"],
        tolerance_da_expanded: Float[Mass, "batch residue"],
    ) -> Bool[Tensor, "batch residue"]:
        gaps = self._gaps_on(remaining_mass.device)
        top_row = self.chart.shape[0] - 1

        # The window of chart rows each sequence's remaining mass may fall in
        lower_bound = ((remaining_mass - tolerance_da).unsqueeze(1) * self.mass_scale).round().long()  # [batch_size, 1]
        upper_bound = ((remaining_mass + tolerance_da).unsqueeze(1) * self.mass_scale).round().long()  # [batch_size, 1]

        # The chart stops at `knapsack.max_mass`, so it has nothing to say about a remainder
        # past its last row. Those rows decode unconstrained rather than against whatever the
        # clamped last row happens to hold, the constraint applies again as soon as enough
        # mass has been consumed for the remainder to fall back inside the chart.
        beyond_chart = lower_bound > top_row  # [batch_size, 1]
        if beyond_chart.any() and not self._warned_beyond_chart:
            logger.warning(
                f"Remaining mass above the knapsack's {self.knapsack.max_mass} Da ceiling; "
                "those spectra are decoded without the knapsack constraint until their "
                "remaining mass falls below it. Rebuild the knapsack with a larger `max_mass` "
                "to constrain them."
            )
            self._warned_beyond_chart = True

        # Both bounds take the same ceiling, so a window is never empty
        lower_bound = lower_bound.clamp(min=0, max=top_row)
        upper_bound = upper_bound.clamp(min=0, max=top_row)

        # A residue is allowed when its column is set somewhere in the window. One read of the gap
        # table answers that for the `MAX_GAP` rows from where it is read, so the window is read
        # every `MAX_GAP` rows, as often as the widest window in the batch needs.
        reads = int((upper_bound - lower_bound).max().item()) // MAX_GAP + 1
        allowed = torch.zeros((remaining_mass.shape[0], self.chart.shape[1]), dtype=torch.bool, device=remaining_mass.device)
        row = lower_bound
        for _ in range(reads):
            gap = gaps[row.clamp(max=top_row), self._residue_columns].long()  # [batch_size, vocab_size]
            allowed |= (gap < MAX_GAP) & (row + gap <= upper_bound)
            row = row + MAX_GAP

        return allowed | beyond_chart  # [batch_size, vocab_size]

    def _feasible_residues(
        self,
        remaining_mass: torch.Tensor,
        tolerance_da: torch.Tensor,
        tolerance_da_expanded: torch.Tensor,
    ) -> torch.Tensor:
        """The residues the knapsack chart allows for each remaining mass.

        Args:
            remaining_mass: The remaining mass budget of each beam.
            tolerance_da: The mass tolerance of each beam, in Daltons.
            tolerance_da_expanded: `tolerance_da` expanded across the vocabulary.

        Returns:
            Whether the chart allows each residue for each beam.
        """
        return self._filter_knapsack(
            remaining_mass=remaining_mass,
            tolerance_da=tolerance_da,
            tolerance_da_expanded=tolerance_da_expanded,
        )
