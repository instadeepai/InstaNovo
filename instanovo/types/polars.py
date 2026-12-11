"""Extension type definitions for mass spectrometry data.

This module defines Polars extension types that provide semantic meaning
to mass spectrometry data columns. Extension types preserve metadata
when reading/writing data and improve type safety.

See: https://arrow.apache.org/docs/format/Columnar.html#extension-types
"""

from __future__ import annotations

import polars as pl

# --- Extension Type Definitions for MS Data ---


class MzArray(pl.datatypes.BaseExtension):
    """Extension type for Mass-to-Charge (m/z) arrays.

    This extension type wraps pl.List(pl.Float64) to provide semantic
    meaning for m/z values in mass spectrometry data.

    Attributes:
        COLUMN_NAME: The standard column name for this type.
    """

    COLUMN_NAME = "mz_array"

    def __init__(self, metadata: str | None = None) -> None:
        """Initialize MzArray extension type."""
        super().__init__(
            name="instanovo.mz_array",
            storage=pl.List(pl.Float64),
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return "MzArray"

    def _string_repr(self) -> str:
        return "m/z"


class IntensityArray(pl.datatypes.BaseExtension):
    """Extension type for Intensity arrays.

    This extension type wraps pl.List(pl.Float64) to provide semantic
    meaning for intensity values in mass spectrometry data.

    Attributes:
        COLUMN_NAME: The standard column name for this type.
    """

    COLUMN_NAME = "intensity_array"

    def __init__(self, metadata: str | None = None) -> None:
        """Initialize IntensityArray extension type."""
        super().__init__(
            name="instanovo.intensity_array",
            storage=pl.List(pl.Float64),
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return "IntensityArray"

    def _string_repr(self) -> str:
        return "intensity"


class PrecursorMz(pl.datatypes.BaseExtension):
    """Extension type for Precursor m/z values.

    This extension type wraps pl.Float64 to provide semantic
    meaning for precursor m/z values.

    Attributes:
        COLUMN_NAME: The standard column name for this type.
    """

    COLUMN_NAME = "precursor_mz"

    def __init__(self, metadata: str | None = None) -> None:
        """Initialize PrecursorMz extension type."""
        super().__init__(
            name="instanovo.precursor_mz",
            storage=pl.Float64,
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return "PrecursorMz"

    def _string_repr(self) -> str:
        return "precursor_mz"


class PrecursorCharge(pl.datatypes.BaseExtension):
    """Extension type for Precursor charge values.

    This extension type wraps pl.Int64 to provide semantic
    meaning for precursor charge states.

    Attributes:
        COLUMN_NAME: The standard column name for this type.
    """

    COLUMN_NAME = "precursor_charge"

    def __init__(self, metadata: str | None = None) -> None:
        """Initialize PrecursorCharge extension type."""
        super().__init__(
            name="instanovo.precursor_charge",
            storage=pl.Int64,
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return "PrecursorCharge"

    def _string_repr(self) -> str:
        return "charge"


class PrecursorMass(pl.datatypes.BaseExtension):
    """Extension type for Precursor mass values.

    This extension type wraps pl.Float64 to provide semantic
    meaning for precursor mass (neutral mass) values.

    Attributes:
        COLUMN_NAME: The standard column name for this type.
    """

    COLUMN_NAME = "precursor_mass"

    def __init__(self, metadata: str | None = None) -> None:
        """Initialize PrecursorMass extension type."""
        super().__init__(
            name="instanovo.precursor_mass",
            storage=pl.Float64,
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return "PrecursorMass"

    def _string_repr(self) -> str:
        return "mass"


class RetentionTime(pl.datatypes.BaseExtension):
    """Extension type for Retention time values.

    This extension type wraps pl.Float64 to provide semantic
    meaning for chromatographic retention time values.

    Attributes:
        COLUMN_NAME: The standard column name for this type.
    """

    COLUMN_NAME = "retention_time"

    def __init__(self, metadata: str | None = None) -> None:
        """Initialize RetentionTime extension type."""
        super().__init__(
            name="instanovo.retention_time",
            storage=pl.Float64,
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return "RetentionTime"

    def _string_repr(self) -> str:
        return "rt"


# --- Register extension types with Polars ---
# This allows Polars to recognize and properly handle these types when reading/writing data

pl.register_extension_type("instanovo.mz_array", MzArray)
pl.register_extension_type("instanovo.intensity_array", IntensityArray)
pl.register_extension_type("instanovo.precursor_mz", PrecursorMz)
pl.register_extension_type("instanovo.precursor_charge", PrecursorCharge)
pl.register_extension_type("instanovo.precursor_mass", PrecursorMass)
pl.register_extension_type("instanovo.retention_time", RetentionTime)


# --- All MS extension types for iteration ---

MS_TYPES: list[type[MzArray | IntensityArray | PrecursorMz | PrecursorCharge | PrecursorMass | RetentionTime]] = [
    MzArray,
    IntensityArray,
    PrecursorMz,
    PrecursorCharge,
    PrecursorMass,
    RetentionTime,
]

# Required dataset columns
REQUIRED_COLUMNS = [
    MzArray.COLUMN_NAME,
    IntensityArray.COLUMN_NAME,
    PrecursorMz.COLUMN_NAME,
    PrecursorCharge.COLUMN_NAME,
    PrecursorMass.COLUMN_NAME,
]
