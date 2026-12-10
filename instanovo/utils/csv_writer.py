"""Write polars DataFrames to CSV in the layout of InstaNovo's prediction and result files."""

from __future__ import annotations

from pathlib import Path

import polars as pl


def to_csv_layout(df: pl.DataFrame) -> pl.DataFrame:
    """Convert `df` to the column types `write_csv` writes.

    NaN and empty strings become nulls, so they are written as empty fields like any other
    missing value. Booleans become `True`/`False`. List, array, struct and object cells become
    the Python literal of their value, such as `[-0.1, -0.2]` or `['A', 'C']`.
    """
    columns: list[pl.Expr | pl.Series] = []
    for name, dtype in df.schema.items():
        column = pl.col(name)
        if dtype.is_float():
            columns.append(column.fill_nan(None))
        elif dtype == pl.String:
            columns.append(pl.when(column != "").then(column).alias(name))
        elif dtype == pl.Boolean:
            columns.append(pl.when(column).then(pl.lit("True")).when(column.not_()).then(pl.lit("False")).alias(name))
        elif dtype.is_nested() or dtype == pl.Object:
            values = df.get_column(name).to_list()
            columns.append(pl.Series(name, [None if value is None else str(value) for value in values], dtype=pl.String))
        else:
            columns.append(column)
    return df.select(columns)


def write_csv(df: pl.DataFrame, target: str | Path) -> None:
    """Write `df` to `target` as CSV, with the conversions of `to_csv_layout`."""
    to_csv_layout(df).write_csv(target)
