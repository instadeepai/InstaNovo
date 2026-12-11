from __future__ import annotations

import asyncio
import atexit
import base64
import glob
import os
import random
import re
import shutil
import tempfile
import time
import uuid
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload
from xml.sax.saxutils import quoteattr

import numpy as np
import polars as pl
import pyarrow as pa
from datasets import Dataset, Features, IterableDataset, Sequence, Value, VerificationMode, load_dataset
from datasets.download.download_config import DownloadConfig
from matchms import Spectrum
from matchms.exporting import save_as_mgf
from matchms.importing import load_from_mgf

from instanovo.constants import (
    ANNOTATED_COLUMN,
    ANNOTATION_ERROR,
    MISSING_ANNOTATION_PLACEHOLDERS,
    PROTON_MASS_AMU,
)

if TYPE_CHECKING:
    import pandas as pd

    from instanovo.utils.metrics import Metrics
from instanovo.__init__ import __version__, console
from instanovo.types import (
    MS_TYPES,
    IntensityArray,
    MzArray,
    PrecursorCharge,
    PrecursorMass,
    PrecursorMz,
    RetentionTime,
)
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.csv_writer import write_csv
from instanovo.utils.msreader import DEFAULT_BATCH_SIZE, iter_mzml, iter_mzxml, precursor_charge, read_mzml, read_mzxml, xml_spectra_format

logger = ColorLog(console, __name__).logger

# Paths with this prefix are files in a Hugging Face repository, read in place.
HF_PREFIX = "hf://"


def _decimal(value: float) -> str:
    """Format a number in positional notation, as XML decimal and duration values require."""
    return str(np.format_float_positional(value, trim="-"))


# Peak list columns that a CSV holds as JSON arrays of numbers.
CSV_PEAK_LIST_COLUMNS = (MzArray.COLUMN_NAME, IntensityArray.COLUMN_NAME)


def _peak_lists_from_json(df: pl.DataFrame) -> pl.DataFrame:
    """Parse the peak list columns a CSV holds as JSON arrays back into lists of floats."""
    return df.with_columns(
        pl.col(name).str.json_decode(pl.List(pl.Float64)) for name in CSV_PEAK_LIST_COLUMNS if name in df.columns and df.schema[name] == pl.String
    )


@dataclass(frozen=True, kw_only=True)
class AnnotationCounts:
    """How many of a file's rows lack an annotation, out of how many."""

    missing: int
    rows: int


# What to tell a user whose spectra lack a precursor charge.
NO_CHARGE_ADVICE = (
    "InstaNovo needs the charge of each precursor, which data-dependent acquisition (DDA) records. "
    "Data-independent acquisition (DIA) data has none and is not supported. "
    "See https://instadeepai.github.io/InstaNovo/how-to/using_custom_datasets/#what-each-spectrum-needs"
)


class SpectrumDataFrame:
    """Spectra data class.

    A data class for interacting with mass spectra data, including loading, processing,
    and saving mass spectrometry data in various formats such as Parquet, MGF, and others.

    Supports lazy loading, shuffling, and handling of large datasets by processing them
    in chunks.

    Attributes:
        is_annotated: Whether the dataset is annotated with peptide sequences.
        has_predictions: Whether the dataset contains predictions.
        is_lazy: Whether lazy loading mode is used.
    """

    def __init__(
        self,
        df: pl.DataFrame | None = None,
        file_paths: str | list[str] | None = None,
        is_annotated: bool = False,
        has_predictions: bool = False,
        is_lazy: bool = False,
        shuffle: bool = False,
        preshuffle_across_shards: bool = True,
        max_shard_size: int = 100_000,
        custom_load_fn: Callable | None = None,
        column_mapping: Mapping[str, str] | None = None,
        add_source_file_column: bool = False,
        preprocess_fn: Callable | None = None,
        force_convert_to_native: bool = False,
        verbose: bool = False,
        add_spectrum_id: bool = False,
        force_spectrum_id: bool = False,
        exclude_rows: Mapping[str, list[int]] | None = None,
    ) -> None:
        """Initialize SpectrumDataFrame.

        Args:
            df: In-memory polars DataFrame with mass spectra data.
            file_paths: Path(s) to the input data files.
            is_annotated: Whether the dataset is annotated.
            has_predictions: Whether predictions are present in the dataset.
            is_lazy: Whether to use lazy loading mode.
            shuffle: Whether to shuffle the dataset.
            preshuffle_across_shards: When shuffling sharded native files, also shuffle rows across the shards,
                not only the order of the shards.
            max_shard_size: Maximum size of data shards for chunking large datasets.
            custom_load_fn: Custom function for loading data files.
            column_mapping: Mapping of columns to rename.
            add_source_file_column: Add source file column to the data.
            preprocess_fn: Preprocess function for the data on load.
            force_convert_to_native: Force conversion to native format.
            verbose: Whether to print verbose output.
            add_spectrum_id: Add spectrum id column to the data.
            force_spectrum_id: Force addition of spectrum id column to the data.
            exclude_rows: Rows to leave out, as 0-based positions per Parquet file as stored (see `exclude_rows`).
                Applied before any shuffle across shards. Needs lazy loading of Parquet files.

        Raises:
            ValueError: If neither `df` nor `file_paths` is specified, or both are given, or rows are to be
                excluded from data that isn't lazily loaded Parquet.
            FileNotFoundError: If no files are found matching the given `file_paths`.
        """
        self._is_annotated: bool = is_annotated
        self._has_predictions: bool = has_predictions  # if we have outputs/predictions
        self._is_lazy: bool = is_lazy  # or streaming
        self._shuffle: bool = shuffle
        self._max_shard_size = max_shard_size
        self._add_source_file_column = add_source_file_column
        self._verbose = verbose
        self.executor = None
        self._temp_directory = None
        # String representation values:
        self.max_items_per_column = 3
        self.max_colname_length = 20
        self.preprocess_fn = preprocess_fn
        self.df: pl.DataFrame | None = None

        if df is None and file_paths is None:
            raise ValueError("Must specify either df or file_paths, both are None.")

        # native refers to data being stored as a list of parquet files.
        self._is_native = file_paths is not None
        if df is not None and self._is_native:
            raise ValueError("Must specify either df or file_paths, not both.")

        if self._is_native:
            # Get all file paths
            self._file_paths = SpectrumDataFrame._convert_file_paths(cast(str | list[str], file_paths))

            if len(self._file_paths) == 0:
                raise FileNotFoundError(f"No files matching '{file_paths}' were found.")

            # If any of the files are not .parquet, create a tempdir with the converted files.
            if not all(fp.lower().endswith(".parquet") for fp in self._file_paths) or force_convert_to_native:
                # If lazy make tempdir, if not convert to non-native and load all contents into df
                # Only iterate over non-parquet files
                df_iterator = SpectrumDataFrame.get_data_shards(
                    self._file_paths,
                    max_shard_size=self._max_shard_size,
                    custom_load_fn=custom_load_fn,
                    column_mapping=column_mapping,
                    add_source_file_column=add_source_file_column,
                    force_convert_to_native=force_convert_to_native,
                    add_spectrum_id_column=add_spectrum_id,
                    verbose=verbose,
                )

                if self._is_lazy:
                    self._temp_directory = tempfile.mkdtemp()

                    new_file_paths = [fp for fp in self._file_paths if (fp.lower().endswith(".parquet") and not force_convert_to_native)]
                    for temp_df in df_iterator:
                        temp_parquet_path = os.path.join(self._temp_directory, f"temp_{uuid.uuid4().hex}.parquet")
                        # Strip extension types before writing - they're not portable
                        SpectrumDataFrame._strip_extension_types(temp_df).write_parquet(temp_parquet_path)
                        new_file_paths.append(temp_parquet_path)
                        self._log(f"Saving temporary file to {temp_parquet_path}")
                    self._file_paths = new_file_paths
                else:
                    self.df = None
                    for temp_df in df_iterator:
                        temp_df = SpectrumDataFrame._map_columns(temp_df, column_mapping=column_mapping)
                        temp_df = SpectrumDataFrame._cast_columns(temp_df)
                        if self.df is None:
                            self.df = temp_df
                        else:
                            self.df = SpectrumDataFrame._concat_dataframes(self.df, temp_df)

                    # Ensure parquet files are re-added
                    for fp in self._file_paths:
                        if not fp.lower().endswith(".parquet") or force_convert_to_native:
                            continue
                        temp_df = SpectrumDataFrame._map_columns(pl.read_parquet(fp), column_mapping=column_mapping)
                        temp_df = SpectrumDataFrame._cast_columns(temp_df)
                        temp_df = SpectrumDataFrame._ensure_experiment_name(
                            temp_df,
                            fp,
                            add_source=add_source_file_column,
                            force_source=True,
                            add_spectrum_id=add_spectrum_id,
                            force_spectrum_id=force_spectrum_id,
                        )
                        if self.df is None:
                            self.df = temp_df
                        else:
                            self.df = SpectrumDataFrame._concat_dataframes(self.df, temp_df)

                    # Native is disabled if not lazy
                    self._is_native = False
                    self._file_paths = []
            elif not self._is_lazy:
                # Loaded native, convert to lazy
                self.df = None
                for fp in self._file_paths:
                    temp_df = SpectrumDataFrame._map_columns(pl.read_parquet(fp), column_mapping=column_mapping)
                    temp_df = SpectrumDataFrame._cast_columns(temp_df)
                    temp_df = SpectrumDataFrame._ensure_experiment_name(
                        temp_df,
                        fp,
                        add_source=add_source_file_column,
                        force_source=True,
                        add_spectrum_id=add_spectrum_id,
                        force_spectrum_id=force_spectrum_id,
                    )
                    if self.df is None:
                        self.df = temp_df
                    else:
                        self.df = SpectrumDataFrame._concat_dataframes(self.df, temp_df)

                # Native is disabled if not lazy
                self._is_native = False
                self._file_paths = []

            # Create filter series for native mode
            if self._file_paths is not None:
                with ThreadPoolExecutor() as executor:
                    # Process files in parallel
                    self._filter_series_per_file = dict(executor.map(SpectrumDataFrame._create_filter_series, self._file_paths))
        else:
            # When a DataFrame is passed directly, apply column casting
            assert df is not None
            self.df = SpectrumDataFrame._cast_columns(df)

        # Check all columns
        self._log("Verifying loaded data")
        self._check_type_spec()
        self._reset_current_file()

        if preprocess_fn is not None and not self._is_lazy:
            self._log("Preprocessing data in memory.")
            self.df = preprocess_fn(self.df)

        # Positions refer to the files as stored, so rows are excluded before a shuffle across shards rewrites them.
        self.excluded_rows = 0
        if exclude_rows:
            self.excluded_rows = self.exclude_rows(exclude_rows)

        if self._shuffle:
            if self._is_native:
                if preshuffle_across_shards:
                    self._preshuffle_files()
                self._shuffle_file_order()
            else:
                assert self.df is not None
                self.df = SpectrumDataFrame._shuffle_df(self.df)
        elif self._is_native:
            # Sort the files so every process reads them in the same order.
            self._file_paths.sort()
            self._update_file_indices()

        if self._is_lazy:
            # When lazy loading, use async loaders to keep next file ready at all times.
            self.executor = ThreadPoolExecutor(max_workers=1)
            # Python 3.14's get_event_loop() no longer creates a loop when none is set.
            try:
                self.loop = asyncio.get_event_loop()
            except RuntimeError:
                self.loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self.loop)
            self._next_file: str | None = None  # Future file name
            self._next_file_future: pl.DataFrame | None = None  # Future file data
            self._preload_task: asyncio.Task | None = None

    @staticmethod
    def _create_filter_series(file_path: str) -> tuple[str, pl.Series]:
        # Use lazy evaluation to get height without loading full data
        height = pl.scan_parquet(file_path).select(pl.len()).collect().item()
        return file_path, pl.Series(np.ones(height, dtype=bool))

    @staticmethod
    def _shuffle_df(df: pl.DataFrame) -> pl.DataFrame:
        """Shuffle the rows of the given DataFrame."""
        shuffled_indices = np.random.permutation(len(df))
        return df[shuffled_indices]

    @staticmethod
    def _sanitise_peptide(peptide: str) -> str:
        """Sanitise peptide sequence."""
        # Some datasets save sequence wrapped with _ or .
        if peptide is None:
            return None
        if len(peptide) >= 2 and peptide[0] == "_" and peptide[-1] == "_":
            peptide = peptide[1:-1]
        if len(peptide) >= 2 and peptide[0] == "." and peptide[-1] == ".":
            peptide = peptide[1:-1]
        return peptide

    @staticmethod
    def _missing_annotation() -> pl.Expr:
        """Expression that is true for rows whose sequence annotation is missing.

        A sequence is missing if it is null, or if, after surrounding whitespace and a `_..._` or
        `....` wrapper are removed, it is empty or a placeholder for a missing value such as "None"
        or "nan".
        """
        sequence = pl.col(ANNOTATED_COLUMN).cast(pl.Utf8)
        label = sequence.str.strip_chars().str.replace(r"^_(.*)_$", "${1}").str.replace(r"^\.(.*)\.$", "${1}").str.strip_chars()
        return sequence.is_null() | label.is_in(["", *MISSING_ANNOTATION_PLACEHOLDERS])

    @staticmethod
    def _annotation_error(num_missing: int, num_rows: int) -> ValueError:
        placeholders = ", ".join(f"'{x}'" for x in MISSING_ANNOTATION_PLACEHOLDERS)
        return ValueError(
            f"{ANNOTATION_ERROR} {num_missing:,d} of {num_rows:,d} rows have no sequence: "
            f"null, empty, or a missing-value placeholder ({placeholders})."
        )

    @staticmethod
    def _ensure_experiment_name(
        df: pl.DataFrame,
        file_path: str,
        add_source: bool = False,
        force_source: bool = False,
        add_spectrum_id: bool = False,
        force_spectrum_id: bool = False,
        row_offset: int = 0,
        seen_spectrum_ids: Counter[str] | None = None,
    ) -> pl.DataFrame:
        """Ensure experiment_name is a column in the df.

        Args:
            df: The frame to annotate.
            file_path: Source file, used for the experiment name and source column.
            add_source: Add a ``source_file`` column.
            force_source: Overwrite an existing ``source_file``.
            add_spectrum_id: Add a ``spectrum_id`` column.
            force_spectrum_id: Overwrite an existing ``spectrum_id``.
            row_offset: Rows of this file already seen. Only the fallback
                spectrum id uses it, and only because that id is the row number:
                a file read in batches would otherwise start again from zero in
                every batch and give several spectra the same id.
            seen_spectrum_ids: Spectrum ids from earlier batches of this file, so a repeated scan
                number across batches is suffixed too. Updated in place.

        Returns:
            `df` with the requested columns added.
        """
        if "experiment_name" not in df.columns:
            exp_name = Path(file_path).stem
            df = df.with_columns(pl.lit(exp_name).alias("experiment_name").cast(pl.Utf8))
        if add_source and (("source_file" not in df.columns) or force_source):
            df = df.with_columns(pl.lit(file_path).alias("source_file").cast(pl.Utf8))
        if add_spectrum_id and (("spectrum_id" not in df.columns) or force_spectrum_id):
            df = SpectrumDataFrame._with_spectrum_id(df, row_offset=row_offset, seen=seen_spectrum_ids)
        return df

    @staticmethod
    def _with_spectrum_id(df: pl.DataFrame, row_offset: int = 0, seen: Counter[str] | None = None) -> pl.DataFrame:
        """Add a `spectrum_id` column of `<experiment_name>:<scan_number>`.

        A spectrum without a scan number is identified by its position in the file instead,
        `spectrum_index` if present, else its row number.

        Scan numbers are read from the file, so nothing makes them unique: a file may repeat
        one, and a spectrum with no scan number falls back to a position that another
        spectrum may carry as its scan. Readers key on this column -- refinement builds one
        prediction per `spectrum_id` -- so a repeated id would quietly give two spectra the
        same prediction. Every repeat after the first is therefore suffixed `#<occurrence>`,
        which neither a scan number nor a position can produce.

        Args:
            df: Spectra of one file, or one batch of it.
            row_offset: Rows of this file in earlier batches, so positions continue across batches.
            seen: How often each `spectrum_id` occurred in earlier batches of this file. It is
                updated in place, so a repeat in a later batch is suffixed as one in the same batch is.

        Returns:
            `df` with a `spectrum_id` column.
        """
        if "scan_number" not in df.columns:
            logger.warning("Scan number column not found. Identifying spectra by their position in the file.")
        if "spectrum_index" in df.columns:
            position = pl.col("spectrum_index")
        else:
            position = pl.int_range(pl.len(), dtype=pl.Int64) + row_offset
        if "scan_number" in df.columns:
            spectrum_ref = pl.coalesce(pl.col("scan_number"), position).cast(pl.Utf8)
        else:
            spectrum_ref = position.cast(pl.Utf8)
        df = df.with_columns((pl.col("experiment_name") + ":" + spectrum_ref).alias("spectrum_id"))

        occurrence = pl.int_range(pl.len()).over("spectrum_id") + 1
        if seen:
            occurrence = occurrence + pl.col("spectrum_id").replace_strict(dict(seen), default=0, return_dtype=pl.Int64)
        counts = df["spectrum_id"].value_counts()
        if seen is not None:
            seen.update(dict(zip(counts["spectrum_id"].to_list(), counts["count"].to_list(), strict=True)))
        df = df.with_columns(occurrence.alias("_occurrence"))
        repeats = int((df["_occurrence"] > 1).sum())
        if repeats:
            logger.warning(
                f"{repeats} spectra repeat the scan number or position of an earlier spectrum. "
                "Their spectrum_id carries a '#<occurrence>' suffix so that it names one spectrum."
            )
            df = df.with_columns(
                pl.when(pl.col("_occurrence") > 1)
                .then(pl.col("spectrum_id") + "#" + pl.col("_occurrence").cast(pl.Utf8))
                .otherwise(pl.col("spectrum_id"))
                .alias("spectrum_id")
            )
        return df.drop("_occurrence")

    @staticmethod
    def _map_columns(df: pl.DataFrame, column_mapping: Mapping[str, str] | None = None) -> pl.DataFrame:
        """Rename columns as `column_mapping` says.

        A column whose new name is already taken fills that column's missing values, and is then dropped.
        Where both columns hold a value, the column already named the target keeps its own.
        Example: a file with `Scan number` and `scan_number` keeps `scan_number`, with `Scan number`
        wherever `scan_number` is null.

        Args:
            df: The DataFrame to rename columns of.
            column_mapping: Mapping of current column names to new names.

        Returns:
            The DataFrame with its columns renamed.

        Raises:
            ValueError: If a column's values can't be cast to the type of the column it fills.
        """
        if column_mapping is None:
            return df
        for source, target in column_mapping.items():
            if source not in df.columns or source == target:
                continue
            if target not in df.columns:
                df = df.rename({source: target})
                continue
            try:
                df = df.with_columns(pl.col(source).cast(df.schema[target]))
            except pl.exceptions.PolarsError as e:
                raise ValueError(
                    f"Column '{source}' maps onto the existing column '{target}', but its values can't be cast to {df.schema[target]}."
                ) from e
            both = pl.col(source).is_not_null() & pl.col(target).is_not_null()
            differ = df.select((both & (pl.col(source) != pl.col(target))).sum()).item()
            if differ:
                logger.warning(f"{differ:,d} rows have a different value in '{source}' than in '{target}'. These rows keep '{target}'.")
            df = df.with_columns(pl.coalesce(pl.col(target), pl.col(source)).alias(target)).drop(source)
            logger.info(f"Column '{source}' maps onto the existing column '{target}', so it fills that column's missing values.")
        return df

    @staticmethod
    def _cast_columns(df: pl.DataFrame, use_extension_types: bool = True) -> pl.DataFrame:
        """Cast the columns of the DataFrame to the appropriate data types.

        Args:
            df: The DataFrame to cast columns on.
            use_extension_types: If True, use extension types for all MS columns.
                If False, use standard Polars types. Defaults to True.

        Returns:
            DataFrame with columns cast to the appropriate types.
        """
        cast_expressions = []
        ext_expressions = []

        for ext_type_cls in MS_TYPES:
            col_name = ext_type_cls.COLUMN_NAME
            if col_name not in df.columns:
                continue

            col_dtype = df[col_name].dtype
            ext_type = ext_type_cls()
            storage_type = ext_type.ext_storage()

            # Check if column is already an extension type
            is_already_extension = hasattr(col_dtype, "ext_storage")

            if is_already_extension:
                # Column already has extension type - skip casting
                if not use_extension_types:
                    # User wants storage types, convert extension to storage
                    cast_expressions.append(pl.col(col_name).ext.storage().alias(col_name))
                # else: already extension type and user wants extension types - do nothing
            else:
                # Column has standard type - cast to storage type first
                cast_expressions.append(pl.col(col_name).cast(storage_type))

                # Queue extension type conversion if enabled
                if use_extension_types:
                    ext_expressions.append((col_name, ext_type))

        # Apply casts (either storage type casts or extension-to-storage conversions)
        if cast_expressions:
            df = df.with_columns(cast_expressions)

        # Then apply extension type conversions for columns that weren't already extension types
        # Extension types use ext.to() instead of cast()
        if ext_expressions:
            ext_exprs = [pl.col(col_name).ext.to(ext_type) for col_name, ext_type in ext_expressions]
            df = df.with_columns(ext_exprs)

        return df

    @staticmethod
    def _strip_extension_types(df: pl.DataFrame) -> pl.DataFrame:
        """Strip extension types from a DataFrame, converting to storage types.

        This is needed when writing parquet files that will be read by tools
        that don't support Polars extension types (e.g., HuggingFace datasets).

        Args:
            df: DataFrame potentially containing extension-typed columns.

        Returns:
            DataFrame with extension types converted to their storage types.
        """
        strip_expressions = []
        for col_name in df.columns:
            col_dtype = df[col_name].dtype
            if hasattr(col_dtype, "ext_storage"):
                # Convert extension type to storage type
                strip_expressions.append(pl.col(col_name).ext.storage().alias(col_name))

        if strip_expressions:
            df = df.with_columns(strip_expressions)
        return df

    @staticmethod
    def _is_glob(path: str) -> bool:
        return "*" in path or "?" in path or "[" in path

    @staticmethod
    def _expand_glob(path: str) -> list[str]:
        """The files a glob matches: local paths, or ``hf://`` paths in a Hugging Face repository.

        A Hugging Face path reads ``hf://datasets/<owner>/<name>@<revision>/<path>``. Its matches are sorted and keep
        the ``hf://`` prefix, so Polars reads them from the Hub without a local copy.
        """
        if path.startswith(HF_PREFIX):
            from huggingface_hub import HfFileSystem

            return sorted(HF_PREFIX + match for match in HfFileSystem().glob(path.removeprefix(HF_PREFIX)))
        return glob.glob(path)

    @staticmethod
    def _convert_file_paths(file_paths: str | list[str]) -> list[str]:
        """Convert a string or list of file paths to a list of file paths.

        Args:
            file_paths: File path or list of file paths.

        Returns:
            A list of resolved file paths.

        Raises:
            ValueError: If input is a directory or not a valid file path.
        """
        if isinstance(file_paths, str):
            if os.path.isdir(file_paths):
                raise ValueError("Input must be a string (filepath or glob) or a list of file paths. Found directory.")
            if SpectrumDataFrame._is_glob(file_paths):
                # Glob notation: path/to/data/*.parquet
                return SpectrumDataFrame._expand_glob(file_paths)
            else:
                # Single file
                return [file_paths]
        elif not isinstance(file_paths, list):
            raise ValueError("Input must be a string (filepath or glob) or a list of file paths.")

        # Expand if list of globs
        file_paths = list(
            chain.from_iterable([SpectrumDataFrame._expand_glob(path) if SpectrumDataFrame._is_glob(path) else [path] for path in file_paths])
        )

        return file_paths

    @staticmethod
    def _concat_dataframes(df1: pl.DataFrame, df2: pl.DataFrame) -> pl.DataFrame:
        df1_columns = set(df1.columns)
        df2_columns = set(df2.columns)

        # Find missing columns in both DataFrames
        missing_in_df1 = df2_columns - df1_columns
        missing_in_df2 = df1_columns - df2_columns

        # Add missing columns to df1 with None values
        for col in missing_in_df1:
            df1 = df1.with_columns(pl.lit(None).cast(df2[col].dtype).alias(col))

        # Add missing columns to df2 with None values
        for col in missing_in_df2:
            df2 = df2.with_columns(pl.lit(None).cast(df1[col].dtype).alias(col))

        # Rearrange df2 to have the same order as df1
        df2 = df2.select(df1.columns)

        return pl.concat([df1, df2], how="vertical_relaxed")

    @staticmethod
    def get_data_shards(
        file_paths: list[str],
        custom_load_fn: Callable | None = None,
        column_mapping: Mapping[str, str] | None = None,
        max_shard_size: int = 100_000,
        add_source_file_column: bool = False,
        force_convert_to_native: bool = False,
        add_spectrum_id_column: bool = False,
        verbose: bool = False,
    ) -> Iterator[pl.DataFrame]:
        """Load data files into DataFrames one at a time to save memory.

        Args:
            file_paths: List of file paths to be loaded.
            custom_load_fn: Custom function to load the files.
            column_mapping: Mapping of columns to rename.
            max_shard_size: Maximum size of data shards.
            add_source_file_column: Whether to add the source file column.
            force_convert_to_native: Force conversion to native format.
            add_spectrum_id_column: Whether to add spectrum id column.
            verbose: Whether to log progress.

        Yields:
            DataFrames containing mass spectra data.
        """
        column_mapping = column_mapping or {}
        current_shard = None
        for i, fp in enumerate(file_paths, 1):
            if verbose:
                logger.info(f"Loading file {i:03,d} of {len(file_paths):03,d}: {fp}")

            if fp.endswith(".parquet") and not force_convert_to_native:
                continue

            if custom_load_fn is not None:
                loaded = custom_load_fn(fp)
                frames = None if loaded is None else iter([loaded])
            else:
                # mzML and mzXML arrive a batch of spectra at a time, so one
                # large acquisition is never held whole, every other format
                # still arrives as a single frame.
                frames = SpectrumDataFrame._iter_from_any(fp, batch_size=max_shard_size)

            if frames is None:
                logger.warning(f"Unknown filetype of {fp}. Skipping.")
                continue

            rows_of_this_file = 0
            seen_spectrum_ids: Counter[str] = Counter()
            for df in frames:
                df = SpectrumDataFrame._ensure_experiment_name(
                    df,
                    file_path=fp,
                    add_source=add_source_file_column,
                    add_spectrum_id=add_spectrum_id_column,
                    row_offset=rows_of_this_file,
                    seen_spectrum_ids=seen_spectrum_ids,
                )
                rows_of_this_file += len(df)

                df = SpectrumDataFrame._map_columns(df, column_mapping=column_mapping)
                df = SpectrumDataFrame._cast_columns(df)

                # If df > shard_size, split it up first
                while len(df) > max_shard_size:
                    yield df[:max_shard_size]
                    df = df[max_shard_size:]

                # Assumes df < shard_size
                if current_shard is None:
                    current_shard = df
                elif len(current_shard) + len(df) < max_shard_size:
                    current_shard = SpectrumDataFrame._concat_dataframes(current_shard, df)
                else:
                    yield SpectrumDataFrame._concat_dataframes(current_shard, df[: (max_shard_size - len(current_shard))])
                    current_shard = df[(max_shard_size - len(current_shard)) :]
        if current_shard is not None:
            yield current_shard

    def check_values(self, min_value: float, max_value: float, column_name: str) -> bool:
        """Check the values of the DataFrame to ensure they are within the specified range.

        Args:
            min_value: The minimum value.
            max_value: The maximum value.
            column_name: The name of the column to check.

        Returns:
            True if all values are within the range, False otherwise.
        """
        return not self.out_of_range_counts(min_value, max_value, column_name)

    def out_of_range_counts(self, min_value: float, max_value: float, column_name: str) -> dict[Any, int]:
        """Count the rows whose value lies outside a range, per value.

        Args:
            min_value: The minimum value.
            max_value: The maximum value.
            column_name: The name of the column to check.

        Returns:
            The number of rows with each out-of-range value, None counts missing values.
        """
        min_value = min_value or -np.inf
        max_value = max_value or np.inf

        def counts(frame: pl.LazyFrame | pl.DataFrame, dtype: Any) -> pl.DataFrame:
            # Extension-typed columns are compared on their storage values.
            column = pl.col(column_name).ext.storage() if hasattr(dtype, "ext_storage") else pl.col(column_name)
            return (
                frame.lazy()
                .select(column.alias(column_name))
                .filter(pl.col(column_name).is_null() | (pl.col(column_name) < min_value) | (pl.col(column_name) > max_value))
                .group_by(column_name)
                .len()
                .collect()
            )

        totals: dict[Any, int] = {}
        if self._is_native:
            frames = [(pl.scan_parquet(fp), pl.scan_parquet(fp).collect_schema()[column_name]) for fp in self._file_paths]
        else:
            assert self.df is not None
            frames = [(self.df, self.df[column_name].dtype)]
        for frame, dtype in frames:
            for value, n in counts(frame, dtype).iter_rows():
                totals[value] = totals.get(value, 0) + n
        return totals

    def count_rows(self, predicate: pl.Expr) -> int:
        """Count the rows that satisfy `predicate`.

        Columns with an extension type are compared as their storage values. In lazy mode, the files
        are scanned one at a time, reading only the columns `predicate` names.

        Args:
            predicate: A boolean expression over the dataset's columns.

        Returns:
            The number of matching rows.
        """
        columns = list(dict.fromkeys(predicate.meta.root_names()))

        def count(frame: pl.LazyFrame) -> int:
            schema = frame.collect_schema()
            unwrapped = [pl.col(c).ext.storage().alias(c) if hasattr(schema[c], "ext_storage") else pl.col(c) for c in columns]
            return int(frame.select(unwrapped).filter(predicate).select(pl.len()).collect().item())

        if self._is_native:
            return sum(count(pl.scan_parquet(fp).filter(self._filter_series_per_file[fp])) for fp in self._file_paths)
        assert self.df is not None
        return count(self.df.lazy())

    def filter_rows(self, filter_fn: Callable) -> None:
        """Apply a filter function to rows of the DataFrame.

        Args:
            filter_fn: Function used to filter rows.
        """
        if self._is_native:
            for fp in self._file_paths:
                df = pl.scan_parquet(fp).collect()
                new_filter = df.select(
                    [
                        pl.struct(df.columns).map_elements(filter_fn, return_dtype=pl.Boolean).alias("result"),
                    ]
                )["result"]
                self._filter_series_per_file[fp] &= new_filter

            self._reset_current_file()
            if not self._shuffle:
                self._update_file_indices()
        else:
            assert self.df is not None
            new_filter = self.df.select(
                [
                    pl.struct(self.df.columns).map_elements(filter_fn, return_dtype=pl.Boolean).alias("result"),
                ]
            )["result"]
            self.df = self.df.filter(new_filter)

    def exclude_rows(self, rows_by_file: Mapping[str, list[int]]) -> int:
        """Drop rows given by their position in their source Parquet file.

        A key matches a loaded file by resolved path, else by file name, which must then be unique among the loaded
        files. Positions are 0-based rows of the file as stored, so call this before rows are shuffled across shards.

        Args:
            rows_by_file: Row positions to drop, per file.

        Returns:
            The number of rows newly dropped.

        Raises:
            ValueError: If the data isn't natively loaded Parquet, a key matches no loaded file or several, or a
                position is out of range.
        """
        if not self._is_native:
            raise ValueError("Excluding rows needs lazily loaded Parquet files (`lazy_loading: true`).")
        by_path = {os.path.realpath(fp): fp for fp in self._file_paths}
        by_name: dict[str, list[str]] = {}
        for fp in self._file_paths:
            by_name.setdefault(os.path.basename(fp), []).append(fp)
        dropped = 0
        for key, rows in rows_by_file.items():
            fp = by_path.get(os.path.realpath(key))
            if fp is None:
                candidates = by_name.get(os.path.basename(key), [])
                if len(candidates) != 1:
                    raise ValueError(f"Rows to exclude name {key}, which matches {len(candidates)} loaded files.")
                fp = candidates[0]
            keep = self._filter_series_per_file[fp]
            positions = np.asarray(rows, dtype=np.int64)
            if positions.size and (positions.min() < 0 or positions.max() >= len(keep)):
                raise ValueError(f"Rows to exclude from {fp} are out of range: it has {len(keep):,d} rows.")
            mask: np.ndarray = np.ones(len(keep), dtype=bool)
            mask[positions] = False
            new_keep = keep & pl.Series(mask)
            dropped += int(keep.sum()) - int(new_keep.sum())
            self._filter_series_per_file[fp] = new_keep
        self._reset_current_file()
        if not self._shuffle:
            self._update_file_indices()
        return dropped

    def _log(self, text: str) -> None:
        if self._verbose:
            logger.info(text)

    def reset_filter(self) -> None:
        """Reset the filters applied to the DataFrame."""
        if not self._is_native:
            raise NotImplementedError("Filter reset is not supported in non-native mode.")
        self._filter_series_per_file = dict(SpectrumDataFrame._create_filter_series(fp) for fp in self._file_paths)
        self._reset_current_file()
        if not self._shuffle:
            self._update_file_indices()

    def _update_file_indices(self) -> None:
        """Update mapping from index to file in native non-shuffle mode."""
        if self._shuffle:
            raise ValueError("Cannot use file indexing in shuffle mode.")

        self._index_to_file_index = pl.concat(
            [pl.Series(np.full(int(self._filter_series_per_file[fp].sum()), i, dtype=int)) for i, fp in enumerate(self._file_paths)]
        )

        cumulative_position = 0
        self._file_begin_index: dict[str, int] = {}
        for fp in self._file_paths:
            self._file_begin_index[fp] = cumulative_position
            height = int(self._filter_series_per_file[fp].sum())
            cumulative_position += height

    def _preshuffle_files(self) -> None:
        """Shuffle across all files."""
        if not self._is_native:
            return
        num_files = len(self._file_paths)
        if num_files <= 1:
            return

        self._log(f"Pre-shuffling across {num_files:03,d} shards. This may take a while...")

        self._log("Computing new mapping per original shard")
        index_to_file_index = pl.concat(
            [pl.Series(np.full(int(self._filter_series_per_file[fp].sum()), i, dtype=int)) for i, fp in enumerate(self._file_paths)]
        )

        # To ensure consistent shard sizes, we sample based on index permutations
        index_to_file_index = pl.Series(np.random.permutation(index_to_file_index.to_numpy()))

        # One target shard per kept row, rows already filtered out are left out of the new shards.
        offset = 0
        mapping_per_file = {}
        for fp in self._file_paths:
            height = int(self._filter_series_per_file[fp].sum())
            mapping_per_file[fp] = index_to_file_index[offset : offset + height]
            offset += height

        if self._temp_directory is None:
            self._temp_directory = tempfile.mkdtemp()

        self._log("Extracting rows to create shuffled shards")
        new_file_paths = []
        start = time.time()
        for i in range(num_files):
            df = None
            for fp in self._file_paths:
                temp_df = pl.scan_parquet(fp).filter(self._filter_series_per_file[fp]).collect().filter(mapping_per_file[fp] == i)
                if df is None:
                    df = temp_df
                else:
                    df = SpectrumDataFrame._concat_dataframes(df, temp_df)

            if df is None:
                raise ValueError("No data in shard during reshuffle.")

            temp_parquet_path = os.path.join(str(self._temp_directory), f"temp_{uuid.uuid4().hex}.parquet")
            # Strip extension types before writing - they're not portable
            SpectrumDataFrame._strip_extension_types(df).write_parquet(temp_parquet_path)
            new_file_paths.append(temp_parquet_path)

            delta = time.time() - start
            est_total = delta / (i + 1) * (num_files - i - 1)
            self._log(
                f"Writing shuffled shard {i:03,d}/{num_files:03,d} to {temp_parquet_path} "
                f"[{_format_time(delta)}/{_format_time(est_total)}, {(delta / (i + 1)):.3f}s/it]"
            )

        self._log("Removing unshuffled shards")
        # Remove old temp files. Both sides are made absolute first: commonpath raises
        # ValueError on a mix of absolute and relative paths, and _temp_directory is
        # always absolute because tempfile.mkdtemp() returns an absolute path, so a
        # relative entry in _file_paths -- a relative train_path, say -- would end the
        # run here, after every shuffled shard has been written.
        temp_directory = os.path.abspath(str(self._temp_directory))
        for fp in self._file_paths:
            if os.path.commonpath([temp_directory, os.path.abspath(fp)]) == temp_directory:
                try:
                    os.remove(fp)
                except OSError as e:
                    self._log(f"Error deleting temporary file {fp}: {e}")

        self._file_paths = new_file_paths
        self._filter_series_per_file = dict(SpectrumDataFrame._create_filter_series(fp) for fp in self._file_paths)
        self._log("Pre-shuffle complete")

    def _reset_current_file(self) -> None:
        # Shuffled file handling, uses a two-step shuffle to optimise efficiency
        self._current_index_in_file = 0  # index in the current file, used in shuffle mode
        self._next_file_index = 0  # index of the next file to be loaded in _file_paths
        self._current_file: str | None = None  # filename of the current file
        self._current_file_len = 0  # length of the current file
        self._current_file_data: pl.DataFrame | None = None  # loaded data of the current file
        self._current_file_position = 0  # starting index of the current file, used to

    def _shuffle_file_order(self) -> None:
        """Shuffle the order of files in native mode."""
        random.shuffle(self._file_paths)

    def _load_parquet_data(self, file_path: str) -> pl.DataFrame:
        """Load data from a parquet file and apply the filters."""
        # if the experiment_name column is missing, we add it
        df = pl.scan_parquet(file_path).filter(self._filter_series_per_file[file_path]).collect()
        df = SpectrumDataFrame._ensure_experiment_name(
            df,
            file_path,
            add_source=self._add_source_file_column,
            force_source=False,
        )
        df = SpectrumDataFrame._cast_columns(df)
        if self.preprocess_fn is not None:
            df = self.preprocess_fn(df)
        return df

    def _load_next_file(self) -> None:
        """Load the next file in sequence for lazy loading."""
        # This function is exclusive to native mode i.e. always lazy
        self._current_file = self._file_paths[self._next_file_index]
        # Scan file, filter, and collect
        if self._current_file == self._next_file and self._next_file_future is not None:
            self._current_file_data = self._next_file_future
        else:
            self._current_file_data = self._load_parquet_data(self._current_file)

        # Update next file loading
        if self._shuffle:
            self._current_file_data = SpectrumDataFrame._shuffle_df(self._current_file_data)  # Shuffle rows
        self._current_file_len = self._current_file_data.shape[0]

        # Update future
        if len(self._file_paths) > 0:
            future_file_index = self._next_file_index + 1
            if future_file_index >= len(self._file_paths):
                if self._shuffle:
                    self._shuffle_file_order()
                future_file_index = 0

            self._next_file = self._file_paths[future_file_index]

            self._next_file_future = None
            self._start_preload_next(self._next_file)

    def _start_preload_next(self, file_path: str) -> None:
        """Start preloading the next file asynchronously."""
        if self._preload_task is None or self._preload_task.done():
            self._preload_task = self.loop.create_task(self._preload_next_file(file_path))

    async def _preload_next_file(self, file_path: str) -> None:
        """Asynchronously preload the next file."""
        try:
            self._next_file_future = await self.loop.run_in_executor(self.executor, self._load_parquet_data, file_path)
        except Exception as e:
            logger.warning(f"Error preloading file {file_path}: {e}")
            self._next_file_future = None

    def __len__(self) -> int:
        """Returns the total number of rows in the SpectrumDataFrame.

        Returns:
            Number of rows in the DataFrame.
        """
        if self._is_native:
            return sum([int(v.sum()) for v in self._filter_series_per_file.values()])
        assert self.df is not None
        return int(self.df.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the item at the specified index.

        Args:
            idx: Index of the item to retrieve.

        Returns:
            Dictionary containing the data from the specified row.

        Raises:
            IndexError: If the DataFrame is empty or the index is out of range.
        """
        length = len(self)
        if length == 0:
            raise IndexError("Attempt to index empty SpectrumDataFrame")
        if idx >= length:
            raise IndexError

        # In shuffle, idx is ignored.
        if self._is_native:
            if self._shuffle:
                # If no file is loaded or we have finished the current file
                if self._current_file_data is None or self._current_index_in_file >= self._current_file_len:
                    self._current_index_in_file = 0

                    self._load_next_file()
                    self._next_file_index += 1
                    if self._next_file_index >= len(self._file_paths):
                        self._next_file_index = 0

                assert self._current_file_data is not None

                row = self._current_file_data[self._current_index_in_file]

                self._current_index_in_file += 1
            else:
                # In native mode without shuffle, idx is used.
                selected_file_index = self._index_to_file_index[idx]

                # If the index is outside the currently loaded file, load the new file
                if self._current_file_data is None or self._file_paths[selected_file_index] != self._current_file:
                    self._next_file_index = selected_file_index
                    self._load_next_file()

                assert self._current_file is not None
                assert self._current_file_data is not None

                # Find the relative index within the current file
                index_in_file = idx - self._file_begin_index[self._current_file]

                row = self._current_file_data[index_in_file]
        else:
            assert self.df is not None
            # We're in non-native non-lazy mode
            if self._shuffle:
                # Shuffle if we have passed through all entries
                if self._current_index_in_file >= self.df.height:
                    self.df = SpectrumDataFrame._shuffle_df(self.df)
                    self._current_index_in_file = 0

                row = self.df[self._current_index_in_file]

                self._current_index_in_file += 1
            else:
                row = self.df[idx]

        # Squeeze all entries
        row_dict: dict[str, Any] = {k: v[0] for k, v in row.to_dict(as_series=False).items()}

        if self.is_annotated:
            row_dict[ANNOTATED_COLUMN] = SpectrumDataFrame._sanitise_peptide(row_dict[ANNOTATED_COLUMN])

        return row_dict

    # def iterable(self, df: pl.DataFrame) -> None:
    #     """Iterates dataset. Supports streaming?"""
    #     pass

    @property
    def is_annotated(self) -> bool:
        """Check if the dataset is annotated.

        Returns:
            True if annotated, False otherwise.
        """
        return self._is_annotated

    @property
    def has_predictions(self) -> bool:
        """Check if the dataset contains predictions.

        Returns:
            True if predictions are present, False otherwise.
        """
        return self._has_predictions

    @property
    def is_lazy(self) -> bool:
        """Check if lazy loading mode is enabled.

        Returns:
            True if lazy loading is enabled, False otherwise.
        """
        return self._is_lazy

    def save(
        self,
        target: str | Path,
        partition: str | None = None,
        name: str | None = None,
        max_shard_size: int | None = None,
    ) -> None:
        """Save the dataset in parquet format with the option to partition and shard the data.

        Args:
            target: Directory to save the dataset.
            partition: Partition name to be included in the file names.
            name: Dataset name to be included in the file names.
            max_shard_size: Maximum size of the data shards.
        """
        max_shard_size = max_shard_size or self._max_shard_size
        partition = partition or "default"
        name = name or "ms"

        total_num_files = (len(self) // max_shard_size) + 1

        shards = self._to_parquet_chunks(target, max_shard_size)

        Path(target).mkdir(parents=True, exist_ok=True)

        for i, shard in enumerate(shards):
            filename = f"dataset-{name}-{partition}-{i:04d}-{total_num_files:04d}.parquet"
            shard_path = os.path.join(target, filename)
            self._log(f"Writing {shard_path}")
            # Strip extension types before writing - they're not portable to other tools
            SpectrumDataFrame._strip_extension_types(shard).write_parquet(shard_path)

    def _to_parquet_chunks(self, target: str | Path, max_shard_size: int = 1_000_000) -> Iterator[pl.DataFrame]:
        """Generate DataFrame chunks to be saved as parquet files.

        Args:
            target: Directory to save the parquet files.
            max_shard_size: Maximum size of the data shards.

        Yields:
            Chunks of DataFrames to be saved.
        """
        if self._is_native:
            current_shard = None
            for fp in self._file_paths:
                # Load each file with filtering
                df = self._load_parquet_data(fp)

                while len(df) > max_shard_size:
                    yield df[:max_shard_size]
                    df = df[max_shard_size:]

                # Assumes df < shard_size
                if current_shard is None:
                    current_shard = df
                elif len(current_shard) + len(df) < max_shard_size:
                    current_shard = pl.concat([current_shard, df])
                else:
                    yield pl.concat([current_shard, df[: (max_shard_size - len(current_shard))]])
                    current_shard = df[(max_shard_size - len(current_shard)) :]
            assert current_shard is not None
            yield current_shard
        else:
            assert self.df is not None
            df = self.df
            while len(df) > max_shard_size:
                yield df[:max_shard_size]
                df = df[max_shard_size:]
            yield df

    def write_csv(self, target: str) -> None:
        """Write the dataset to a CSV file.

        Missing values are written as empty fields, integer columns holding them as floats,
        and list columns, such as `mz_array`, as Python list literals, which `load_csv` reads back.

        Args:
            target: Path to the output CSV file.
        """
        df = SpectrumDataFrame._strip_extension_types(self.to_polars(return_lazy=False))
        write_csv(SpectrumDataFrame._pandas_missing_values(df), target)

    def write_ipc(self, target: str) -> None:
        """Write the dataset to a Polars ipc file.

        Args:
            target: Path to the output ipc file.
        """
        df = self.to_polars()
        if isinstance(df, pl.LazyFrame):
            df = df.collect().rechunk()
        df.write_ipc(target)

    def write_mgf(self, target: str, export_style: str | None = None) -> None:
        """Write the dataset to an MGF file using Matchms format.

        Args:
            target: Path to the output MGF file.
            export_style: Style of export to be used (optional).
        """
        export_style = export_style or "matchms"
        spectra = self.to_matchms()

        # Check if the file exists and delete it if it does
        if os.path.exists(target):
            try:
                os.remove(target)
            except OSError as e:
                logger.warning(f"Error deleting existing file '{target}': {e}")
                return  # Exit the method if we can't delete the file

        save_as_mgf(spectra, target, export_style=export_style)

    def write_mzxml(self, target: str) -> None:
        """Write the dataset to an mzXML 3.2 file, one MS2 scan per spectrum.

        Each scan carries the precursor m/z and charge, the retention time and the peaks, as
        interleaved big-endian 64-bit floats. An annotated dataset stores each sequence in the
        scan's ``peptide`` attribute, which is where `load` reads it from. Scans are numbered
        by ``scan_number`` when that column holds unique positive integers in ascending order, and
        from 1 otherwise: mzXML readers return scans sorted by number, so any other numbering would
        reorder the dataset.

        The file has no ``parentFile`` or ``msInstrument`` element, since a dataset does not record
        them, so it does not validate against the mzXML schema.

        Warning:
            This function loads the entire dataset into memory. For large datasets,
            this may consume a significant amount of RAM.

        Args:
            target: Path to the output mzXML file.
        """
        df = self.to_polars(return_lazy=False)
        scan_numbers = SpectrumDataFrame._unique_scan_numbers(df, minimum=1, ascending=True) or list(range(1, len(df) + 1))
        with_sequence = self.is_annotated and ANNOTATED_COLUMN in df.columns

        with open(target, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">\n')
            f.write(f'  <msRun scanCount="{len(df)}">\n')
            f.write('    <dataProcessing centroided="1">\n')
            f.write(f'      <software type="conversion" name="InstaNovo" version="{__version__}"/>\n')
            f.write("    </dataProcessing>\n")
            for scan_number, row in zip(scan_numbers, df.iter_rows(named=True), strict=True):
                mz = np.asarray(row[MzArray.COLUMN_NAME], dtype=np.float64)
                intensity = np.asarray(row[IntensityArray.COLUMN_NAME], dtype=np.float64)
                attributes = f'num="{scan_number}" msLevel="2" peaksCount="{len(mz)}" centroided="1"'
                retention_time = row.get(RetentionTime.COLUMN_NAME)
                if retention_time is not None and np.isfinite(retention_time):
                    attributes += f' retentionTime="PT{_decimal(retention_time)}S"'
                if with_sequence and row[ANNOTATED_COLUMN]:
                    attributes += f" peptide={quoteattr(row[ANNOTATED_COLUMN])}"
                f.write(f"    <scan {attributes}>\n")
                precursor_mz = row[PrecursorMz.COLUMN_NAME]
                if precursor_mz is not None:
                    charge = row[PrecursorCharge.COLUMN_NAME]
                    charge_attribute = f' precursorCharge="{charge}"' if charge is not None else ""
                    f.write(f"      <precursorMz{charge_attribute}>{_decimal(precursor_mz)}</precursorMz>\n")
                peaks = base64.b64encode(np.column_stack([mz, intensity]).astype(">f8").tobytes()).decode("ascii")
                f.write(
                    '      <peaks precision="64" byteOrder="network" contentType="m/z-int" compressionType="none" '
                    f'compressedLen="0">{peaks}</peaks>\n'
                )
                f.write("    </scan>\n")
            f.write("  </msRun>\n</mzXML>\n")

    def write_mzml(self, target: str) -> None:
        """Write the dataset to an indexed mzML file that validates against the schema, one MS2 spectrum per row.

        Each spectrum carries the precursor m/z and charge, the scan start time in seconds and the
        peaks. An annotated dataset stores each sequence as a ``peptidoform sequence``
        (``MS:1000889``) parameter, which is where `load` reads it from. Spectra are given the
        id ``scan=<scan_number>`` when ``scan_number`` holds unique non-negative integers, and
        ``index=<row>`` otherwise.

        Warning:
            This function loads the entire dataset into memory. For large datasets,
            this may consume a significant amount of RAM.

        Args:
            target: Path to the output mzML file.
        """
        from psims.controlled_vocabulary.controlled_vocabulary import OBOCache
        from psims.mzml.writer import MzMLWriter

        df = self.to_polars(return_lazy=False)
        scan_numbers = SpectrumDataFrame._unique_scan_numbers(df, minimum=0, ascending=False)
        spectrum_ids = [f"scan={n}" for n in scan_numbers] if scan_numbers else [f"index={i}" for i in range(len(df))]
        with_sequence = self.is_annotated and ANNOTATED_COLUMN in df.columns

        # Use the PSI-MS vocabulary bundled with psims, rather than downloading it on every write.
        vocabularies = OBOCache(enabled=False, use_remote=False)
        with warnings.catch_warnings(), MzMLWriter(target, close=True, vocabulary_resolver=vocabularies) as writer:
            # A dataset does not record how precursors were fragmented.
            warnings.filterwarnings("ignore", message="Precursor element with missing activation information")
            writer.controlled_vocabularies()
            # A dataset records neither its source files nor its instrument. The schema makes both
            # lists optional but forbids them empty, and psims always writes them, so leave them out.
            writer.state_machine.transition("file_description")
            file_description = writer.FileDescription(["MSn spectrum", "centroid spectrum"], [])
            file_description.source_files.write = lambda xml_file: None
            file_description.write(writer.writer)
            instrument = writer.InstrumentConfiguration(id="instrument", component_list=[])
            instrument.component_list = None
            writer.software_list([{"id": "InstaNovo", "version": __version__, "params": [{"custom unreleased software tool": "InstaNovo"}]}])
            writer.instrument_configuration_list([instrument])
            writer.data_processing_list(
                [
                    {
                        "id": "InstaNovo_conversion",
                        "processing_methods": [{"order": 0, "software_reference": "InstaNovo", "params": ["Conversion to mzML"]}],
                    }
                ]
            )
            with writer.run(id="InstaNovo_run", instrument_configuration="instrument"):
                with writer.spectrum_list(count=len(df)):
                    for spectrum_id, row in zip(spectrum_ids, df.iter_rows(named=True), strict=True):
                        params: list[Any] = [{"ms level": 2}]
                        if with_sequence and row[ANNOTATED_COLUMN]:
                            params.append({"accession": "MS:1000889", "value": row[ANNOTATED_COLUMN]})
                        precursor = None
                        if row[PrecursorMz.COLUMN_NAME] is not None:
                            precursor = {"mz": row[PrecursorMz.COLUMN_NAME]}
                            if row[PrecursorCharge.COLUMN_NAME] is not None:
                                precursor["charge"] = row[PrecursorCharge.COLUMN_NAME]
                        retention_time = row.get(RetentionTime.COLUMN_NAME)
                        scan_start_time = None
                        if retention_time is not None and np.isfinite(retention_time):
                            scan_start_time = {"name": "scan start time", "value": retention_time, "unit_name": "second"}
                        writer.write_spectrum(
                            np.asarray(row[MzArray.COLUMN_NAME], dtype=np.float64),
                            np.asarray(row[IntensityArray.COLUMN_NAME], dtype=np.float64),
                            id=spectrum_id,
                            precursor_information=precursor,
                            scan_start_time=scan_start_time,
                            params=params,
                            # psims writes intensities as 32-bit floats unless told otherwise.
                            encoding={"m/z array": np.float64, "intensity array": np.float64},
                        )

    @staticmethod
    def _unique_scan_numbers(df: pl.DataFrame, minimum: int, ascending: bool) -> list[int] | None:
        """Return the ``scan_number`` column if it holds unique integers of at least ``minimum``.

        Args:
            df: The dataset.
            minimum: The smallest scan number the output format allows.
            ascending: Whether the scan numbers must also be in ascending order.

        Returns:
            The scan numbers, or None when the column is missing, has nulls, repeats, values below
            ``minimum``, or, with ``ascending``, is out of order.
        """
        if "scan_number" not in df.columns or not df.schema["scan_number"].is_integer():
            return None
        scans = df["scan_number"]
        if scans.null_count() > 0 or scans.n_unique() != len(scans) or (len(scans) > 0 and cast(int, scans.min()) < minimum):
            return None
        if ascending and not scans.is_sorted():
            return None
        return cast(list[int], scans.to_list())

    def to_pandas(self) -> pd.DataFrame:
        """Convert the dataset to a pandas DataFrame.

        Warning:
            This function loads the entire dataset into memory. For large datasets,
            this may consume a significant amount of RAM.

        Returns:
            The dataset in pandas DataFrame format.
        """
        return self.to_polars(return_lazy=False).to_pandas()

    @overload
    def to_polars(self, return_lazy: Literal[False]) -> pl.DataFrame: ...

    @overload
    def to_polars(self, return_lazy: bool = True) -> pl.DataFrame | pl.LazyFrame: ...

    def to_polars(self, return_lazy: bool = True) -> pl.DataFrame | pl.LazyFrame:
        """Convert the dataset to a polars DataFrame.

        Args:
            return_lazy: Return LazyFrame when in lazy mode. Defaults to True.

        Returns:
            The dataset as a polars DataFrame, or as a LazyFrame in lazy mode with `return_lazy`.
        """
        if self._is_native:
            if return_lazy:
                dfs = []
                for fp in self._file_paths:
                    dfs.append(pl.scan_parquet(fp).filter(self._filter_series_per_file[fp]))
                df = pl.concat(dfs)
                return df

            df = None
            for fp in self._file_paths:
                temp_df = pl.scan_parquet(fp).filter(self._filter_series_per_file[fp]).collect()
                # Keeps the source_file a converted file carries, which names the original input.
                temp_df = SpectrumDataFrame._ensure_experiment_name(temp_df, fp, add_source=self._add_source_file_column, force_source=False)
                if df is None:
                    df = temp_df
                else:
                    df = SpectrumDataFrame._concat_dataframes(df, temp_df)
            assert df is not None
            return df
        assert self.df is not None
        return self.df

    @staticmethod
    def _get_unified_schema(file_paths: list[str]) -> dict[str, Any]:
        """Get the unified schema for a list of parquet files.

        Args:
            file_paths: List of file paths to the dataset.

        Returns:
            Unified schema for the dataset.
        """
        # Get union of all columns and their types
        unified_features = {}

        for file_path in file_paths:
            # Read just the schema (no data) using scan_parquet
            df_lazy = pl.scan_parquet(file_path)
            schema = df_lazy.collect_schema()

            for col_name, dtype in schema.items():
                if col_name not in unified_features:
                    # Map Polars types to HuggingFace Features
                    if dtype == pl.String or dtype == pl.Utf8:
                        unified_features[col_name] = Value("string")
                    elif dtype == pl.Int64:
                        unified_features[col_name] = Value("int64")
                    elif dtype == pl.Float64:
                        unified_features[col_name] = Value("float64")
                    elif dtype == pl.Float32:
                        unified_features[col_name] = Value("float32")
                    elif dtype == pl.Int32:
                        unified_features[col_name] = Value("int32")
                    elif isinstance(dtype, pl.List):
                        # Handle list types
                        inner_type = dtype.inner
                        if inner_type == pl.Float64:
                            unified_features[col_name] = Sequence(Value("float64"))
                        elif inner_type == pl.Float32:
                            unified_features[col_name] = Sequence(Value("float32"))
                        elif inner_type == pl.Int64:
                            unified_features[col_name] = Sequence(Value("int64"))
                        elif inner_type == pl.String or inner_type == pl.Utf8:
                            unified_features[col_name] = Sequence(Value("string"))
                        else:
                            logger.warning(f"Unknown list inner type for {file_path} {col_name}: {inner_type}")
                    elif isinstance(dtype, pl.Array):
                        # Handle array types (fixed-size arrays)
                        inner_type = dtype.inner
                        if inner_type == pl.Float64:
                            unified_features[col_name] = Sequence(Value("float64"))
                        elif inner_type == pl.Float32:
                            unified_features[col_name] = Sequence(Value("float32"))
                        elif inner_type == pl.Int64:
                            unified_features[col_name] = Sequence(Value("int64"))
                        else:
                            logger.warning(f"Unknown array inner type for {file_path} {col_name}: {inner_type}")
                    else:
                        logger.warning(f"Unknown type for {file_path} {col_name}: {dtype}")

        return unified_features

    @overload
    def to_dataset(self, in_memory: Literal[True], force_unified_schema: bool = False, **kwargs: Any) -> Dataset: ...

    @overload
    def to_dataset(self, in_memory: bool = False, force_unified_schema: bool = False, **kwargs: Any) -> Dataset | IterableDataset: ...

    def to_dataset(
        self,
        in_memory: bool = False,
        force_unified_schema: bool = False,
        **kwargs: Any,
    ) -> Dataset | IterableDataset:
        """Convert the dataset to a HuggingFace Dataset.

        Args:
            in_memory: Keep the whole dataset in RAM. When False, native
                (parquet-backed) data is streamed, and data already loaded into
                memory is written to a temporary directory and memory-mapped
                from there, so the Arrow copy does not stay in RAM and later
                `filter`/`map` calls write their caches to disk.
            force_unified_schema: For native data, cast every file to one
                schema built from all files.
            **kwargs: Passed on to `load_dataset` (native data) or
                `Dataset.from_polars` (in-memory data with `in_memory=True`).
                Not accepted for in-memory data with `in_memory=False`.

        Returns:
            A streaming IterableDataset for native files read lazily
            (unless `in_memory`), otherwise an in-memory Dataset.
        """
        if self._is_native and not in_memory:
            features = Features(self._get_unified_schema(self._file_paths)) if force_unified_schema else None
            if self._has_row_filters():
                # The Parquet builder below reads every row of the files, so rows left out (exclude_rows,
                # filter_rows) are skipped here, by each file's mask.
                if kwargs:
                    raise TypeError(f"to_dataset() on filtered native data takes no extra arguments, got {sorted(kwargs)}.")
                files = [
                    (fp, np.packbits(self._filter_series_per_file[fp].to_numpy()), len(self._filter_series_per_file[fp])) for fp in self._file_paths
                ]
                # A tuple, not a list: datasets splits workers over the list arguments, which must be the files alone.
                columns = tuple(features) if features is not None else None
                return IterableDataset.from_generator(
                    SpectrumDataFrame._kept_rows,
                    features=features,
                    gen_kwargs={"files": files, "columns": columns},
                )

            # Prevent the HuggingFace `datasets` builder-script lookup from
            # issuing an HTTP HEAD against s3.amazonaws.com/datasets.huggingface.co
            # for every local parquet load — only useful when the builder is
            # remote, just noise when the input is on disk/S3-via-fuse.
            return load_dataset(
                "parquet",
                data_files=self._file_paths,
                streaming=True,
                split="train",
                features=features,
                verification_mode=VerificationMode.NO_CHECKS,
                download_config=DownloadConfig(local_files_only=True),
                **kwargs,
            )

        if not in_memory and kwargs:
            raise TypeError(f"to_dataset(in_memory=False) on in-memory data takes no extra arguments, got {sorted(kwargs)}.")
        df = SpectrumDataFrame._strip_extension_types(self.to_polars(return_lazy=False))
        df = SpectrumDataFrame._pandas_missing_values(df)
        if in_memory:
            if "features" not in kwargs:
                schema = df.head(0).to_arrow(compat_level=pl.CompatLevel.oldest()).schema
                kwargs["features"] = Features.from_arrow_schema(
                    pa.schema([pa.field(field.name, _standard_arrow_type(field.type)) for field in schema])
                )
            return Dataset.from_polars(df, **kwargs)
        return SpectrumDataFrame._to_disk_backed(df)

    def _has_row_filters(self) -> bool:
        """Whether any row of the native files is left out."""
        return any(not bool(keep.all()) for keep in self._filter_series_per_file.values())

    @staticmethod
    def _kept_rows(
        files: list[tuple[str, np.ndarray, int]], columns: tuple[str, ...] | None = None, batch_size: int = 4096
    ) -> Iterator[dict[str, Any]]:
        """The rows of each file that its mask keeps, in file order.

        Args:
            files: Per file, its path, its keep mask packed with `np.packbits` and the mask's length. A list, so
                `datasets` can split the files across data loader workers and shuffle their order.
            columns: Every column the dataset has. A file without one of them gives None there.
            batch_size: Rows read at a time.

        Yields:
            One row per kept row, as a mapping of column names to values.

        Raises:
            ValueError: If a file's row count differs from its mask's length.
        """
        import pyarrow.parquet as pq

        for path, packed, height in files:
            keep = np.unpackbits(packed, count=height).astype(bool)
            start = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
                kept = batch.filter(pa.array(keep[start : start + batch.num_rows]))
                start += batch.num_rows
                for row in kept.to_pylist():
                    yield row if columns is None else {column: row.get(column) for column in columns}
            if start != height:
                raise ValueError(f"{path} has {start:,d} rows, its row filter {height:,d}.")

    @staticmethod
    def _to_disk_backed(df: pl.DataFrame, batch_size: int = 10_000) -> Dataset:
        """Write `df` to an Arrow file in a temporary directory and memory-map it.

        The data goes from polars to Arrow without a pandas copy, and is written
        `batch_size` rows at a time, so only one batch is held in memory on top of
        `df`. Each batch is cast to the schema `Dataset.from_pandas` would give
        (32-bit offsets, plain string and list types), so the result matches
        `to_dataset(in_memory=True)`. Casting per batch also keeps each list or
        string column below the 2**31 offset limit of those types.

        The directory is removed when the interpreter exits, not when the dataset
        is garbage collected: datasets derived from this one through `filter` or
        `map` keep reading from it and write their own cache files next to it.
        """
        cache_dir = tempfile.mkdtemp(prefix="instanovo_dataset_")
        atexit.register(shutil.rmtree, cache_dir, ignore_errors=True)
        path = os.path.join(cache_dir, "data.arrow")

        table = df.to_arrow()
        schema = pa.schema([pa.field(field.name, _standard_arrow_type(field.type), field.nullable) for field in table.schema])
        with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
            for batch in table.to_batches(max_chunksize=batch_size):
                # A slice keeps the absolute offsets of the whole column, which
                # can exceed 2**31 even when the slice itself is small, and the
                # cast checks those. `take` copies the slice with offsets from 0.
                batch = batch.take(pa.array(np.arange(batch.num_rows)))
                writer.write_batch(batch.cast(schema))
        del table

        return Dataset.from_file(path, in_memory=False)

    def to_matchms(self) -> list[Spectrum]:
        """Convert the dataset to a list of Matchms spectrum objects.

        Warning:
            This function loads the entire dataset into memory. For large datasets,
            this may consume a significant amount of RAM.

        Returns:
            List of Matchms spectrum objects.
        """
        df = self.to_polars(return_lazy=False)
        return SpectrumDataFrame._df_to_matchms(df)

    @classmethod
    def load(
        cls,
        source: str | list[str] | Path,
        source_type: str = "default",
        is_annotated: bool = False,
        shuffle: bool = False,
        name: str | None = None,
        partition: str | None = None,
        custom_load: Callable | None = None,
        column_mapping: Mapping[str, str] | None = None,
        lazy: bool = True,
        max_shard_size: int = 1_000_000,
        preshuffle_across_shards: bool = False,
        add_source_file_column: bool = False,
        preprocess_fn: Callable | None = None,
        add_spectrum_id: bool = False,
        force_spectrum_id: bool = False,
        force_convert_to_native: bool = False,
        verbose: bool = False,
        exclude_rows: Mapping[str, list[int]] | None = None,
    ) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from a source.

        Args:
            source: Path to the source file or directory.
            source_type: Type of the source (default is "default").
            is_annotated: Whether the dataset is annotated.
            shuffle: Whether to shuffle the dataset.
            name: Name of the dataset.
            partition: Partition name of the dataset.
            custom_load: Custom function for loading data files.
            column_mapping: Mapping of columns to rename.
            lazy: Whether to use lazy loading mode.
            max_shard_size: Maximum size of data shards.
            preshuffle_across_shards: Whether to perform a preshuffle across shards.
            add_source_file_column: Whether to add the source file column.
            preprocess_fn: Preprocess function for the data on load.
            add_spectrum_id: Whether to add spectrum id column.
            force_spectrum_id: Force adding spectrum id column.
            force_convert_to_native: Force conversion to native format when working
                with parquet files.
            verbose: Whether to print verbose output.
            exclude_rows: Rows to leave out, as 0-based positions per Parquet file as stored.

        Returns:
            The loaded SpectrumDataFrame.
        """
        partition = partition or "default"
        name = name or "ms"

        # Native mode
        if isinstance(source, str) and os.path.isdir(source) and source_type == "default":
            # /path/to/folder/dataset-name-train-0000-of-0001.parquet
            source = os.path.join(source, f"dataset-{name}-{partition}-*-*.parquet")

        return cls(
            file_paths=cast(str, source),  # We don't support Path directly
            is_lazy=lazy,
            custom_load_fn=custom_load,
            column_mapping=column_mapping,
            max_shard_size=max_shard_size,
            shuffle=shuffle,
            is_annotated=is_annotated,
            preshuffle_across_shards=preshuffle_across_shards,
            add_source_file_column=add_source_file_column,
            preprocess_fn=preprocess_fn,
            add_spectrum_id=add_spectrum_id,
            force_spectrum_id=force_spectrum_id,
            force_convert_to_native=force_convert_to_native,
            verbose=verbose,
            exclude_rows=exclude_rows,
        )

    @staticmethod
    def _iter_from_any(
        source: str,
        source_type: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Iterator[pl.DataFrame] | None:
        """Load a source as one or more DataFrames, in file order.

        mzML and mzXML are read a batch of spectra at a time, so one large
        acquisition never has to be held whole: the caller writes each batch and
        drops it. Every other format is read as it was, in a single frame.

        Args:
            source: Path to the source file.
            source_type: Type of the source file, inferred from the extension
                when not given.
            batch_size: Spectra per batch, for the formats that can be batched.

        Returns:
            An iterator of frames, or ``None`` when the type is unknown -- which
            is what `_df_from_any` signals by returning ``None``.
        """
        if source_type is None:
            source_type = source.split(".")[-1].lower()
        if source_type in ("mzml", "mzxml"):
            source_type = xml_spectra_format(source, source_type)
        if source_type == "mzml":
            return (SpectrumDataFrame._df_from_dict(batch) for batch in iter_mzml(source, batch_size=batch_size))
        if source_type == "mzxml":
            return (SpectrumDataFrame._df_from_dict(batch) for batch in iter_mzxml(source, batch_size=batch_size))
        df = SpectrumDataFrame._df_from_any(source, source_type)
        return None if df is None else iter([df])

    @staticmethod
    def _df_from_any(source: str, source_type: str | None = None) -> pl.DataFrame | None:
        """Load a DataFrame from various source formats (MGF, IPC, etc.).

        Args:
            source: Path to the source file.
            source_type: Type of the source file.

        Returns:
            The loaded DataFrame.
        """
        if source_type is None:
            # Try to infer
            source_type = source.split(".")[-1].lower()
        if source_type in ("mzml", "mzxml"):
            source_type = xml_spectra_format(source, source_type)

        match source_type:
            case "ipc":
                return SpectrumDataFrame._df_from_ipc(source)
            case "mgf":
                return SpectrumDataFrame._df_from_mgf(source)
            case "mzml":
                return SpectrumDataFrame._df_from_mzml(source)
            case "mzxml":
                return SpectrumDataFrame._df_from_mzxml(source)
            case "csv":
                return SpectrumDataFrame._df_from_csv(source)
            case "parquet":
                return SpectrumDataFrame._df_from_parquet(source)

        return None

    @classmethod
    def load_mgf(cls, source: str) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from an MGF file.

        Args:
            source: Path to the MGF file.

        Returns:
            The loaded SpectrumDataFrame.
        """
        spectra = list(load_from_mgf(source))
        return cls.from_matchms(spectra)

    @staticmethod
    def _df_from_mgf(source: str) -> pl.DataFrame:
        """Load a polars DataFrame from an MGF file.

        Args:
            source: Path to the MGF file.

        Returns:
            The loaded polars DataFrame.
        """
        spectra = list(load_from_mgf(source))
        return SpectrumDataFrame._df_from_matchms(spectra)

    @classmethod
    def load_csv(
        cls,
        source: str,
        column_mapping: Mapping[str, str] | None = None,
        lazy: bool = False,
        annotated: bool = False,
    ) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from a CSV file.

        The peak lists, `mz_array` and `intensity_array`, are JSON arrays of numbers, as `write_csv`
        writes them.

        Args:
            source: Path to the CSV file.
            column_mapping: Mapping of columns to rename.
            lazy: Whether to use lazy loading mode.
            annotated: Whether the dataset is annotated.

        Returns:
            The loaded SpectrumDataFrame.
        """
        df = SpectrumDataFrame._df_from_csv(source)
        df = SpectrumDataFrame._map_columns(df, column_mapping=column_mapping)
        return cls(df, is_annotated=annotated, is_lazy=lazy)

    @classmethod
    def load_mzxml(cls, source: str) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from an mzXML file.

        Args:
            source: Path to the mzXML file.

        Returns:
            The loaded SpectrumDataFrame.
        """
        df = SpectrumDataFrame._df_from_dict(read_mzxml(source))
        return cls.from_polars(df)

    @staticmethod
    def _df_from_mzxml(source: str) -> pl.DataFrame:
        """Load a polars DataFrame from an MGF file.

        Args:
            source: Path to the MGF file.

        Returns:
            The loaded polars DataFrame.
        """
        return SpectrumDataFrame._df_from_dict(read_mzxml(source))

    @classmethod
    def load_mzml(cls, source: str) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from an mzML file.

        Args:
            source: Path to the mzML file.

        Returns:
            The loaded SpectrumDataFrame.
        """
        df = SpectrumDataFrame._df_from_dict(read_mzml(source))
        return cls.from_polars(df)

    @staticmethod
    def _df_from_mzml(source: str) -> pl.DataFrame:
        """Load a polars DataFrame from an MGF file.

        Args:
            source: Path to the MGF file.

        Returns:
            The loaded polars DataFrame.
        """
        return SpectrumDataFrame._df_from_dict(read_mzml(source))

    @staticmethod
    def _pandas_missing_values(df: pl.DataFrame) -> pl.DataFrame:
        """Store missing values the way `to_pandas` and `from_pandas` do.

        Integer columns, and lists of integers, that hold nulls become float64, NaN becomes
        null, fixed-size arrays become lists. Applying this wherever a HuggingFace dataset is
        built or read keeps the column types the same whichever conversion produced them.
        """
        columns: list[pl.Expr] = []
        for name, dtype in df.schema.items():
            column = pl.col(name)
            series = df.get_column(name)
            if isinstance(dtype, pl.Array):
                column = column.arr.to_list()
                series = series.arr.to_list()
                dtype = series.dtype
            if dtype.is_integer() and series.null_count() > 0:
                column = column.cast(pl.Float64)
            elif dtype.is_float() and series.is_nan().any():
                column = column.fill_nan(None)
            elif isinstance(dtype, pl.List) and dtype.inner.is_integer():
                if series.list.len().sum() != series.list.drop_nulls().list.len().sum():
                    column = column.cast(pl.List(pl.Float64))
            elif isinstance(dtype, pl.List) and dtype.inner.is_float() and series.list.sum().is_nan().any():
                # A per-row sum is NaN when the row holds a NaN, without copying the values.
                column = column.list.eval(pl.element().fill_nan(None))
            columns.append(column.alias(name))
        return df.select(columns)

    @classmethod
    def from_huggingface(
        cls,
        dataset: str | Dataset,
        shuffle: bool = False,
        is_annotated: bool = False,
        **kwargs: Any,
    ) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from HuggingFace directory or Dataset instance.

        Warning:
            This function loads the entire dataset into memory. For large datasets,
            this may consume a significant amount of RAM.

        Args:
            dataset: Path to HuggingFace or Dataset instance.
            shuffle: Whether to shuffle the dataset.
            is_annotated: Whether the dataset is annotated.
            **kwargs: Passed on to `datasets.load_dataset` when `dataset` is a path.

        Returns:
            The loaded SpectrumDataFrame.
        """
        if isinstance(dataset, str):
            dataset = load_dataset(dataset, **kwargs)
        df = SpectrumDataFrame._pandas_missing_values(cast(pl.DataFrame, dataset.to_polars()))
        # A column holding only nulls is read as strings, as `from_pandas` reads it.
        df = df.with_columns(pl.col(pl.Null).cast(pl.String))
        return cls.from_polars(df, shuffle=shuffle, is_annotated=is_annotated)

    @classmethod
    def from_pandas(cls, df: pd.DataFrame, shuffle: bool = False, is_annotated: bool = False) -> SpectrumDataFrame:
        """Create a SpectrumDataFrame from a pandas DataFrame.

        Args:
            df: The pandas DataFrame.
            shuffle: Whether to shuffle the dataset.
            is_annotated: Whether the dataset is annotated.

        Returns:
            The resulting SpectrumDataFrame.
        """
        return cls.from_polars(pl.from_pandas(df), shuffle=shuffle, is_annotated=is_annotated)

    @classmethod
    def from_polars(cls, df: pl.DataFrame, shuffle: bool = False, is_annotated: bool = False) -> SpectrumDataFrame:
        """Create a SpectrumDataFrame from a polars DataFrame.

        Args:
            df: The polars DataFrame.
            shuffle: Whether to shuffle the dataset.
            is_annotated: Whether the dataset is annotated.

        Returns:
            The resulting SpectrumDataFrame.
        """
        return cls(
            df=df,
            shuffle=shuffle,
            is_annotated=is_annotated,
        )

    @classmethod
    def load_ipc(cls, source: str, shuffle: bool = False, is_annotated: bool = False) -> SpectrumDataFrame:
        """Load a SpectrumDataFrame from IPC format.

        Args:
            source: Path to the IPC file.
            shuffle: Whether to shuffle the dataset.
            is_annotated: Whether the dataset is annotated.

        Returns:
            The loaded SpectrumDataFrame.
        """
        df = cls._df_from_ipc(source)
        return cls(
            df,
            is_lazy=False,
            shuffle=shuffle,
            is_annotated=is_annotated,
        )

    @staticmethod
    def _df_from_ipc(source: str) -> pl.DataFrame:
        """Load a polars DataFrame from an IPC file.

        Args:
            source: Path to the IPC file.

        Returns:
            The loaded polars DataFrame.
        """
        df = pl.read_ipc(source)
        if "modified_sequence" in df.columns:
            df = df.with_columns(pl.col("modified_sequence").alias(ANNOTATED_COLUMN))
        return df

    @staticmethod
    def _df_from_csv(source: str) -> pl.DataFrame:
        """Load a polars DataFrame from a CSV file.

        Args:
            source: Path to the CSV file.

        Returns:
            The loaded polars DataFrame.
        """
        df = _peak_lists_from_json(pl.read_csv(source))
        if "modified_sequence" in df.columns:
            df = df.with_columns(pl.col("modified_sequence").alias(ANNOTATED_COLUMN))
        return df

    @staticmethod
    def _df_from_parquet(source: str) -> pl.DataFrame:
        """Load a polars DataFrame from a parquet file.

        Args:
            source: Path to the parquet file.

        Returns:
            The loaded polars DataFrame.
        """
        df = pl.read_parquet(source)
        if "modified_sequence" in df.columns:
            df = df.with_columns(pl.col("modified_sequence").alias(ANNOTATED_COLUMN))
        return df

    @classmethod
    def from_matchms(cls, spectra: list[Spectrum], shuffle: bool = False, is_annotated: bool = False) -> SpectrumDataFrame:
        """Create a SpectrumDataFrame from Matchms spectrum objects.

        Args:
            spectra: List of Matchms spectrum objects.
            shuffle: If True, shuffle the data. Defaults to False.
            is_annotated: If True, treat the spectra as annotated.
                Defaults to False.

        Returns:
            The resulting SpectrumDataFrame.

        Raises:
            ValueError: If the input parameters are invalid or incompatible.
        """
        df = SpectrumDataFrame._df_from_matchms(spectra)
        return cls(
            df=df,
            shuffle=shuffle,
            is_annotated=is_annotated,
        )

    @staticmethod
    def _parse_scan_number(native_id: str) -> int | None:
        """Parse the scan number from a spectrum's native ID.

        Args:
            native_id: The spectrum's native ID, e.g. `controllerType=0 controllerNumber=1 scan=812`.

        Returns:
            The scan number if `native_id` is a bare number or contains `scan=<n>`, otherwise
            None. IDs such as SCIEX `sample=1 period=1 cycle=812 experiment=3`, Bruker
            `merged=102 frame=5 ...` or `index=17` state no scan number.
        """
        native_id = native_id.strip()
        if native_id.isdigit():
            return int(native_id)

        match = re.search(r"\bscan=(\d+)", native_id)
        if match:
            return int(match.group(1))

        return None

    @staticmethod
    def _mgf_scan_number(metadata: dict[str, Any]) -> int | None:
        """Read the scan number of an MGF spectrum.

        The scan comes from `SCANS` when it is a scan number, a range or a list (the first scan of a range
        or list), else a `scan=<n>` native ID in the `TITLE`, else a Thermo-style `TITLE` of
        `<run>.<first scan>.<last scan>.<charge>`. Some files put a spectrum name in `SCANS`, e.g.
        `01296_A03_P013201_S00_N16_R1_2111`, it states no scan, and its leading digits are not one.

        Args:
            metadata: The spectrum's MGF parameters, with lowercase keys, as matchms reads them.

        Returns:
            The scan number, or None if the MGF entry does not state one.
        """
        scans = metadata.get("scans")
        if scans is not None:
            match = re.fullmatch(r"\s*(\d+)(?:\s*[-,]\s*\d+)*\s*", str(scans))
            if match:
                return int(match.group(1))

        title = metadata.get("title")
        if title is None:
            return None
        title = str(title)

        match = re.search(r"\bscan=(\d+)", title)
        if match:
            return int(match.group(1))

        match = re.match(r"\s*\S+\.(\d+)\.\d+\.\d+(?:\.dta)?(?:\s|$)", title)
        if match:
            return int(match.group(1))

        return None

    @staticmethod
    def _df_from_dict(data: dict[str, Any]) -> pl.DataFrame:
        precursor_mz = pl.Series(data["precursor_mz"], dtype=pl.Float64)
        charge = pl.Series(data["precursor_charge"], dtype=pl.Int64)
        df = pl.DataFrame(
            {
                "scan_number": pl.Series(
                    [None if x is None else SpectrumDataFrame._parse_scan_number(str(x)) for x in data["scan_number"]],
                    dtype=pl.Int64,
                ),
                "spectrum_index": pl.Series(data.get("spectrum_index", range(len(data["scan_number"]))), dtype=pl.Int64),
                ANNOTATED_COLUMN: pl.Series(data["sequence"], dtype=pl.Utf8),
                # A spectrum without a charge has no precursor mass.
                PrecursorMass.COLUMN_NAME: (precursor_mz * charge - charge * PROTON_MASS_AMU).cast(PrecursorMass().ext_storage()),
                PrecursorMz.COLUMN_NAME: pl.Series(data["precursor_mz"], dtype=PrecursorMz().ext_storage()),
                PrecursorCharge.COLUMN_NAME: pl.Series(data["precursor_charge"], dtype=PrecursorCharge().ext_storage()),
                RetentionTime.COLUMN_NAME: pl.Series(data["retention_time"], dtype=RetentionTime().ext_storage()),
                MzArray.COLUMN_NAME: pl.Series(data["mz_array"], dtype=MzArray().ext_storage()),
                IntensityArray.COLUMN_NAME: pl.Series(data["intensity_array"], dtype=IntensityArray().ext_storage()),
            }
        )
        return df

    @staticmethod
    def _df_from_matchms(spectra: list[Spectrum]) -> pl.DataFrame:
        """Load a polars DataFrame from a list of Matchms spectra.

        Args:
            spectra: List of Matchms spectrum objects.

        Returns:
            The loaded polars DataFrame.
        """
        data: dict[str, list[Any]] = {
            "scan_number": [],
            "spectrum_index": [],
            "sequence": [],
            "precursor_mass": [],
            "precursor_mz": [],
            "precursor_charge": [],
            "retention_time": [],
            "mz_array": [],
            "intensity_array": [],
        }

        for i, spectrum in enumerate(spectra):
            data["scan_number"].append(SpectrumDataFrame._mgf_scan_number(spectrum.metadata))
            data["spectrum_index"].append(i)
            data["sequence"].append(spectrum.metadata.get("peptide_sequence", ""))
            data["precursor_mass"].append(spectrum.metadata.get("pepmass", 0.0))
            data["precursor_mz"].append(spectrum.metadata.get("precursor_mz", 0.0))
            data["precursor_charge"].append(precursor_charge(spectrum.metadata.get("charge")))
            data["retention_time"].append(spectrum.metadata.get("retention_time", 0.0))
            data["mz_array"].append(spectrum.peaks.mz)
            data["intensity_array"].append(spectrum.peaks.intensities)

        df = SpectrumDataFrame._df_from_dict(data)

        return df

    @staticmethod
    def _df_to_matchms(df: pl.DataFrame) -> list[Spectrum]:
        """Convert a polars DataFrame to a list of Matchms spectra.

        Args:
            df: The input polars DataFrame.

        Returns:
            List of Matchms spectrum objects.
        """
        spectra = []

        for row in df.iter_rows(named=True):
            metadata = {
                "peptide_sequence": row[ANNOTATED_COLUMN],
                "precursor_mz": row[PrecursorMz.COLUMN_NAME],
                "charge": row[PrecursorCharge.COLUMN_NAME],
                "retention_time": row[RetentionTime.COLUMN_NAME],
            }

            mz_array = np.array(row[MzArray.COLUMN_NAME])
            intensity_array = np.array(row[IntensityArray.COLUMN_NAME])

            spectrum = Spectrum(mz_array, intensity_array, metadata=metadata)
            spectra.append(spectrum)

        return spectra

    def _check_type_spec(self) -> None:
        """Check the data type specifications for the DataFrame columns.

        This method validates that important columns have the correct data types.
        """
        # Check expected columns using extension type COLUMN_NAME attributes
        expected_cols = [
            MzArray.COLUMN_NAME,
            IntensityArray.COLUMN_NAME,
            PrecursorMz.COLUMN_NAME,
            PrecursorCharge.COLUMN_NAME,
        ]
        if self.is_annotated:
            expected_cols.append(ANNOTATED_COLUMN)

        missing_cols = []
        if self._is_native:
            # Check all parquet files in parallel
            with ThreadPoolExecutor() as executor:
                # First check for missing columns
                def check_columns(file_path: str) -> list[str]:
                    columns = pl.scan_parquet(file_path).collect_schema().keys()
                    return [col for col in expected_cols if col not in columns]

                missing_cols_results = list(executor.map(check_columns, self._file_paths))
                missing_cols = next((cols for cols in missing_cols_results if cols), [])

                # If no missing columns and we need to check annotations
                if not missing_cols and self.is_annotated:

                    def count_missing_annotations(file_path: str) -> AnnotationCounts:
                        counts = (
                            pl.scan_parquet(file_path)
                            .select(SpectrumDataFrame._missing_annotation().sum().alias("missing"), pl.len().alias("rows"))
                            .collect()
                        )
                        return AnnotationCounts(missing=counts["missing"].item(), rows=counts["rows"].item())

                    per_file = list(executor.map(count_missing_annotations, self._file_paths))
                    num_missing = sum(c.missing for c in per_file)
                    if num_missing > 0:
                        raise SpectrumDataFrame._annotation_error(num_missing, sum(c.rows for c in per_file))
        else:
            assert self.df is not None
            # Check only self.df
            missing_cols = [col for col in expected_cols if col not in self.df.columns]
            if not missing_cols and self.is_annotated:
                num_missing = self.df.select(SpectrumDataFrame._missing_annotation().sum()).item()
                if num_missing > 0:
                    raise SpectrumDataFrame._annotation_error(num_missing, self.df.height)

            if not missing_cols and self.df.height > 0:
                # In non-native mode also check that some spectrum has a charge: DIA data has none.
                charge_col = self.df[PrecursorCharge.COLUMN_NAME]
                if hasattr(charge_col.dtype, "ext_storage"):
                    charge_col = charge_col.ext.storage()
                if (charge_col.is_null() | (charge_col == 0)).all():
                    logger.warning(f"No spectrum has a precursor charge. {NO_CHARGE_ADVICE}")

        if missing_cols:
            plural_s = "s" if len(missing_cols) > 1 else ""
            missing_col_names = ", ".join(missing_cols)
            raise ValueError(f"Column{plural_s} missing! Missing column{plural_s}: {missing_col_names}")

    @classmethod
    def concatenate(cls, sdf: list[SpectrumDataFrame]) -> SpectrumDataFrame:
        """Concatenate a list of SpectrumDataFrames.

        Warning:
            This function loads the entire dataset into memory. For large datasets,
            this may consume a significant amount of RAM.

        Args:
            sdf: List of SpectrumDataFrames to concatenate.

        Returns:
            The resulting concatenated SpectrumDataFrame.
        """
        return cls(pl.concat([x.to_polars(return_lazy=False) for x in sdf]))

    def get_unique_sequences(self) -> set[str]:
        """Retrieve unique peptide sequences from the dataset.

        Returns:
            A set of unique peptide sequences.

        Raises:
            ValueError: If the dataset is not annotated.
        """
        return set(self.get_unique_sequences_series().to_list())

    def get_unique_sequences_series(self) -> pl.Series:
        """Retrieve unique peptide sequences from the dataset as a polars Series.

        In lazy mode the files are scanned in parallel.

        Returns:
            pl.Series: The unique peptide sequences.

        Raises:
            ValueError: If the dataset is not annotated.
        """
        if not self.is_annotated:
            raise ValueError("Only annotated datasets have sequences.")

        if self._is_native:
            per_file = [
                pl.scan_parquet(fp).filter(self._filter_series_per_file[fp]).select(pl.col(ANNOTATED_COLUMN).unique()) for fp in self._file_paths
            ]
            if not per_file:
                return pl.Series(ANNOTATED_COLUMN, [], dtype=pl.String)
            return pl.concat(per_file).unique().collect()[ANNOTATED_COLUMN]
        else:
            assert self.df is not None
            return self.df[ANNOTATED_COLUMN].unique()

    def get_sequence_counts(self) -> pl.DataFrame:
        """Count the spectra of each peptide sequence in the dataset, after its filters.

        Returns:
            Columns `sequence` and `count`, one row per distinct sequence.

        Raises:
            ValueError: If the dataset is not annotated.
        """
        if not self.is_annotated:
            raise ValueError("Only annotated datasets have sequences.")

        if self._is_native:
            parts = [
                pl.scan_parquet(fp)
                .filter(self._filter_series_per_file[fp])
                .group_by(pl.col(ANNOTATED_COLUMN).alias("sequence"))
                .agg(pl.len().alias("count"))
                .collect()
                for fp in self._file_paths
            ]
            if not parts:
                return pl.DataFrame(schema={"sequence": pl.String, "count": pl.Int64})
            counts = pl.concat(parts).group_by("sequence").agg(pl.col("count").sum())
        else:
            assert self.df is not None
            counts = self.df.group_by(pl.col(ANNOTATED_COLUMN).alias("sequence")).agg(pl.len().alias("count"))
        return counts.with_columns(pl.col("sequence").cast(pl.String), pl.col("count").cast(pl.Int64))

    def get_vocabulary(self, tokenize_fn: Callable) -> set[Token]:
        """Get the vocabulary of unique residues from peptide sequences.

        Args:
            tokenize_fn: Function to tokenize peptide sequences.

        Returns:
            A set of unique residues.

        Raises:
            ValueError: If the dataset is not annotated.
        """
        if not self.is_annotated:
            raise ValueError("Only annotated datasets have residue vocabularies.")

        sequences = self.get_unique_sequences()
        residues = set()
        for x in sequences:
            residues.update(set(tokenize_fn(x)))
        return residues

    def validate_precursor_mass(self, metrics: Metrics, tolerance_ppm: float = 50) -> int:
        """Validate precursor mz matching the annotations.

        Args:
            metrics: InstaNovo metrics class for calculating sequence mass.
            tolerance_ppm: Tolerance to match precursor mass, in ppm.

        Returns:
            Number of precursor matches

        Raises:
            ValueError: If none of the sequences match the precursor mz.
            ValueError: If SpectrumDataFrame is not annotated.
        """
        if not self.is_annotated:
            raise ValueError("Cannot verify precursor mass without annotations.")

        if self._is_native:
            num_matches_precursor = 0
            for fp in self._file_paths:
                result = (
                    pl.scan_parquet(fp)
                    .filter(self._filter_series_per_file[fp])
                    .select(
                        [
                            pl.col(ANNOTATED_COLUMN),
                            pl.col(PrecursorMz.COLUMN_NAME),
                            pl.col(PrecursorCharge.COLUMN_NAME),
                        ]
                    )
                    .with_columns(
                        [
                            pl.struct(
                                [
                                    ANNOTATED_COLUMN,
                                    pl.col(PrecursorMz.COLUMN_NAME),
                                    pl.col(PrecursorCharge.COLUMN_NAME),
                                ]
                            )
                            .map_elements(
                                lambda x: metrics.matches_precursor(
                                    x[ANNOTATED_COLUMN],
                                    x[PrecursorMz.COLUMN_NAME],
                                    x[PrecursorCharge.COLUMN_NAME],
                                    precursor_tolerance_ppm=tolerance_ppm,
                                )[0],
                                return_dtype=pl.Boolean,
                            )
                            .alias("precursor_match")
                        ]
                    )
                    .select(pl.col("precursor_match").sum().alias("num_matches_precursor"))
                )
                num_matches_precursor += result.collect()["num_matches_precursor"][0]
        else:
            assert self.df is not None
            result = (
                self.df.select(
                    [
                        pl.col(ANNOTATED_COLUMN),
                        pl.col(PrecursorMz.COLUMN_NAME),
                        pl.col(PrecursorCharge.COLUMN_NAME),
                    ]
                )
                .with_columns(
                    [
                        pl.struct(
                            pl.col(ANNOTATED_COLUMN),
                            pl.col(PrecursorMz.COLUMN_NAME),
                            pl.col(PrecursorCharge.COLUMN_NAME),
                        )
                        .map_elements(
                            lambda x: metrics.matches_precursor(
                                x[ANNOTATED_COLUMN],
                                x[PrecursorMz.COLUMN_NAME],
                                x[PrecursorCharge.COLUMN_NAME],
                                precursor_tolerance_ppm=tolerance_ppm,
                            )[0],
                            return_dtype=pl.Boolean,
                        )
                        .alias("precursor_match")
                    ]
                )
                .select(pl.col("precursor_match").sum().alias("num_matches_precursor"))
            )
            num_matches_precursor = result["num_matches_precursor"][0]

        if num_matches_precursor == 0:
            raise ValueError("None of the sequence labels in the dataset match the precursor mz. Check sequences and residue set for errors.")
        elif num_matches_precursor < len(self):
            logger.warning(
                f"{len(self) - num_matches_precursor:,d} "
                f"({(1 - num_matches_precursor / len(self)) * 100:.2f}%) of the sequence labels "
                f"do not match the precursor mz to {tolerance_ppm}ppm."
            )

        return num_matches_precursor

    def sample_subset(self, fraction: float, seed: int | None = None) -> None:
        """Sample a subset of the dataset.

        Args:
            fraction: Fraction of the dataset to sample.
            seed: Random seed for reproducibility.
        """
        if fraction >= 1:
            return
        if self._is_native:
            # One generator for all files, so each file gets its own draw.
            rng = np.random.default_rng(seed)
            for fp in self._file_paths:
                keep = self._filter_series_per_file[fp].to_numpy().copy()
                keep[keep] = rng.random(keep.sum()) < fraction
                self._filter_series_per_file[fp] &= pl.Series(keep)
                if not self._shuffle:
                    self._update_file_indices()
                self._reset_current_file()
        else:
            assert self.df is not None
            self.df = self.df.sample(fraction=fraction, seed=seed)

    def validate_data(self) -> bool:
        """Check that every spectrum is well formed, logging how many fail each check.

        A spectrum fails when its peak list is missing or empty, its m/z and intensity arrays differ
        in length, an m/z is not positive and finite, an intensity is negative or not finite, its
        precursor m/z is not positive and finite, or it has no precursor charge or a negative one.

        The required columns, and a sequence for every spectrum of an annotated dataset, are
        already checked when the dataset is created.

        Returns:
            True if every spectrum passes every check, False otherwise.
        """
        data = self.to_polars(return_lazy=True)
        lf = data.lazy() if isinstance(data, pl.DataFrame) else data
        schema = lf.collect_schema()

        def column(name: str) -> pl.Expr:
            # Polars cannot evaluate list or comparison expressions on an extension type itself.
            return pl.col(name).ext.storage() if hasattr(schema[name], "ext_storage") else pl.col(name)

        mz = column(MzArray.COLUMN_NAME)
        intensity = column(IntensityArray.COLUMN_NAME)
        precursor_mz = column(PrecursorMz.COLUMN_NAME)
        charge = column(PrecursorCharge.COLUMN_NAME)
        element = pl.element()
        checks = {
            "a missing or empty peak list": mz.is_null() | (mz.list.len() == 0),
            "m/z and intensity arrays of different lengths": intensity.is_null() | (mz.list.len() != intensity.list.len()),
            "an m/z that is not positive and finite": mz.list.eval(~(element.is_finite() & (element > 0)).fill_null(False)).list.any(),
            "an intensity that is negative or not finite": intensity.list.eval(~(element.is_finite() & (element >= 0)).fill_null(False)).list.any(),
            "a precursor m/z that is not positive and finite": ~(precursor_mz.is_finite() & (precursor_mz > 0)).fill_null(False),
            "no precursor charge": charge.is_null() | (charge == 0),
            "a negative precursor charge": charge < 0,
        }

        counts = lf.select(
            pl.len().alias("total"),
            *[expression.fill_null(False).sum().alias(name) for name, expression in checks.items()],
        ).collect()
        total = counts["total"].item()
        valid = True
        for name in checks:
            failed = counts[name].item()
            if failed:
                valid = False
                logger.warning(f"{failed:,} of {total:,} spectra have {name}.")
        return valid

    def __del__(self) -> None:
        """Clean up the resources when the object is destroyed.

        This includes shutting down the thread pool executor and removing temporary files.
        """
        if self.executor:
            self.executor.shutdown(wait=True)
        if self._temp_directory is not None and os.path.exists(self._temp_directory):
            shutil.rmtree(self._temp_directory)

    def _strip_shape_info(self, s: str) -> str:
        """Adjust the string representation of a SpectrumDataFrame for lazy loading.

        Strips shape information that would only correspond to the first temporary file.

        Args:
            s: The string representation of the SpectrumDataFrame.

        Returns:
            The adjusted string representation of the SpectrumDataFrame.
        """
        # Pattern to match rows and columns lines
        pattern = re.compile(r"(Rows:\s*\d+\s*Columns:\s*\d+)")
        # Replace the shape with a placeholder
        return pattern.sub("Shape: unknown in lazy loading mode.", s)

    @staticmethod
    def _truncate_list_repr(s: str, max_items: int = 3) -> str:
        """Find and truncate long lists within the SpectrumDataFrame string preview.

        Args:
            s: String representation of SpectrumDataFrame.
            max_items: Maximum number of list items to display at the list's head and tail.

        Returns:
            SpectrumDataFrame string representation with truncated list items, if necessary.
        """

        def process_list(match: re.Match) -> str:
            # Extract the list content
            list_content = match.group(1)
            # Convert to a Python list
            values = list(map(str.strip, list_content.split(",")))
            # Truncate if necessary
            if len(values) > 2 * max_items:
                truncated = values[:max_items] + ["..."] + values[-max_items:]
            else:
                truncated = values
            # Rebuild the list as a string
            return f"[{', '.join(truncated)}]"

        # Regex to find lists in the string
        list_pattern = re.compile(r"\[([^\]]*?)\]")
        # Apply truncation to all matches
        return list_pattern.sub(process_list, s)

    def _display_string_preview(self, df: pl.DataFrame | SpectrumDataFrame) -> str:
        """String preview of SpectrumDataFrame, truncating long list items.

        Args:
            df: SpectrumDataFrame or Polars form of
                SpectrumDataFrame for string representation.

        Returns:
            String representation of SpectrumDataFrame.
        """
        if not isinstance(df, pl.DataFrame):
            df = df.to_polars(return_lazy=False)

        preview = df.glimpse(max_items_per_column=self.max_items_per_column, max_colname_length=self.max_colname_length, return_type="string")

        if self.is_lazy:
            preview = self._strip_shape_info(preview)

        preview = self._truncate_list_repr(preview)

        return preview

    def __str__(self) -> str:
        """A user-friendly string representation of the SpectrumDataFrame object.

        Returns:
            String representation of SpectrumDataFrame.
        """
        # Metadata summary
        output = f"<SpectrumDataFrame | Lazy Loaded: {'Yes' if self.is_lazy else 'No'}>\n"

        if not self._is_native:
            # Eager loading, or a frame built from a DataFrame: the data is already in memory.
            assert self.df is not None
            output += self._display_string_preview(self.df)

        else:
            # Lazy loading from files: only load the first file.
            temp_sdf = self.load(self._file_paths[0])
            output += self._display_string_preview(temp_sdf)

        return output

    def __repr__(self) -> str:
        """An unambiguous string representation of the SpectrumDataFrame object.

        This method is intended to provide enough detail to reconstruct the SpectrumDataFrame
        object (if possible) or for debugging purposes. It includes all relevant attributes
        in a nested format.

        Returns:
            String representation of SpectrumDataFrame.
        """

        def adjust_indentation(input_string: str) -> str:
            """Adjusts the indentation of a multiline string based on the number of leading tabs.

            Args:
                input_string: The input string with potential leading tabs.

            Returns:
                A string with consistent indentation after each newline.
            """
            # Find the leading tabs at the beginning of the string
            match = re.match(r"^(\t*)", input_string)
            if match:
                leading_tabs = match.group(1)  # Capture the leading tabs
            else:
                leading_tabs = ""

            # Add the leading tabs after every newline
            adjusted_string = input_string.replace("\n", "\n" + leading_tabs)

            return adjusted_string

        def pretty(d: dict, indent: int = 1) -> str:
            """Recursively formats a dictionary into a pretty indented string.

            Args:
                d: The dictionary to format.
                indent: The current indentation level.

            Returns:
                A pretty-formatted string representation of the dictionary.
            """
            lines = []
            for key, value in d.items():
                lines.append("\t" * indent + str(key) + " =")  # Add the key
                if isinstance(value, dict):
                    # Recursively format nested dictionary
                    lines.append(pretty(value, indent + 1))
                else:
                    # Add the value
                    next_rep = "\t" * (indent + 1) + str(value)
                    if isinstance(value, pl.DataFrame) or isinstance(value, pl.Series):
                        # Find how many tabs are at the front of the string,
                        # and add that many tabs after every newline entry.
                        next_rep = adjust_indentation(next_rep)

                    lines.append(next_rep)

            return "\n".join(lines)

        class_name = self.__class__.__name__
        attributes = pretty(vars(self))
        rep = f"{class_name}(\n{attributes}\n)"

        return rep


def _format_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def _standard_arrow_type(arrow_type: pa.DataType) -> pa.DataType:
    """Return `arrow_type` as the type `Dataset.from_pandas` gives with pandas 2.

    Polars exports strings and lists with 64-bit offsets, fixed-size `Array` columns as
    `fixed_size_list`, string views as `string_view` and categoricals as dictionaries, going
    through pandas 2 turns all of these into plain `string` and `list` types. pandas 3 keeps
    strings as `large_string`, this keeps `string` whichever pandas is installed.
    """
    if pa.types.is_dictionary(arrow_type):
        return _standard_arrow_type(arrow_type.value_type)
    if pa.types.is_large_string(arrow_type) or pa.types.is_string_view(arrow_type):
        return pa.string()
    if pa.types.is_large_binary(arrow_type) or pa.types.is_binary_view(arrow_type):
        return pa.binary()
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
        or pa.types.is_list_view(arrow_type)
    ):
        return pa.list_(_standard_arrow_type(arrow_type.value_type))
    if pa.types.is_struct(arrow_type):
        return pa.struct([pa.field(field.name, _standard_arrow_type(field.type), field.nullable) for field in arrow_type])
    return arrow_type
