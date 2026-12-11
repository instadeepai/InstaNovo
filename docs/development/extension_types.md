# Extension Types for Mass Spectrometry Data

InstaNovo uses [Polars extension types](https://arrow.apache.org/docs/format/Columnar.html#extension-types) to provide semantic meaning to mass spectrometry data columns. This guide explains how extension types work, how to use them, and important gotchas to keep in mind.

## What are Extension Types?

Extension types are a feature of the Apache Arrow columnar format that allow you to attach semantic metadata to columns while preserving the underlying storage type. In InstaNovo, we use extension types to clearly identify what each column represents in mass spectrometry data.

For example, instead of seeing a generic `list[f64]` type for an m/z array, you'll see `ext[m/z]` which immediately tells you what the data represents.

## Available Extension Types

InstaNovo defines the following extension types in `instanovo.types`:

| Extension Type | Column Name | Storage Type | Description |
|----------------|-------------|--------------|-------------|
| `MzArray` | `mz_array` | `List(Float64)` | Mass-to-charge ratio arrays |
| `IntensityArray` | `intensity_array` | `List(Float64)` | Peak intensity arrays |
| `PrecursorMz` | `precursor_mz` | `Float64` | Precursor m/z value |
| `PrecursorCharge` | `precursor_charge` | `Int64` | Precursor charge state |
| `PrecursorMass` | `precursor_mass` | `Float64` | Precursor neutral mass |
| `RetentionTime` | `retention_time` | `Float64` | Chromatographic retention time |

## Basic Usage

### Accessing Column Names

Each extension type has a `COLUMN_NAME` attribute for accessing the standard column name:

```python
from instanovo.types import MzArray, PrecursorCharge

# Get column names
print(MzArray.COLUMN_NAME)        # "mz_array"
print(PrecursorCharge.COLUMN_NAME)  # "precursor_charge"
```

### Accessing Storage Types

You can get the underlying Polars storage type from an extension type instance:

```python
from instanovo.types import MzArray, PrecursorCharge

mz_type = MzArray()
charge_type = PrecursorCharge()

print(mz_type.ext_storage())      # List(Float64)
print(charge_type.ext_storage())  # Int64
```

### Loading Data with Extension Types

Importing any module from `instanovo` registers its custom types with Polars, allowing Parquet files written by InstaNovo to be read back with the original types. Without this import, Polars warns that the `instanovo.*` extension types are unregistered and loads the columns using their underlying storage types instead. To read these files without importing InstaNovo, set `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`.

When you load data using `SpectrumDataFrame`, extension types are automatically applied:

```python
import polars as pl
from instanovo.utils.data_handler import SpectrumDataFrame

# Create sample data
data = {
    "scan_number": [101, 102, 103],
    "experiment_name": ["Exp_A", "Exp_A", "Exp_A"],
    "mz_array": [
        [100.1, 200.2, 300.3],
        [150.5, 250.6],
        [120.0, 240.0, 360.0, 480.0],
    ],
    "intensity_array": [
        [1000.0, 500.0, 250.0],
        [800.0, 100.0],
        [2000.0, 1000.0, 500.0, 250.0],
    ],
    "precursor_mz": [200.2, 250.6, 300.0],
    "precursor_charge": [2, 3, 2],
}

df = pl.DataFrame(data)
sdf = SpectrumDataFrame(df=df)

# Check the schema - columns now have extension types
print(sdf.df.schema)
# Schema({
#     'scan_number': Int64, 
#     'experiment_name': String, 
#     'mz_array': MzArray, 
#     'intensity_array': IntensityArray, 
#     'precursor_mz': PrecursorMz, 
#     'precursor_charge': PrecursorCharge
# })
```

## Important Gotchas

<!-- markdownlint-disable MD046 -->
!!! warning "Extension Types Require Special Handling"

    Extension types in Polars wrap the underlying storage type, which means some operations that work on the storage type don't work directly on the extension type. You must access the underlying storage first.
<!-- markdownlint-enable MD046 -->

### 1. List Operations Require `.ext.storage()`

Operations like `.list.len()`, `.list.max()`, or `.list.mean()` don't work directly on extension-typed list columns:

<!-- skip: next "shows the error" -->
```python
# ❌ This will fail:
sdf.df.select(pl.col("mz_array").list.len())
# polars.exceptions.InvalidOperationError: expected List data type for list operation, got: ext[m/z]
```

```python
# ✅ Use .ext.storage() to access the underlying list:
sdf.df.select(pl.col("mz_array").ext.storage().list.len())
# shape: (3, 1)
# ┌──────────┐
# │ mz_array │
# │ ---      │
# │ u32      │
# ╞══════════╡
# │ 3        │
# │ 2        │
# │ 4        │
# └──────────┘
```

### 2. Arithmetic Operations Require `.ext.storage()`

Aggregations like `.sum()`, `.mean()`, `.min()`, `.max()` on scalar extension types also need `.ext.storage()`:

<!-- skip: next "shows the error" -->
```python
# ❌ This will fail:
sdf.df.select(pl.col("precursor_charge").sum())
# polars.exceptions.InvalidOperationError: `sum` operation not supported for dtype `ext[charge]`
```

```python
# ✅ Use .ext.storage() first:
sdf.df.select(pl.col("precursor_charge").ext.storage().sum())
# shape: (1, 1)
# ┌──────────────────┐
# │ precursor_charge │
# │ ---              │
# │ i64              │
# ╞══════════════════╡
# │ 7                │
# └──────────────────┘
```

### 3. Filtering and Comparisons Also Require `.ext.storage()`

Even basic filtering and comparison operations need `.ext.storage()`:

<!-- skip: next "shows the error" -->
```python
# ❌ This will fail:
sdf.df.filter(pl.col("precursor_charge") > 2)
# polars.exceptions.SchemaError: could not evaluate '>' comparison between series 'precursor_charge' of dtype: Extension(PyExtensionType(name='instanovo.precursor_charge'), Int64) and series 'literal' of dtype: Int32
```

```python
# ✅ Use .ext.storage() for filtering:
sdf.df.filter(pl.col("precursor_charge").ext.storage() > 2)
# shape: (1, 6)
# ┌─────────────┬─────────────────┬────────────────┬────────────────┬────────────────┬────────────────┐
# │ scan_number ┆ experiment_name ┆ mz_array       ┆ intensity_arra ┆ precursor_mz   ┆ precursor_char │
# │ ---         ┆ ---             ┆ ---            ┆ y              ┆ ---            ┆ ge             │
# │ i64         ┆ str             ┆ ext[m/z]       ┆ ---            ┆ ext[precursor_ ┆ ---            │
# │             ┆                 ┆                ┆ ext[intensity] ┆ mz]            ┆ ext[charge]    │
# ╞═════════════╪═════════════════╪════════════════╪════════════════╪════════════════╪════════════════╡
# │ 102         ┆ Exp_A           ┆ [150.5, 250.6] ┆ [800.0, 100.0] ┆ 250.6          ┆ 3              │
# └─────────────┴─────────────────┴────────────────┴────────────────┴────────────────┴────────────────┘
sdf.df.filter(pl.col("precursor_mz").ext.storage() < 500.0)
# shape: (3, 6)
# ┌─────────────┬─────────────────┬──────────────────────────┬────────────────────┬───────────────────┬──────────────────┐
# │ scan_number ┆ experiment_name ┆ mz_array                 ┆ intensity_array    ┆ precursor_mz      ┆ precursor_charge │
# │ ---         ┆ ---             ┆ ---                      ┆ ---                ┆ ---               ┆ ---              │
# │ i64         ┆ str             ┆ ext[m/z]                 ┆ ext[intensity]     ┆ ext[precursor_mz] ┆ ext[charge]      │
# ╞═════════════╪═════════════════╪══════════════════════════╪════════════════════╪═══════════════════╪══════════════════╡
# │ 101         ┆ Exp_A           ┆ [100.1, 200.2, 300.3]    ┆ [1000.0, 500.0,    ┆ 200.2             ┆ 2                │
# │             ┆                 ┆                          ┆ 250.0]             ┆                   ┆                  │
# │ 102         ┆ Exp_A           ┆ [150.5, 250.6]           ┆ [800.0, 100.0]     ┆ 250.6             ┆ 3                │
# │ 103         ┆ Exp_A           ┆ [120.0, 240.0, … 480.0]  ┆ [2000.0, 1000.0, … ┆ 300.0             ┆ 2                │
# │             ┆                 ┆                          ┆ 250.0]             ┆                   ┆                  │
# └─────────────┴─────────────────┴──────────────────────────┴────────────────────┴───────────────────┴──────────────────┘
```

### 4. Type Checking

To check if a column has an extension type, use `hasattr` on the dtype:

```python
col = sdf.df["precursor_charge"]

if hasattr(col.dtype, "ext_storage"):
    # It's an extension type, get storage for operations
    result = col.ext.storage().sum()
else:
    # Regular type, use directly
    result = col.sum()
```

### 5. Writing to Parquet

Extension type metadata is preserved when writing to Parquet files, so data round-trips correctly:

```python
# Save with extension types
sdf.df.write_parquet("data.parquet")

# Load - extension types are restored
loaded = pl.read_parquet("data.parquet")
print(loaded.schema)  # Extension types preserved
# Schema({'scan_number': Int64, 'experiment_name': String, 'mz_array': MzArray, 'intensity_array': IntensityArray, 'precursor_mz': PrecursorMz, 'precursor_charge': PrecursorCharge})
```

#### Stripping vs. Disabling Extension Types

There are two methods to work without extension types, each for different scenarios:

| Method | Use When | Input | Output |
|--------|----------|-------|--------|
| `_strip_extension_types(df)` | You already have a DataFrame with extension types and need to remove them | DataFrame with extension types | DataFrame with storage types |
| `_cast_columns(df, use_extension_types=False)` | You're loading/creating data and want to skip extension types entirely | Raw DataFrame (any types) | DataFrame with correct storage types, no extensions |

#### `_strip_extension_types()` — Remove Existing Extension Types

Use this when you have a `SpectrumDataFrame` (which has extension types applied) and need to export it for external tools:

```python
from instanovo.utils.data_handler import SpectrumDataFrame

# Load data - extension types are applied automatically
sdf = SpectrumDataFrame.load("data.mgf", lazy=False)
print(sdf.df.schema)
# Schema({..., 'mz_array': MzArray, 'precursor_charge': PrecursorCharge, ...})

# Strip extension types for export
stripped_df = SpectrumDataFrame._strip_extension_types(sdf.df)
stripped_df.write_parquet("portable_data.parquet")
print(stripped_df.schema)
# Schema({..., 'mz_array': List(Float64), 'precursor_charge': Int64, ...})
```

**When to use `_strip_extension_types()`:**

| Use Case | Strip? |
|----------|--------|
| Exporting for HuggingFace datasets | ✅ Yes |
| Exporting for pandas/external tools | ✅ Yes |
| Internal Polars-only workflows | ❌ No |
| `SpectrumDataFrame.save()` | ✅ Automatic |

!!! note "InstaNovo handles this automatically"
    When using `SpectrumDataFrame.save()` or creating temporary parquet files during data loading, InstaNovo automatically strips extension types for maximum compatibility. Extension types are re-applied when loading data back into memory.

#### `_cast_columns(..., use_extension_types=False)` — Skip Extension Types During Loading

Use this when you're processing raw data and want to avoid extension types from the start (e.g., for performance-critical pipelines or debugging):

```python
import polars as pl
from instanovo.utils.data_handler import SpectrumDataFrame

# Raw DataFrame with incorrect types
raw_df = pl.DataFrame({
    "mz_array": [[100.1, 200.2], [150.5]],  # List[Float64]
    "precursor_charge": [2, 3],              # Int64
})

# Cast to correct storage types WITHOUT applying extension types
df = SpectrumDataFrame._cast_columns(raw_df, use_extension_types=False)
print(df.schema)
# Schema({'mz_array': List(Float64), 'precursor_charge': Int64})
# Note: types are List(Float64) and Int64, NOT MzArray and PrecursorCharge
```

**When to use `_cast_columns(..., use_extension_types=False)`:**

| Use Case | Disable? |
|----------|----------|
| Debugging type-related issues | ✅ Yes |
| Maximum compatibility pipelines | ✅ Yes |
| Performance-critical code (avoids type wrapping overhead) | ✅ Maybe |
| Normal InstaNovo workflows | ❌ No |

## Complete Example

Here's a complete example demonstrating extension types:

```python
import polars as pl
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.types import MzArray, IntensityArray, PrecursorCharge, PrecursorMz


# 1. Create sample MS data
data = {
    "scan_number": [101, 102, 103],
    "experiment_name": ["Exp_A", "Exp_A", "Exp_A"],
    "mz_array": [
        [100.1, 200.2, 300.3],
        [150.5, 250.6],
        [120.0, 240.0, 360.0, 480.0],
    ],
    "intensity_array": [
        [1000.0, 500.0, 250.0],
        [800.0, 100.0],
        [2000.0, 1000.0, 500.0, 250.0],
    ],
    "precursor_mz": [200.2, 250.6, 300.0],
    "precursor_charge": [2, 3, 2],
}

# 2. Create SpectrumDataFrame (applies extension types automatically)
df_raw = pl.DataFrame(data)
print("Before SpectrumDataFrame (standard types):")
print(df_raw)
print()

sdf = SpectrumDataFrame(df=df_raw)
print("After SpectrumDataFrame (with extension types):")
print(sdf.df)
print()

# 3. Verify types
print("Schema:")
for col, dtype in sdf.df.schema.items():
    print(f"  {col}: {dtype}")
print()

# 4. Perform operations using .ext.storage()
print("Analysis (using .ext.storage() for operations):")
analysis = sdf.df.select([
    pl.col("scan_number"),
    pl.col(MzArray.COLUMN_NAME).ext.storage().list.len().alias("num_peaks"),
    pl.col(MzArray.COLUMN_NAME).ext.storage().list.max().alias("max_mz"),
    pl.col(IntensityArray.COLUMN_NAME).ext.storage().list.max().alias("max_intensity"),
    pl.col(IntensityArray.COLUMN_NAME).ext.storage().list.sum().alias("total_ion_current"),
    pl.col(PrecursorCharge.COLUMN_NAME).ext.storage().alias("charge"),
])
print(analysis)
print()

# 5. Filtering also requires .ext.storage()
print("Filtered (charge == 2):")
filtered = sdf.df.filter(pl.col(PrecursorCharge.COLUMN_NAME).ext.storage() == 2)
print(filtered)
```

Output:

```text
Before SpectrumDataFrame (standard types):
shape: (3, 6)
┌─────────────┬─────────────────┬─────────────────────────┬───────────────────────────┬──────────────┬──────────────────┐
│ scan_number ┆ experiment_name ┆ mz_array                ┆ intensity_array           ┆ precursor_mz ┆ precursor_charge │
│ ---         ┆ ---             ┆ ---                     ┆ ---                       ┆ ---          ┆ ---              │
│ i64         ┆ str             ┆ list[f64]               ┆ list[f64]                 ┆ f64          ┆ i64              │
╞═════════════╪═════════════════╪═════════════════════════╪═══════════════════════════╪══════════════╪══════════════════╡
│ 101         ┆ Exp_A           ┆ [100.1, 200.2, 300.3]   ┆ [1000.0, 500.0, 250.0]    ┆ 200.2        ┆ 2                │
│ 102         ┆ Exp_A           ┆ [150.5, 250.6]          ┆ [800.0, 100.0]            ┆ 250.6        ┆ 3                │
│ 103         ┆ Exp_A           ┆ [120.0, 240.0, … 480.0] ┆ [2000.0, 1000.0, … 250.0] ┆ 300.0        ┆ 2                │
└─────────────┴─────────────────┴─────────────────────────┴───────────────────────────┴──────────────┴──────────────────┘

After SpectrumDataFrame (with extension types):
shape: (3, 6)
┌─────────────┬─────────────────┬─────────────────────────┬───────────────────────────┬───────────────────┬──────────────────┐
│ scan_number ┆ experiment_name ┆ mz_array                ┆ intensity_array           ┆ precursor_mz      ┆ precursor_charge │
│ ---         ┆ ---             ┆ ---                     ┆ ---                       ┆ ---               ┆ ---              │
│ i64         ┆ str             ┆ ext[m/z]                ┆ ext[intensity]            ┆ ext[precursor_mz] ┆ ext[charge]      │
╞═════════════╪═════════════════╪═════════════════════════╪═══════════════════════════╪═══════════════════╪══════════════════╡
│ 101         ┆ Exp_A           ┆ [100.1, 200.2, 300.3]   ┆ [1000.0, 500.0, 250.0]    ┆ 200.2             ┆ 2                │
│ 102         ┆ Exp_A           ┆ [150.5, 250.6]          ┆ [800.0, 100.0]            ┆ 250.6             ┆ 3                │
│ 103         ┆ Exp_A           ┆ [120.0, 240.0, … 480.0] ┆ [2000.0, 1000.0, … 250.0] ┆ 300.0             ┆ 2                │
└─────────────┴─────────────────┴─────────────────────────┴───────────────────────────┴───────────────────┴──────────────────┘

Schema:
  scan_number: Int64
  experiment_name: String
  mz_array: MzArray
  intensity_array: IntensityArray
  precursor_mz: PrecursorMz
  precursor_charge: PrecursorCharge

Analysis (using .ext.storage() for operations):
shape: (3, 6)
┌─────────────┬───────────┬────────┬───────────────┬───────────────────┬────────┐
│ scan_number ┆ num_peaks ┆ max_mz ┆ max_intensity ┆ total_ion_current ┆ charge │
│ ---         ┆ ---       ┆ ---    ┆ ---           ┆ ---               ┆ ---    │
│ i64         ┆ u32       ┆ f64    ┆ f64           ┆ f64               ┆ i64    │
╞═════════════╪═══════════╪════════╪═══════════════╪═══════════════════╪════════╡
│ 101         ┆ 3         ┆ 300.3  ┆ 1000.0        ┆ 1750.0            ┆ 2      │
│ 102         ┆ 2         ┆ 250.6  ┆ 800.0         ┆ 900.0             ┆ 3      │
│ 103         ┆ 4         ┆ 480.0  ┆ 2000.0        ┆ 3750.0            ┆ 2      │
└─────────────┴───────────┴────────┴───────────────┴───────────────────┴────────┘

Filtered (charge == 2):
shape: (2, 6)
┌─────────────┬─────────────────┬─────────────────────────┬───────────────────────────┬───────────────────┬──────────────────┐
│ scan_number ┆ experiment_name ┆ mz_array                ┆ intensity_array           ┆ precursor_mz      ┆ precursor_charge │
│ ---         ┆ ---             ┆ ---                     ┆ ---                       ┆ ---               ┆ ---              │
│ i64         ┆ str             ┆ ext[m/z]                ┆ ext[intensity]            ┆ ext[precursor_mz] ┆ ext[charge]      │
╞═════════════╪═════════════════╪═════════════════════════╪═══════════════════════════╪═══════════════════╪══════════════════╡
│ 101         ┆ Exp_A           ┆ [100.1, 200.2, 300.3]   ┆ [1000.0, 500.0, 250.0]    ┆ 200.2             ┆ 2                │
│ 103         ┆ Exp_A           ┆ [120.0, 240.0, … 480.0] ┆ [2000.0, 1000.0, … 250.0] ┆ 300.0             ┆ 2                │
└─────────────┴─────────────────┴─────────────────────────┴───────────────────────────┴───────────────────┴──────────────────┘
```

### Filtering by Derived Values

You can chain these operations to filter spectra based on computed statistics:

```python
# Keep only spectra with at least 3 peaks and TIC > 1000
sdf.df.filter(
    (pl.col(MzArray.COLUMN_NAME).ext.storage().list.len() >= 3) &
    (pl.col(IntensityArray.COLUMN_NAME).ext.storage().list.sum() > 1000)
)
# shape: (2, 6)
# ┌─────────────┬─────────────────┬─────────────────────────┬───────────────────────────┬───────────────────┬──────────────────┐
# │ scan_number ┆ experiment_name ┆ mz_array                ┆ intensity_array           ┆ precursor_mz      ┆ precursor_charge │
# │ ---         ┆ ---             ┆ ---                     ┆ ---                       ┆ ---               ┆ ---              │
# │ i64         ┆ str             ┆ ext[m/z]                ┆ ext[intensity]            ┆ ext[precursor_mz] ┆ ext[charge]      │
# ╞═════════════╪═════════════════╪═════════════════════════╪═══════════════════════════╪═══════════════════╪══════════════════╡
# │ 101         ┆ Exp_A           ┆ [100.1, 200.2, 300.3]   ┆ [1000.0, 500.0, 250.0]    ┆ 200.2             ┆ 2                │
# │ 103         ┆ Exp_A           ┆ [120.0, 240.0, … 480.0] ┆ [2000.0, 1000.0, … 250.0] ┆ 300.0             ┆ 2                │
# └─────────────┴─────────────────┴─────────────────────────┴───────────────────────────┴───────────────────┴──────────────────┘
```

## Benefits of Extension Types

1. **Self-documenting data**: Column types clearly indicate what the data represents
2. **Type safety**: Helps catch errors when working with the wrong column
3. **Metadata preservation**: Type information survives serialization to Parquet
4. **Cleaner schema display**: See `ext[m/z]` instead of `list[f64]`

## Further Reading

- [Apache Arrow Extension Types](https://arrow.apache.org/docs/format/Columnar.html#extension-types)
- [Polars Extension Types PR](https://github.com/pola-rs/polars/pull/25322)
- [SpectrumDataFrame Documentation](../explanation/spectrum_data_frame.md)
