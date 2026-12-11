# Explanation: The SpectrumDataFrame

At the core of InstaNovo's data handling is the `SpectrumDataFrame`. This document provides a more detailed explanation of this class and its features.

## What is it?

The `SpectrumDataFrame` is a specialized data structure designed to provide a unified and efficient interface for working with mass spectrometry data. It acts as a wrapper around various data sources, including:

- Standard mass spectrometry files (`.mgf`, `.mzml`, `.mzxml`). An mzML or mzXML file is read by what its root element says it is, so one with the other's extension still loads, with a warning.
- Tabular data files (`.csv`, `.parquet`). A CSV holds the peak lists, `mz_array` and `intensity_array`, as lists of numbers such as `[100.5, 200.25]`, the form `write_csv` writes.
- In-memory Pandas and Polars DataFrames

By providing a single API, the `SpectrumDataFrame` simplifies the process of loading, processing, and iterating over spectral data, regardless of its original format.

## Key Features

### Glob Notation Support

The `SpectrumDataFrame` natively supports glob notation when specifying data paths. This allows you to easily reference multiple files at once using wildcard patterns. All supported file formats are automatically detected and converted to the internal SpectrumDataFrame format for training and inference.

For example, you can use glob notation to process all MGF files in a directory:

```bash
instanovo predict --data_path=./experiment/*.mgf
```

You can also specify glob patterns in your configuration files to process multiple files across different directories or with different extensions:

```yaml
# In your config file
data_path: "./experiment/**/*.mzml"
```

This flexibility makes it easy to work with large datasets organized across multiple files and directories without having to manually list each file.

### Lazy Loading and Asynchronous Prefetching

When working with large datasets, it's often not feasible to load all the data into memory at once. The `SpectrumDataFrame` addresses this with **lazy loading**. When lazy loading is enabled, the `SpectrumDataFrame` only loads the data for the files that are currently being accessed. This allows you to work with datasets that are much larger than your available RAM.

To further improve performance, the `SpectrumDataFrame` uses **asynchronous prefetching**. This means that while you are processing the data from one file, the `SpectrumDataFrame` is already loading the next file in the background. This helps to minimize I/O wait times and keep your GPU busy during training.

### Efficient Shuffling

Effective shuffling of training data is crucial for training robust models. The `SpectrumDataFrame` implements a two-fold shuffling strategy:

1. **File-level shuffling**: The order of the files to be loaded is shuffled.
2. **Within-file shuffling**: The spectra within each file are also shuffled.

This ensures that the model sees a diverse range of data in each training epoch.

### On-the-fly Filtering and Sampling

The `SpectrumDataFrame` allows you to perform filtering and sampling operations without modifying the underlying data on disk. You can apply filters to select specific spectra based on their properties (e.g., precursor charge) or sample a subset of your data for quick experiments.

```python
from instanovo.utils.data_handler import SpectrumDataFrame

# Load a dataset with lazy loading
sdf = SpectrumDataFrame.load("experiment/*.mzml", lazy=True)

# Keep only spectra with a precursor charge of 2 or less
sdf.filter_rows(lambda row: row["precursor_charge"] <= 2)

# Sample 50% of the data
sdf.sample_subset(fraction=0.5, seed=42)
```

### Interoperability

The `SpectrumDataFrame` is designed to be interoperable with other popular data science libraries. You can easily convert a `SpectrumDataFrame` to a Pandas DataFrame or a Polars LazyFrame:

```python
# Convert to a Pandas DataFrame
pandas_df = sdf.to_pandas()

# Convert to a Polars LazyFrame
polars_lazy_df = sdf.to_polars(return_lazy=True)
```

You can also write the contents of a `SpectrumDataFrame` to an `.mgf`, `.mzml` or `.mzxml` file. Each spectrum is written as an MS2 spectrum with its precursor, retention time and peaks. An annotated dataset also writes each sequence, so loading the file gives back the same annotations:

```python
sdf.write_mgf("output.mgf")
sdf.write_mzml("output.mzml")
sdf.write_mzxml("output.mzxml")
```

To check that every spectrum is well formed, call `validate_data()`. It returns `False`, and logs how many spectra fail each check, when a peak list is empty, the m/z and intensity arrays differ in length, an m/z or precursor m/z is not positive and finite, an intensity is negative or not finite, or a spectrum has no precursor charge or a negative one:

```python
if not sdf.validate_data():
    raise ValueError("Malformed spectra; see the log for which checks failed.")
```

### Converting to a Hugging Face Dataset

`to_dataset()` turns a `SpectrumDataFrame` into the Hugging Face `Dataset` that the data processors read. Its `in_memory` argument decides where that dataset lives:

- **`in_memory=False`** (the default): data read lazily from Parquet files is streamed. Data already loaded into memory is written to a temporary Arrow file and memory-mapped from there. The dataset then adds little to RAM, and later `filter` and `map` calls write their caches next to it. The directory is created under `TMPDIR` and removed when Python exits.
- **`in_memory=True`**: the whole dataset is held in RAM.

The default suits large datasets, and machines short of RAM. `instanovo predict` loads the whole input into memory, then converts it this way. For 200,000 spectra of 300 peaks each, this cut the peak memory of the conversion and the charge filter from 4.8 GB to 1.0 GB, and made the conversion itself faster. `in_memory=True` suits small datasets, or a machine without disk space for the temporary copy.

The temporary copy is about as large as the dataset, so `TMPDIR` needs room for it. On systems where `/tmp` is a RAM-backed tmpfs, which is common on Linux, a copy there uses RAM after all. Point `TMPDIR` at a disk instead:

```bash
TMPDIR=/scratch/tmp instanovo predict --data-path ./large_run.mgf --output-path predictions.csv
```

## Example usage

Converting mgf files to the native parquet format:

```python
from instanovo.utils.data_handler import SpectrumDataFrame

# Convert mgf files to native parquet:
sdf = SpectrumDataFrame.load("data.mgf", lazy=False, is_annotated=True)
sdf.save("parquet_data", partition="train", max_shard_size=1_000_000)
```

Loading the native format in shuffle mode:

```python
# Load a native parquet dataset:
sdf = SpectrumDataFrame.load("parquet_data", partition="train", shuffle=True, lazy=True, is_annotated=True)
```

Using the loaded SpectrumDataFrame in a PyTorch DataLoader:

```python
from importlib.resources import files

from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from instanovo.transformer.data import TransformerDataProcessor
from instanovo.utils.residues import ResidueSet

# The residues InstaNovo predicts; a trained model also has them, as `model.residue_set`
residues = OmegaConf.load(files("instanovo") / "configs/residues/v1.3.0.yaml")
residue_set = ResidueSet(residue_masses=dict(residues.residues))

ds = sdf.to_dataset(in_memory=True)
processor = TransformerDataProcessor(residue_set=residue_set, annotated=True)
dl = DataLoader(
    processor.process_dataset(ds),
    collate_fn=processor.collate_fn,
    shuffle=False,
    num_workers=0,
)
```

Some more examples using the SpectrumDataFrame:

```python
sdf = SpectrumDataFrame.load("experiment/*.mzml", lazy=True)

# Keep only spectra with a precursor charge of 2 or less:
sdf.filter_rows(lambda row: row["precursor_charge"] <= 2)

# Sample a subset of the data:
sdf.sample_subset(fraction=0.5, seed=42)

# Convert to pandas
df = sdf.to_pandas() # Returns a pd.DataFrame

# Convert to polars LazyFrame
lazy_df = sdf.to_polars(return_lazy=True) # Returns a pl.LazyFrame

# Save as an `.mgf` file
sdf.write_mgf("output.mgf")
```
