"""Write ProteoBench's nine-species ground truth as one Parquet file per species, with a ``sequence`` column.

Usage:
    python scripts/splitting/proteobench_ground_truth_to_parquet.py <ground_truth.csv.gz or URL> <output_dir>
"""

import logging
import sys
import urllib.request
from pathlib import Path

import polars as pl

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

source, output = sys.argv[1], Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
if source.startswith(("http://", "https://")):
    local = output / "ground_truth.csv.gz"
    urllib.request.urlretrieve(source, local)
    logger.info(f"Downloaded {source} ({local.stat().st_size / 1e6:.0f} MB)")
    source = str(local)
truth = pl.read_csv(source, columns=["peptidoform", "collection"])
truth = truth.with_columns(pl.col("peptidoform").str.replace(r"/\d+$", "").alias("sequence"))
for (species,), group in truth.group_by("collection"):
    group.select("sequence").write_parquet(output / f"{species}.parquet")
    logger.info(f"{species}: {group.height:,d} spectra")
