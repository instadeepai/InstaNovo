"""Render the peptide-overlap matrix between dataset splits.

Consumes the CSVs written by ``scripts/check_data_splits.py`` and produces two artefacts:

- a heatmap of shared-peptide counts, coloured on a log scale, for the docs
- the same counts as a CSV, so a specific overlap can be cited without reading it off the image

Off-diagonal cells that pair one dataset's ``train`` split with another's ``valid`` or ``test`` split
are leakage: a peptide the model saw in training and is then evaluated on. Cells pairing a corpus
``train`` split with an evaluation set are the same thing, and are the reason the evaluation sets are
included here rather than only the training corpus.

Overlap is computed on the normalised peptide by default -- modifications stripped, isoleucine mapped
to leucine -- because that is the form splits are assigned on. ``--raw`` compares the annotated
sequences instead, which reports less overlap than the split logic would see.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from instanovo.utils.s3 import S3FileHandler  # noqa: E402

logger = logging.getLogger(__name__)

SPLIT_ORDER = ["train", "valid", "test"]
# Sets the figure shows in the test block only. Each nine-species set holds one PRIDE project's peptides, a subset
# of LCFM's, so the sets share almost nothing with each other, and their few training and validation peptides would
# add rows that are mostly empty. The counts CSV keeps every row.
TEST_ONLY_IN_FIGURE = ("9sp_",)
# The overlap matrix is a table with this column of row labels, then one column per label.
LABEL = "label"


def load_split_tables(input_dir: str, column: str) -> dict[str, set[str]]:
    """Read every dataset CSV and index the peptide sets by ``dataset:split``.

    Args:
        input_dir: Directory holding the per-dataset CSVs.
        column: Which peptide column to read.

    Returns:
        dict[str, set[str]]: Label to peptide set, ordered by split then dataset.
    """
    tables: dict[str, set[str]] = {}
    datasets: list[str] = []

    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".csv"):
            continue
        dataset = filename[: -len(".csv")]
        df = pl.read_csv(os.path.join(input_dir, filename), infer_schema=False)
        # A dataset table always has a split column. Anything else in the directory is not one --
        # including this script's own matrix CSV, which lands here when the outputs share the input
        # directory and would otherwise be read back in as a dataset on the next run.
        if "split" not in df.columns:
            logger.debug(f"Skipping {filename}: no 'split' column, not a dataset table")
            continue
        if column not in df.columns:
            raise ValueError(f"{filename} has no '{column}' column; regenerate it with the current check_data_splits.py")
        datasets.append(dataset)
        for (split,), group in df.group_by("split"):
            tables[f"{dataset}:{split}"] = set(group[column].drop_nulls().to_list())

    # Group by split so the train/valid/test blocks read as blocks, as in the published figure.
    ordered: dict[str, set[str]] = {}
    for split in SPLIT_ORDER:
        for dataset in datasets:
            label = f"{dataset}:{split}"
            if label in tables:
                ordered[label] = tables[label]
    return ordered


def leave_out(tables: dict[str, set[str]], prefixes: list[str]) -> dict[str, set[str]]:
    """The tables without the sets whose dataset name starts with one of ``prefixes``.

    For example, ``["9spv2_"]`` drops ``9spv2_yeast:test`` and keeps ``9sp_yeast:test``. Leaving a set out here keeps it
    out of the counts CSV, the block totals and the figure alike.

    Args:
        tables: Label to peptide set.
        prefixes: Dataset-name prefixes to leave out.

    Returns:
        dict[str, set[str]]: The remaining labels, in their order.
    """
    return {label: peptides for label, peptides in tables.items() if not label.startswith(tuple(prefixes))}


def block_unions(tables: dict[str, set[str]]) -> dict[str, int]:
    """Count the distinct peptides each role covers in total.

    Not the sum of its rows: sets within a role overlap, so the union is smaller.

    Args:
        tables: Label to peptide set.

    Returns:
        dict[str, int]: Role to distinct peptide count.
    """
    merged: dict[str, set[str]] = {}
    for label, peptides in tables.items():
        merged.setdefault(label.rsplit(":", 1)[1], set()).update(peptides)
    return {role: len(peptides) for role, peptides in merged.items()}


def matrix_frame(labels: list[str], counts: np.ndarray) -> pl.DataFrame:
    """Turn labels and a square count array into the overlap table: a `label` column, then one column per label.

    Args:
        labels: The row and column labels, in order.
        counts: The counts, `counts[i, j]` for labels `i` and `j`.

    Returns:
        pl.DataFrame: The overlap table.
    """
    return pl.DataFrame({LABEL: labels, **{label: counts[:, j].astype(np.int64) for j, label in enumerate(labels)}})


def matrix_counts(matrix: pl.DataFrame) -> tuple[list[str], np.ndarray]:
    """Split the overlap table into its labels and its square count array.

    Args:
        matrix: The overlap table.

    Returns:
        tuple[list[str], np.ndarray]: The labels, and the counts in their order.
    """
    labels = matrix[LABEL].to_list()
    return labels, matrix.select(labels).to_numpy()


def reorder(matrix: pl.DataFrame, order: list[str]) -> pl.DataFrame:
    """Put the overlap table's rows and columns in `order`.

    Args:
        matrix: The overlap table.
        order: Every label, in the new order.

    Returns:
        pl.DataFrame: The same counts, rows and columns in `order`.
    """
    labels, counts = matrix_counts(matrix)
    index = [labels.index(label) for label in order]
    return matrix_frame(order, counts[np.ix_(index, index)])


def read_matrix(path: str) -> pl.DataFrame:
    """Read an overlap table written by `write_matrix`, whose label column has an empty header.

    Args:
        path: The CSV.

    Returns:
        pl.DataFrame: The overlap table.
    """
    matrix = pl.read_csv(path)
    return matrix.rename({matrix.columns[0]: LABEL})


def write_matrix(matrix: pl.DataFrame, path: str) -> None:
    """Write the overlap table, the label column with an empty header so the CSV reads as a labelled matrix.

    Args:
        matrix: The overlap table.
        path: Where to write the CSV.
    """
    # polars quotes an empty header, so the header line is written here.
    with open(path, "w") as f:
        f.write(",".join(["", *matrix[LABEL].to_list()]) + "\n")
        matrix.write_csv(f, include_header=False)


def overlap_matrix(tables: dict[str, set[str]]) -> pl.DataFrame:
    """Count shared peptides for every pair of labels.

    Args:
        tables: Label to peptide set.

    Returns:
        pl.DataFrame: The overlap table, intersection sizes, diagonal = set size.
    """
    labels = list(tables)
    counts: np.ndarray = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for i, label in enumerate(labels):
        counts[i, i] = len(tables[label])
    for (i, left), (j, right) in itertools.combinations(enumerate(labels), 2):
        counts[i, j] = counts[j, i] = len(tables[left] & tables[right])
    return matrix_frame(labels, counts)


def interior_gaps(filled: np.ndarray) -> int:
    """Count the empty cells that sit between two filled cells of the same row.

    Args:
        filled: Square boolean array, whether each pair of sets shares a peptide.

    Returns:
        int: The number of such empty cells, over all rows.
    """
    gaps = 0
    for row in filled:
        columns = np.flatnonzero(row)
        if len(columns):
            gaps += int((~row[columns[0] : columns[-1] + 1]).sum())
    return gaps


def fewer_gaps(chain: list[int], filled: np.ndarray) -> list[int]:
    """Move single sets to another position for as long as a move removes interior empty cells.

    Args:
        chain: The starting order, indices into ``filled``.
        filled: Square boolean array, whether each pair of sets shares a peptide.

    Returns:
        list[int]: An order no single move improves on.
    """
    order = list(chain)
    best = interior_gaps(filled[np.ix_(order, order)])
    improved = True
    while improved:
        improved = False
        for source, target in itertools.permutations(range(len(order)), 2):
            candidate = order.copy()
            candidate.insert(target, candidate.pop(source))
            gaps = interior_gaps(filled[np.ix_(candidate, candidate)])
            if gaps < best:
                order, best, improved = candidate, gaps, True
    return order


def order_within_blocks(matrix: pl.DataFrame) -> list[str]:
    """Order rows so similar sets sit next to each other and empty cells collect at the edges, keeping the role blocks contiguous.

    Alphabetical order scatters the filled cells: human-derived sets end up separated by bacteria and
    plants, which reads as noise rather than structure. Within each role block the rows are first chained
    greedily by Jaccard similarity -- start from the most similar-to-everything set, then repeatedly append
    whichever unplaced set most resembles the one just placed. Then single sets move for as long as a move
    lowers the number of empty cells lying between filled cells of a row, so the sets that share peptides
    with few others end up at the edges of the block and the empty cells in its corners. A set that shares
    nothing with the rest of its block goes last, outside every other row's filled span.

    Jaccard rather than raw counts, because raw counts are dominated by set size: a large set overlaps
    everything a little, which would order the block by size and hide the relationships.

    Args:
        matrix: Symmetric intersection counts, diagonal = set size.

    Returns:
        list[str]: Labels in the new order.
    """
    labels, all_counts = matrix_counts(matrix)
    ordered: list[str] = []
    for role in SPLIT_ORDER:
        block = [label for label in labels if label.rsplit(":", 1)[1] == role]
        if len(block) < 3:
            ordered.extend(block)
            continue

        index = [labels.index(label) for label in block]
        counts = all_counts[np.ix_(index, index)].astype(float)
        sizes = np.diag(counts)
        union = sizes[:, None] + sizes[None, :] - counts
        with np.errstate(divide="ignore", invalid="ignore"):
            jaccard = np.where(union > 0, counts / union, 0.0)
        np.fill_diagonal(jaccard, 0.0)

        filled = counts > 0
        isolated = [i for i in range(len(block)) if filled[i].sum() <= 1]
        remaining = set(range(len(block))) - set(isolated)
        chain: list[int] = []
        if remaining:
            current = max(remaining, key=lambda i: jaccard[i].sum())
            chain.append(current)
            remaining.remove(current)
        while remaining:
            nxt = max(remaining, key=lambda j: (jaccard[chain[-1], j], sizes[j]))
            chain.append(nxt)
            remaining.remove(nxt)
        ordered.extend(block[i] for i in [*fewer_gaps(chain, filled), *isolated])

    return ordered


def figure_rows(matrix: pl.DataFrame) -> pl.DataFrame:
    """The overlap table without the training and validation rows of the sets in `TEST_ONLY_IN_FIGURE`.

    Args:
        matrix: Intersection counts.

    Returns:
        pl.DataFrame: The counts of the rows the figure shows, in their order.
    """
    labels, _ = matrix_counts(matrix)
    shown = [label for label in labels if not (label.startswith(TEST_ONLY_IN_FIGURE) and label.rsplit(":", 1)[1] != "test")]
    return reorder(matrix, shown)


def plot_overlap(matrix: pl.DataFrame, output_path: str, title: str, unions: dict[str, int] | None = None) -> None:
    """Draw the overlap heatmap.

    Args:
        matrix: Intersection counts.
        output_path: Where to write the PNG.
        title: Plot title.
        unions: Distinct peptides per role, shown in the block label. The training
            block has a row for its union because the shuffled corpus is a real file, validation and test
            have no such artifact, so their totals are given here rather than invented as rows.
    """
    labels, int_counts = matrix_counts(matrix)
    counts: np.ndarray = int_counts.astype(float)

    # Empty cells are left blank rather than dark: zero overlap is the expected case and shading it
    # would draw the eye to the wrong places.
    with np.errstate(divide="ignore"):
        shaded = np.where(counts > 0, np.log10(np.where(counts > 0, counts, 1)), np.nan)

    size = max(6.0, 0.62 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 2.0, size))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    mesh = ax.imshow(shaded, cmap=cmap, interpolation="nearest")

    # Rule off the role blocks. The whole point of the figure is that train, validation and test do not
    # bleed into each other, so the boundaries between them should be visible rather than inferred from
    # reading labels.
    roles = [label.rsplit(":", 1)[1] for label in labels]
    boundaries = [i for i in range(1, len(roles)) if roles[i] != roles[i - 1]]
    for edge in boundaries:
        ax.axhline(edge - 0.5, color="crimson", linewidth=1.2)
        ax.axvline(edge - 0.5, color="crimson", linewidth=1.2)

    # Name each block down the left edge, with its union size. Without this the roles have to be read off
    # the row-label suffixes, and the count answers "how many distinct peptides does this whole role cover"
    # -- which is not the sum of the rows, since sets inside a block overlap.
    edges = [0, *boundaries, len(roles)]
    for lo, hi in zip(edges, edges[1:], strict=False):
        role = roles[lo]
        label = role.upper()
        if unions and role in unions:
            label += f"\n{unions[role]:,} distinct"
        ax.text(
            -0.085,
            (lo + hi - 1) / 2,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="crimson",
            linespacing=1.4,
        )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(title)

    # Every cell shows its count: on the log colour scale 1 and 8 shared peptides look alike, and the small
    # overlaps are the ones worth reading. The figure grows 0.62 inches per row, so a cell stays wide
    # enough for a seven-digit count however many sets there are.
    midpoint = np.nanmean(shaded) if np.isfinite(shaded).any() else 0.0
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = counts[row, col]
            if value <= 0:
                continue
            ax.text(
                col,
                row,
                f"{int(value):,d}",
                ha="center",
                va="center",
                fontsize=6.5 if len(labels) <= 24 else 5.5,
                color="black" if shaded[row, col] > midpoint else "white",
            )

    fig.colorbar(mesh, ax=ax, label="log10(|intersection|)", fraction=0.046, pad=0.04)
    fig.tight_layout()
    # bbox_inches="tight" so the block labels, which sit outside the axes, are not cropped off the canvas.
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Wrote {output_path}")


def report_leakage(matrix: pl.DataFrame) -> list[str]:
    """List every train-versus-held-out overlap, largest first.

    Args:
        matrix: Intersection counts.

    Returns:
        list[str]: Human-readable findings.
    """
    labels, counts = matrix_counts(matrix)
    findings: list[tuple[int, str]] = []
    for i, train_label in enumerate(labels):
        if not train_label.endswith(":train"):
            continue
        train_dataset = train_label.rsplit(":", 1)[0]
        for j, other in enumerate(labels):
            dataset, split = other.rsplit(":", 1)
            if split == "train" or dataset == train_dataset:
                continue
            shared = int(counts[i, j])
            if shared > 0:
                findings.append((shared, f"{shared:,d} peptides shared between {train_label} and {other}"))
    return [line for _, line in sorted(findings, reverse=True)]


def main() -> None:
    """Build the overlap matrix and plot it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-matrix",
        default=None,
        help="Re-plot from a counts CSV this script wrote earlier, instead of from the peptide tables. "
        "Lets the ordering or styling change without re-downloading the tables, which are far larger.",
    )
    parser.add_argument(
        "--input-dir",
        help="Directory of per-dataset CSVs from check_data_splits.py, or an s3:// prefix to download.",
    )
    parser.add_argument(
        "--output",
        default="docs/assets/dataset_split_peptide_overlap_v1.3.0.png",
        help="Where to write the heatmap.",
    )
    parser.add_argument(
        "--matrix-output",
        default=None,
        help="Where to write the counts as CSV. Defaults to the heatmap path with a .csv suffix.",
    )
    parser.add_argument(
        "--order",
        choices=("similarity", "name"),
        default="similarity",
        help="similarity: chain related sets together inside each role block. name: alphabetical.",
    )
    parser.add_argument(
        "--leave-out",
        action="append",
        default=[],
        metavar="PREFIX",
        help="Leave out the sets whose dataset name starts with PREFIX, for example 9spv2_. Repeatable.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Compare annotated sequences instead of normalised peptides. Reports less overlap.",
    )
    args = parser.parse_args()

    if args.from_matrix and args.leave_out:
        raise SystemExit("--leave-out needs --input-dir: the block totals come from the peptide tables")
    if args.from_matrix:
        matrix = figure_rows(read_matrix(args.from_matrix))
        if args.order == "similarity":
            order = order_within_blocks(matrix)
            matrix = reorder(matrix, order)
        sidecar = pathlib.Path(f"{os.path.splitext(args.from_matrix)[0]}_unions.json")
        unions = json.loads(sidecar.read_text()) if sidecar.exists() else None
        if unions is None:
            logger.warning(f"no {sidecar.name} beside the matrix, so the block labels omit their union sizes")
        suffix = "annotated sequences" if args.raw else "normalised peptides"
        plot_overlap(matrix, args.output, f"Peptide overlap between dataset splits ({suffix})", unions)
        for line in report_leakage(matrix):
            logger.warning(f"  {line}")
        return

    if not args.input_dir:
        raise SystemExit("pass --input-dir, or --from-matrix to re-plot an existing counts CSV")

    input_dir = args.input_dir
    if input_dir.startswith("s3://"):
        s3 = S3FileHandler()
        local_dir = "data_splits"
        os.makedirs(local_dir, exist_ok=True)
        for remote in s3.listdir(input_dir):
            if not remote.endswith(".csv"):
                continue
            # listdir returns "bucket/key" while download requires an s3:// URI and returns silently
            # without one, so re-prefixing here is what makes the download actually happen.
            uri = remote if remote.startswith("s3://") else f"s3://{remote}"
            s3.download(uri, os.path.join(local_dir, os.path.basename(remote)))
        input_dir = local_dir

    column = "peptide" if args.raw else "peptide_normalised"
    tables = leave_out(load_split_tables(input_dir, column), args.leave_out)
    if not tables:
        raise SystemExit(f"No CSVs found in {input_dir}")
    logger.info(f"Loaded {len(tables)} dataset splits, comparing on '{column}'")

    matrix = overlap_matrix(tables)
    if args.order == "similarity":
        order = order_within_blocks(matrix)
        matrix = reorder(matrix, order)

    matrix_output = args.matrix_output or f"{os.path.splitext(args.output)[0]}.csv"
    write_matrix(matrix, matrix_output)
    logger.info(f"Wrote {matrix_output}")

    unions = block_unions(tables)
    sidecar = pathlib.Path(f"{os.path.splitext(matrix_output)[0]}_unions.json")
    sidecar.write_text(json.dumps(unions, indent=2, sort_keys=True))
    logger.info(f"Wrote {sidecar}")
    for role, size in sorted(unions.items()):
        logger.info(f"  {role}: {size:,d} distinct peptides across the whole block")

    suffix = "annotated sequences" if args.raw else "normalised peptides"
    shown = figure_rows(matrix)
    if args.order == "similarity":
        shown = reorder(shown, order_within_blocks(shown))
    plot_overlap(shown, args.output, f"Peptide overlap between dataset splits ({suffix})", unions)

    findings = report_leakage(matrix)
    if findings:
        logger.warning(f"{len(findings)} train-versus-held-out overlap(s) found:")
        for line in findings:
            logger.warning(f"  {line}")
    else:
        logger.info("No train split shares a peptide with another dataset's valid or test split.")


if __name__ == "__main__":
    main()
