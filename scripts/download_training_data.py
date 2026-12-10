"""Download a release's data from the Hugging Face dataset ``InstaDeepAI/InstaNovo-data``, after checking there is room.

Pass ``--commit`` with the commit the release was published at. The download then reads that commit, whatever the tag
points to now, and warns if the tag has moved.

``--include`` picks the files, as patterns of repository paths. The default, ``train/*`` and ``validation/*``, is what
``dataset=v1.3.0_public`` reads, about 260 GB for v1.3.0. The space needed is worked out first. Files already present at
their full size are skipped and don't count towards it. The script stops before downloading anything when the free
space on the target disk, less ``--reserve-gb``, is smaller than that.

    uv run python -m scripts.download_training_data --local-dir data/instanovo_v1.3.0
"""

from __future__ import annotations

import argparse
import shutil
import sys
from fnmatch import fnmatch
from pathlib import Path

REPO = "InstaDeepAI/InstaNovo-data"
INCLUDE = ("train/*", "validation/*")


def remote_files(repo: str, revision: str, include: list[str]) -> dict[str, int]:
    """Map each file at ``revision`` that one of the ``include`` patterns matches to its size in bytes."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    tree = HfApi().list_repo_tree(repo, recursive=True, revision=revision, repo_type="dataset")
    return select({item.path: item.size for item in tree if isinstance(item, RepoFile)}, include)


def select(files: dict[str, int], include: list[str]) -> dict[str, int]:
    """The files that one of the ``include`` patterns matches."""
    return {path: size for path, size in files.items() if any(fnmatch(path, pattern) for pattern in include)}


def bytes_needed(files: dict[str, int], local_dir: Path) -> int:
    """Bytes still to download: files that are missing locally, or not yet at their full size."""
    return sum(size for path, size in files.items() if not ((local_dir / path).is_file() and (local_dir / path).stat().st_size == size))


def free_bytes(local_dir: Path) -> int:
    """Free space on the disk that holds ``local_dir``, or its nearest existing parent."""
    probe = local_dir
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_space(needed: int, free: int, reserve: int) -> str | None:
    """A message saying why the download can't fit, or None when it can."""
    if needed + reserve <= free:
        return None
    return (
        f"Not enough disk space: the download needs {needed / 1e9:,.1f} GB and {reserve / 1e9:,.0f} GB is kept free, "
        f"but only {free / 1e9:,.1f} GB is available. Free up space or choose another --local-dir (INSTANOVO_DATA_DIR)."
    )


def main() -> int:
    """Check the space, then download the files ``--include`` picks."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--revision", default="instanovo-v1.3.0", help="tag the release was published under")
    parser.add_argument("--commit", help="commit the release was published at, pins the download whatever the tag points to")
    parser.add_argument("--include", nargs="+", default=list(INCLUDE), help="patterns of the repository paths to download")
    parser.add_argument("--local-dir", type=Path, default=Path("data") / "instanovo_v1.3.0")
    parser.add_argument("--reserve-gb", type=float, default=20.0, help="free space to leave on the disk")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    tagged = HfApi().dataset_info(args.repo, revision=args.revision).sha
    if args.commit and tagged != args.commit:
        print(f"Warning: {args.revision} now points at {tagged}, downloading the pinned commit {args.commit}.", file=sys.stderr)  # noqa: T201
    revision = args.commit or str(tagged)
    files = remote_files(args.repo, revision, args.include)
    if not files:
        print(f"No files in {args.repo} at {revision} match {args.include}.", file=sys.stderr)  # noqa: T201
        return 1

    total = sum(files.values())
    needed = bytes_needed(files, args.local_dir)
    free = free_bytes(args.local_dir)
    print(  # noqa: T201
        f"{len(files)} files, {total / 1e9:,.1f} GB in total. {needed / 1e9:,.1f} GB still needed in {args.local_dir} ({free / 1e9:,.1f} GB free)."
    )
    problem = check_space(needed, free, int(args.reserve_gb * 1e9))
    if problem:
        print(problem, file=sys.stderr)  # noqa: T201
        return 1
    if needed == 0:
        return 0

    from huggingface_hub import snapshot_download

    snapshot_download(args.repo, repo_type="dataset", revision=revision, allow_patterns=list(files), local_dir=args.local_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
