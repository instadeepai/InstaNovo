r"""Run a corpus build: its steps in order, from pinned inputs, with a record of what ran.

A build is a YAML config (``v1.3.0.yaml`` is the v1.3.0 retrain's) with three parts:

- ``roots``: named locations the caller binds on the command line (``--root corpus=/data/v1.3.0``). The config
  names no bucket or mount, so the same config runs on any machine that holds the inputs. The root ``repo`` is
  always this repository.
- ``inputs``: each a file (``path``) or a set of Parquet files (``glob``) under a root, with its pin. A file is pinned
  by its SHA-256. A set of Parquet files is pinned by the number of files and rows and a SHA-256 over each file's
  name, row count and size, read from the Parquet footers: hashing every byte of a corpus of hundreds of gigabytes
  takes longer than the build.
- ``steps``: each a Python module run as ``python -m <module> <args>``. ``args`` may hold ``${inputs.NAME}`` (the
  input's location: a file, or the glob of a set), ``${steps.NAME}`` (an earlier step's output directory),
  ``${output}`` (this step's output directory, ``<run-dir>/<step>``) and ``${spec}``. A step's ``spec`` mapping
  (the same placeholders allowed) is written to ``<run-dir>/<step>/spec.yaml``, which ``${spec}`` names.
  ``outputs`` lists the files the step must write, relative to its output directory. An output with a ``*`` is a
  glob that must match at least one file.

An input that doesn't match its pin stops the run before any step, unless ``--allow-changed-inputs``, an input
without a pin is fingerprinted and reported, so its pin can be added (``--print-pins`` prints them all). With
``--require-pins``, an input without a pin stops the run too.

A step is skipped when ``<run-dir>/<step>/_step.json`` records the same fingerprint and its outputs are the files it
recorded, with the same size and, for Parquet, the same row count. The fingerprint covers the source of the step's
module and of every module of this repository it imports, following the imports, the shared code, its resolved
arguments and spec, and the fingerprints of its inputs and of the steps it reads. ``--force STEP`` reruns it.

After each step, ``<run-dir>/pipeline_run.json`` records the code commit, the config and its SHA-256, the roots, every
input's fingerprint and, per step, its command, duration, and outputs with their SHA-256, size and rows.

Example:
    uv run python -m scripts.data_pipeline.run scripts/data_pipeline/v1.3.0.yaml \
        --root corpus=/data/v1.3.0/train --root flags=/data/v1.3.0/flags --run-dir /data/v1.3.0/build
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("data_pipeline")

REPO = Path(__file__).resolve().parents[2]
SHARED_CODE = [Path(__file__), Path(__file__).with_name("storage.py")]
PLACEHOLDER = re.compile(r"\$\{([a-z_]+)(?:\.([A-Za-z0-9_.-]+))?\}")


class PipelineError(RuntimeError):
    """The config, an input or a step is not what the build expects."""


def digest(value: Any) -> str:
    """SHA-256 of a JSON-serialisable value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def code_commit() -> dict[str, Any]:
    """The commit the code was run from, and whether the pipeline or package code differs from it."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "scripts/data_pipeline", "instanovo"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        # Without git history (a container image, say), the runner names the commit.
        commit = os.environ.get("PIPELINE_CODE_COMMIT") or os.environ.get("VCS_SHA") or "unknown"
        return {"commit": commit, "dirty": None}


def resolve_location(roots: dict[str, str], root: str, relative: str) -> str:
    """The location of ``relative`` under the bound root ``root``."""
    if root not in roots:
        raise PipelineError(f"root {root!r} is not bound; pass --root {root}=LOCATION")
    return storage.join(roots[root], relative)


def fingerprint_input(name: str, spec: dict[str, Any], roots: dict[str, str]) -> dict[str, Any]:
    """Locate an input and fingerprint it as its pin describes."""
    if "glob" in spec:
        pattern = resolve_location(roots, spec["root"], spec["glob"])
        files = storage.glob(pattern)
        if not files:
            raise PipelineError(f"input {name}: no files match {pattern}")
        base = roots[spec["root"]].rstrip("/") + "/"
        entries = []
        for file in files:
            relative = file[len(base) :] if file.startswith(base) else storage.file_name(file)
            entries.append(f"{relative}\t{storage.parquet_rows(file)}\t{storage.size(file)}")
        rows = sum(int(e.split("\t")[1]) for e in entries)
        listing = "\n".join(entries) + "\n"
        return {"location": pattern, "files": len(files), "rows": rows, "sha256": hashlib.sha256(listing.encode()).hexdigest()}
    location = resolve_location(roots, spec["root"], spec["path"])
    if not storage.exists(location):
        raise PipelineError(f"input {name}: {location} does not exist")
    return {"location": location, "size": storage.size(location), "sha256": storage.sha256(location)}


def check_pin(name: str, spec: dict[str, Any], found: dict[str, Any]) -> list[str]:
    """The differences between an input's pin and its fingerprint."""
    pin = spec.get("pin") or {}
    if "glob" not in spec and spec.get("sha256"):
        pin = {"sha256": spec["sha256"]}
    return [f"input {name}: {key} is {found.get(key)}, pinned {value}" for key, value in pin.items() if value is not None and found.get(key) != value]


def substitute(value: Any, context: dict[str, dict[str, str]]) -> Any:
    """Replace the ``${...}`` placeholders in strings, lists and mappings."""
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            group, key = match.group(1), match.group(2)
            if key is None:
                if group not in context["self"]:
                    raise PipelineError(f"unknown placeholder ${{{group}}}")
                return context["self"][group]
            if group not in context or key not in context[group]:
                raise PipelineError(f"unknown placeholder ${{{group}.{key}}}")
            return context[group][key]

        return PLACEHOLDER.sub(replace, value)
    if isinstance(value, list):
        return [substitute(v, context) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, context) for k, v in value.items()}
    return value


def references(value: Any, group: str) -> set[str]:
    """The names a value refers to as ``${group.NAME}``."""
    text = json.dumps(value)
    return {m.group(2) for m in PLACEHOLDER.finditer(text) if m.group(1) == group and m.group(2)}


def module_source(module: str) -> Path:
    """The source file of a step module of this repository."""
    path = REPO.joinpath(*module.split(".")).with_suffix(".py")
    if not path.is_file():
        raise PipelineError(f"step module {module} has no source at {path}")
    return path


def module_file(name: str) -> Path | None:
    """The source file of a module of this repository, None for a module from elsewhere."""
    base = REPO.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def imported_modules(path: Path) -> set[str]:
    """The modules a source file imports by name, and ``package.name`` for each ``from package import name``."""
    package = ".".join(path.relative_to(REPO).with_suffix("").parts[:-1])
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")[: len(package.split(".")) - node.level + 1] if node.level else []
            base = ".".join([*parts, node.module] if node.module else parts)
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def code_files(module: str) -> list[Path]:
    """The step module's source and the sources of the modules of this repository it imports, directly or not."""
    start = module_source(module)
    seen: set[Path] = set()
    pending = [start]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        pending.extend(f for f in map(module_file, imported_modules(path)) if f is not None and f not in seen)
    return sorted(seen)


def output_files(output: str, declared: list[str]) -> tuple[list[str], list[str]]:
    """The files of a step's declared outputs, globs expanded, and the declared outputs that match no file."""
    files, missing = [], []
    for name in declared:
        location = storage.join(output, name)
        found = storage.glob(location) if "*" in name else ([location] if storage.exists(location) else [])
        files += found
        if not found:
            missing.append(location)
    return files, missing


def unchanged(recorded: list[dict[str, Any]], files: list[str]) -> bool:
    """Whether the files are the recorded outputs, with their recorded size and row count."""
    by_location = {o["location"]: o for o in recorded}
    if sorted(by_location) != sorted(files):
        return False
    for location in files:
        entry = by_location[location]
        if storage.size(location) != entry.get("size"):
            return False
        if location.endswith(".parquet") and storage.parquet_rows(location) != entry.get("rows"):
            return False
    return True


def describe_output(location: str) -> dict[str, Any]:
    """SHA-256, size and, for Parquet, row count of an output file."""
    info: dict[str, Any] = {"location": location, "size": storage.size(location), "sha256": storage.sha256(location)}
    if location.endswith(".parquet"):
        info["rows"] = storage.parquet_rows(location)
    return info


def parse_roots(pairs: list[str]) -> dict[str, str]:
    """``NAME=LOCATION`` pairs as a mapping, with ``repo`` bound to this repository."""
    roots = {"repo": str(REPO)}
    for pair in pairs:
        name, sep, location = pair.partition("=")
        if not sep or not name or not location:
            raise PipelineError(f"--root takes NAME=LOCATION, got {pair!r}")
        roots[name] = location
    return roots


def run(argv: list[str] | None = None) -> dict[str, Any]:
    """Run the build and return its run record."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="the build's YAML config")
    parser.add_argument("--root", action="append", default=[], help="NAME=LOCATION, one per root the config names")
    parser.add_argument("--run-dir", required=True, help="directory or URL prefix for the step outputs and the run record")
    parser.add_argument("--only", nargs="*", default=[], help="run only these steps (their inputs must exist)")
    parser.add_argument("--force", nargs="*", default=[], help="rerun these steps even if their outputs are current")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, run nothing")
    parser.add_argument("--allow-changed-inputs", action="store_true", help="run even if inputs don't match their pins")
    parser.add_argument("--print-pins", action="store_true", help="print every input's fingerprint as YAML pins and stop")
    parser.add_argument("--require-pins", action="store_true", help="stop when an input the run reads has no pin")
    args = parser.parse_args(argv)

    config_text = storage.read_text(args.config)
    config = yaml.safe_load(config_text)
    roots = parse_roots(args.root)
    unbound = sorted(set(config.get("roots", {})) - set(roots))
    if unbound:
        raise PipelineError(f"bind every root with --root: missing {unbound}")
    run_dir = args.run_dir.rstrip("/")
    step_names = [s["name"] for s in config["steps"]]
    unknown_steps = sorted(set(args.only + args.force) - set(step_names))
    if unknown_steps:
        raise PipelineError(f"unknown steps {unknown_steps}; the config has {step_names}")

    selected_steps = [s for s in config["steps"] if not args.only or s["name"] in args.only]
    needed = set().union(*(references([s.get("spec"), s.get("args")], "inputs") for s in selected_steps))
    if args.print_pins:
        needed = set(config.get("inputs", {}))
    undeclared = sorted(needed - set(config.get("inputs", {})))
    if undeclared:
        raise PipelineError(f"steps read undeclared inputs {undeclared}")
    inputs: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    unpinned: list[str] = []
    for name, spec in config.get("inputs", {}).items():
        if name not in needed:
            continue
        inputs[name] = fingerprint_input(name, spec, roots)
        problems += check_pin(name, spec, inputs[name])
        pinned = spec.get("pin") if "glob" in spec else spec.get("sha256")
        if not pinned:
            logger.warning(f"input {name} has no pin; found {inputs[name]}")
            unpinned.append(name)
    if args.print_pins:
        pins = {n: ({"pin": {k: v for k, v in f.items() if k != "location"}} if "files" in f else {"sha256": f["sha256"]}) for n, f in inputs.items()}
        sys.stdout.write(yaml.safe_dump(pins, sort_keys=False))
        return {"inputs": inputs}
    if args.require_pins and unpinned:
        raise PipelineError(f"inputs without a pin: {unpinned}")
    if problems:
        message = "inputs differ from their pins:\n  " + "\n  ".join(problems)
        if not args.allow_changed_inputs:
            raise PipelineError(message)
        logger.warning(message)

    record: dict[str, Any] = {
        "pipeline": config.get("name", Path(args.config).stem),
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_commit(),
        "config": {"location": args.config, "sha256": hashlib.sha256(config_text.encode()).hexdigest(), "content": config},
        "roots": roots,
        "run_dir": run_dir,
        "inputs": inputs,
        "input_problems": problems,
        "steps": [],
    }
    shared = [hashlib.sha256(p.read_bytes()).hexdigest() for p in SHARED_CODE]
    step_outputs = {name: storage.join(run_dir, name) for name in step_names}
    step_fingerprints: dict[str, str] = {}
    for step in config["steps"]:
        name = step["name"]
        output = step_outputs[name]
        marker = storage.join(output, "_step.json")
        if args.only and name not in args.only:
            # A later step that reads this one depends on what it last wrote.
            previous = json.loads(storage.read_text(marker)) if storage.exists(marker) else {}
            step_fingerprints[name] = previous.get("fingerprint", "")
            logger.info(f"{name}: not selected")
            record["steps"].append({"name": name, "status": "not selected", "fingerprint": step_fingerprints[name] or None})
            continue
        context = {"inputs": {n: f["location"] for n, f in inputs.items()}, "steps": step_outputs, "self": {"output": output}}
        spec_location = storage.join(output, "spec.yaml")
        context["self"]["spec"] = spec_location
        spec = substitute(step.get("spec"), context) if step.get("spec") is not None else None
        step_args = [str(a) for a in substitute(step.get("args", []), context)]
        used_inputs = references([step.get("spec"), step.get("args")], "inputs")
        used_steps = references([step.get("spec"), step.get("args")], "steps")
        later = [s for s in used_steps if step_names.index(s) >= step_names.index(name)]
        if later:
            raise PipelineError(f"step {name} reads steps that don't run before it: {later}")
        fingerprint = digest(
            {
                "code": {str(f.relative_to(REPO)): hashlib.sha256(f.read_bytes()).hexdigest() for f in code_files(step["module"])},
                "shared": shared,
                "args": step_args,
                "spec": spec,
                "inputs": {n: inputs[n]["sha256"] for n in sorted(used_inputs)},
                "steps": {n: step_fingerprints.get(n) for n in sorted(used_steps)},
            }
        )
        step_fingerprints[name] = fingerprint
        marker_entry = json.loads(storage.read_text(marker)) if storage.exists(marker) else {}
        files, missing = output_files(output, step.get("outputs", []))
        current = marker_entry.get("fingerprint") == fingerprint and not missing and unchanged(marker_entry.get("outputs", []), files)
        if current and name not in args.force:
            logger.info(f"{name}: current, skipped")
            record["steps"].append({**marker_entry, "status": "current"})
            continue
        command = [sys.executable, "-m", step["module"], *step_args]
        logger.info(f"{name}: {'would run' if args.dry_run else 'running'} {' '.join(command[1:])}")
        if args.dry_run:
            record["steps"].append({"name": name, "status": "would run", "fingerprint": fingerprint, "command": command[1:]})
            continue
        if spec is not None:
            storage.write_text(yaml.safe_dump(spec, sort_keys=False), spec_location)
        start = time.monotonic()
        result = subprocess.run(command, cwd=REPO, check=False)
        seconds = round(time.monotonic() - start, 1)
        if result.returncode != 0:
            record["steps"].append({"name": name, "status": f"failed (exit {result.returncode})", "command": command[1:], "seconds": seconds})
            storage.write_json(record, storage.join(run_dir, "pipeline_run.json"))
            raise PipelineError(f"step {name} failed with exit code {result.returncode}")
        files, missing = output_files(output, step.get("outputs", []))
        if missing:
            raise PipelineError(f"step {name} did not write {missing}")
        entry = {
            "name": name,
            "status": "ran",
            "fingerprint": fingerprint,
            "command": command[1:],
            "seconds": seconds,
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "outputs": [describe_output(o) for o in files],
        }
        storage.write_json(entry, marker)
        record["steps"].append(entry)
        storage.write_json(record, storage.join(run_dir, "pipeline_run.json"))
    record["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    if not args.dry_run:
        storage.write_json(record, storage.join(run_dir, "pipeline_run.json"))
    return record


def main() -> None:
    """Command-line entry point."""
    try:
        run()
    except PipelineError as error:
        logger.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
