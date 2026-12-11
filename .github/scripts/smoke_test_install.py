"""Check an installed InstaNovo distribution, not the source tree.

Unit tests import from the working copy, so they pass whatever the wheel contains. The
failure this is here to catch: a wheel that shipped no Hydra config groups, so every CLI
entry point raised before doing anything, and the tests were green throughout.

Run it against a wheel installed in a clean environment, from a directory that is not the
repository root, so `import instanovo` resolves to the installed package:

    python .github/scripts/smoke_test_install.py

It exits non-zero on the first failure and prints what it checked.
"""

from __future__ import annotations

import importlib.resources
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

#: Files `pyproject.toml` lists under `package-data`, which a wheel silently drops if the
#: packaging configuration regresses.
PACKAGE_DATA = ("models.json", "py.typed")


def _fail(message: str) -> NoReturn:
    print(f"FAIL  {message}")
    sys.exit(1)


def _ok(message: str) -> None:
    print(f"ok    {message}")


def check_import_is_installed() -> Path:
    """The package under test must be the installed one, not a source checkout."""
    import instanovo

    location = Path(instanovo.__file__).resolve().parent
    if (location.parent / "pyproject.toml").exists():
        _fail(f"imported the source tree at {location}, not an installed distribution")
    _ok(f"imported installed instanovo {instanovo.__version__} from {location}")
    return location


def check_entry_point() -> None:
    """The console script is wired and runs."""
    for args in (["version"], ["--help"]):
        result = subprocess.run(["instanovo", *args], capture_output=True, text=True)
        if result.returncode != 0:
            _fail(f"`instanovo {' '.join(args)}` exited {result.returncode}\n{result.stderr}")
    _ok("`instanovo version` and `instanovo --help` run")


def check_every_command_help() -> None:
    """Every command and group the CLI registers answers --help.

    The commands are read from the Typer app rather than listed here, so a new subcommand
    is covered without this script being updated.
    """
    import typer

    from instanovo.cli import combined_cli

    command = typer.main.get_command(combined_cli)
    paths: list[list[str]] = []

    # Duck-typed rather than isinstance: Typer vendors its own copy of click, so a
    # TyperGroup is not an instance of the click.Group that `import click` gives us.
    def walk(node: object, prefix: list[str]) -> None:
        children = getattr(node, "commands", None)
        if children:
            for name, child in children.items():
                walk(child, [*prefix, name])
        elif prefix:
            paths.append(prefix)

    walk(command, [])
    if not paths:
        _fail("the CLI registered no commands")
    for path in paths:
        result = subprocess.run(["instanovo", *path, "--help"], capture_output=True, text=True)
        if result.returncode != 0:
            _fail(f"`instanovo {' '.join(path)} --help` exited {result.returncode}\n{result.stderr}")
    _ok(f"--help works for {len(paths)} commands: {', '.join(' '.join(p) for p in sorted(paths, key=len))}")


def check_package_data(location: Path) -> None:
    """The non-Python files the package declares are actually in the distribution."""
    root = importlib.resources.files("instanovo")
    for name in PACKAGE_DATA:
        resource = root / name
        if not resource.is_file():
            _fail(f"{name} is missing from the installed package")
        resource.read_bytes()
    _ok(f"package data present: {', '.join(PACKAGE_DATA)}")


def check_configs_compose(location: Path) -> None:
    """Every entry config composes from the installed package.

    A wheel can carry `instanovo/configs/instanovo.yaml` and none of the groups it
    selects, and nothing notices until a user runs the CLI.
    """
    from hydra import compose, initialize_config_dir

    configs = location / "configs"
    if not configs.is_dir():
        _fail("the installed package has no configs directory")
    entries = sorted(path.stem for path in configs.glob("*.yaml"))
    if not entries:
        _fail("the installed package ships no entry configs")

    groups = sorted(path.name for path in configs.iterdir() if path.is_dir())
    for name in entries:
        try:
            with initialize_config_dir(config_dir=str(configs), version_base=None):
                composed = compose(config_name=name)
        except Exception as error:  # noqa: BLE001 - whatever Hydra raises, the wheel is unusable
            _fail(f"{name}.yaml does not compose from the installed package: {type(error).__name__}: {error}")
        if not composed:
            _fail(f"{name}.yaml composed to nothing")
    _ok(f"composed {len(entries)} entry configs ({', '.join(entries)}) over {len(groups)} groups")


def main() -> int:
    """Run every check, in the order that gives the clearest first failure."""
    location = check_import_is_installed()
    check_entry_point()
    check_every_command_help()
    check_package_data(location)
    check_configs_compose(location)
    print("\nthe installed distribution is usable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
