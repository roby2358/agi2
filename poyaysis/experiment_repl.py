"""Shared prompt for inspecting experiment artifacts and running small probes."""

import csv
import json
import os
import sys
from importlib.util import find_spec
from itertools import islice
from pathlib import Path


def use_dependencies(*modules):
    """Use the workspace environment if the current interpreter lacks a dependency."""
    missing = [name for name in modules if find_spec(name) is None]
    if not missing:
        return
    python = Path(__file__).resolve().parents[1] / ".venv/bin/python"
    if python.is_file() and Path(sys.prefix) != python.parent.parent:
        os.execv(str(python), [str(python), *sys.argv])
    raise SystemExit("Missing dependencies: " + ", ".join(missing))


def launch(entry, *args, dependencies=()):
    """Run an existing interactive entry point with its original stdin."""
    use_dependencies(*dependencies)
    entry = Path(entry).resolve()
    os.chdir(entry.parent)
    os.execv(sys.executable, [sys.executable, str(entry), *args])


def inspect(path, query):
    if path.suffix == ".csv":
        filters = {}
        for item in query.split():
            key, sep, value = item.partition("=")
            if not sep or not key or not value:
                raise ValueError("Filter CSV rows with column=value.")
            filters[key] = value
        with path.open(newline="") as stream:
            rows = csv.DictReader(stream)
            if filters.keys() - set(rows.fieldnames or ()):
                raise ValueError("Columns: " + ", ".join(rows.fieldnames or ()))
            matches = (
                row for row in rows if all(row[k] == v for k, v in filters.items())
            )
            result = list(islice(matches, 9))
        if not result:
            raise ValueError("No matching rows.")
        return "\n".join(
            [
                ", ".join(rows.fieldnames),
                *(", ".join(row.values()) for row in result[:8]),
            ]
            + (
                ["More rows available. Add a column=value filter."]
                if len(result) > 8
                else []
            )
        )
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        for key in query.split():
            value = value[int(key)] if isinstance(value, list) else value[key]
        if isinstance(value, dict) and len(value) > 12:
            return "Keys (choose one): " + ", ".join(list(value)[:12]) + ", …"
        if isinstance(value, list) and len(value) > 12:
            return f"{len(value)} entries. Add an index from 0 to {len(value) - 1}."
        result = json.dumps(value, ensure_ascii=False, indent=2)
        if len(result) > 2200:
            return (
                result[:2200] + "\n… (append a key or index to inspect a smaller part)"
            )
        return result
    if path.suffix in {".npz", ".npy"}:
        use_dependencies("numpy")
        import numpy as np

        key, _, selection = query.partition(" ")
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                if not key:
                    return "Arrays (choose one): " + ", ".join(archive.files)
                array = archive[key]
        else:
            array = np.load(path, allow_pickle=False)
            selection = query
        if selection:
            array = array[tuple(int(i) for i in selection.split())]
        return f"Shape {array.shape}, dtype {array.dtype}\n{np.array2string(np.asarray(array), threshold=18)}"
    lines = path.read_text().splitlines()
    if query:
        lines = [line for line in lines if query.casefold() in line.casefold()]
        if not lines:
            raise ValueError("No matching lines in " + path.name)
    return "\n".join(lines[:16] + (["…"] if len(lines) > 16 else []))


def run(file, title, *, artifacts=None, commands=None):
    here = Path(file).resolve().parent
    artifacts = artifacts or {}
    commands = commands or {}

    def help_text():
        lines = ["/help · show commands", "/quit · exit"]
        lines.extend(
            f"{key} · {description}" for key, (description, _) in commands.items()
        )
        lines.extend(f"{key} · inspect {name}" for key, name in artifacts.items())
        if artifacts:
            suffixes = {Path(name).suffix for name in artifacts.values()}
            if ".csv" in suffixes:
                lines.append("CSV takes column=value filters.")
            if ".json" in suffixes:
                lines.append("JSON takes keys or indices separated by spaces.")
            if suffixes & {".npz", ".npy"}:
                lines.append("Add an array name for NPZ files and optional indices.")
            if ".md" in suffixes:
                lines.append("Notes take a text filter.")
        return "\n".join(lines)

    interactive = sys.stdin.isatty()
    print(f"+ {here.name} · {title}. Type /help for commands.")
    try:
        while True:
            line = input("> " if interactive else "").strip()
            if not line or line.startswith("#"):
                continue
            if not interactive:
                print(">", line)
            command, _, query = line.partition(" ")
            query = query.strip()
            if command in {"/quit", "/exit"}:
                return
            try:
                if command == "/help":
                    answer = help_text()
                elif command in commands:
                    answer = commands[command][1](query)
                elif command in artifacts:
                    answer = inspect(here / artifacts[command], query)
                else:
                    answer = "Unknown command. Type /help."
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                answer = f"Error: {exc}"
            for line in str(answer).splitlines():
                print("+", line)
    except (EOFError, KeyboardInterrupt):
        if interactive:
            print()
