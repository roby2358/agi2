"""Unified CLI. Preserve old entry points for existing users and RWKV scripts."""
import argparse
from importlib import import_module
import sys
from unittest.mock import patch

COMMANDS = {"train": "train", "generate": "generate", "beam": "generate_beam",
            "interactive": "interactive"}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rwkv", action="store_true", help="use RWKV in place of AGI2")
    sub = cli.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        parser = sub.add_parser(name)
        parser.add_argument("config")
        if name in ("beam", "generate"):
            parser.add_argument("prompt", nargs="?")
    args = cli.parse_args(argv)
    handler = import_module("agi2_" + COMMANDS[args.command])
    params = [sys.argv[0], args.config]
    if getattr(args, "prompt", None) is not None:
        params.append(args.prompt)
    with patch.object(sys, "argv", params):
        if args.rwkv:
            from src.rwkv import RWKVModel
            return handler.main(model_cls=RWKVModel)
        return handler.main()


if __name__ == "__main__":
    main()
