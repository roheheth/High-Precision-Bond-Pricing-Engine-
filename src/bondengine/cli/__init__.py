"""CLI package for BondEngine."""

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "main":
        from bondengine.cli.main import main

        return main
    raise AttributeError(name)


__all__ = ["main"]
