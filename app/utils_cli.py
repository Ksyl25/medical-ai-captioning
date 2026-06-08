"""Small utility entry points for local maintenance."""

from __future__ import annotations

from pathlib import Path


def project_tree(root: str | Path) -> list[str]:
    root = Path(root)
    return [str(path.relative_to(root)) for path in sorted(root.rglob("*"))]

