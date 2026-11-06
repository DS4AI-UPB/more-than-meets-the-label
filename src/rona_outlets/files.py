"""Hints about the layout of the project's data folders."""

from __future__ import annotations

from pathlib import Path


def unpacked_too_deep(expected: str | Path, depth: int = 2) -> str:
    expected = Path(expected)
    anchor = expected.parents[depth]
    rel = expected.relative_to(anchor).as_posix()
    for pattern in (f"*/{rel}", f"*/*/{rel}"):
        for hit in sorted(anchor.glob(pattern)):
            nested = hit.parents[depth]
            return (
                f". A copy is in {hit.parent}: the files were unpacked one folder too deep. Move the contents of "
                f'{nested} up into {anchor} (Windows: robocopy "{nested}" "{anchor}" /E /MOVE), then run '
                "the command again"
            )
    return ""
