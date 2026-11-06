"""What produced a file: the package version and the time."""

from __future__ import annotations

from datetime import datetime

from rona_outlets import __version__


def stamp(when: str = "created") -> dict[str, str]:
    return {when: datetime.now().isoformat(timespec="seconds"), "package": f"rona-outlets {__version__}"}
