"""The raw input: the article files of the news scraper (Phase 2 output, e.g. ``articles_2026.csv``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rona_outlets.utils.hashing import file_digest
from rona_outlets.utils.io import csv_header

RAW_FIELDS = (
    "URL",
    "Domain",
    "Label",
    "Title",
    "Published Date",
    "Date Source",
    "Author",
    "Word Count",
    "Text Hash",
    "Fetch Method",
    "Text",
)
REQUIRED = ("URL", "Domain", "Label", "Text")
LABEL_GROUPS = {"real": "reliable", "fake": "unreliable", "reliable": "reliable", "unreliable": "unreliable"}


@dataclass(frozen=True)
class RawFile:
    path: Path
    used: bool
    reason: str = ""

    def describe(self, digest: bool = False) -> dict:
        d = {"file": self.path.name, "used": self.used, "bytes": self.path.stat().st_size, "reason": self.reason}
        if digest and self.used:
            d["sha256"] = file_digest(self.path)
        return d


def scan(raw_dir: str | Path) -> list[RawFile]:
    out = []
    for p in sorted(Path(raw_dir).glob("*.csv")):
        header = set(csv_header(p))
        missing = [c for c in REQUIRED if c not in header]
        out.append(RawFile(p, not missing, f"no column(s) {', '.join(missing)}" if missing else ""))
    return out


def article_files(raw_dir: str | Path) -> list[Path]:
    files = [f.path for f in scan(raw_dir) if f.used]
    if not files:
        raise FileNotFoundError(
            f"no article CSV in {raw_dir}: put the scraper's articles file (e.g. articles_2026.csv, columns "
            f"{', '.join(REQUIRED)}, ...) there"
        )
    return files


def group_of_label(label: str) -> str:
    return LABEL_GROUPS.get(str(label).strip().lower(), "")
