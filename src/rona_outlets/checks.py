"""Findings of the verification steps, written as a Markdown report (to read) and JSON (to check in a script)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from rona_outlets.utils.io import atomic_write_json, atomic_write_text
from rona_outlets.utils.markdown import md_table

LEVELS = ("error", "warning", "info")


@dataclass
class Finding:
    level: str
    check: str
    message: str
    table: pd.DataFrame | None = None


@dataclass
class Report:
    title: str
    findings: list[Finding] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def add(self, level: str, check: str, message: str, table: pd.DataFrame | None = None) -> None:
        assert level in LEVELS
        self.findings.append(Finding(level, check, message, table))

    def error(self, check: str, message: str, table: pd.DataFrame | None = None) -> None:
        self.add("error", check, message, table)

    def warning(self, check: str, message: str, table: pd.DataFrame | None = None) -> None:
        self.add("warning", check, message, table)

    def info(self, check: str, message: str, table: pd.DataFrame | None = None) -> None:
        self.add("info", check, message, table)

    @property
    def status(self) -> str:
        levels = {f.level for f in self.findings}
        return "errors" if "error" in levels else "warnings" if "warning" in levels else "ok"

    def markdown(self) -> str:
        n = {lv: sum(f.level == lv for f in self.findings) for lv in LEVELS}
        lines = [
            f"# {self.title}",
            "",
            f"{datetime.now():%Y-%m-%d %H:%M} | status: **{self.status}** | {n['error']} errors, "
            f"{n['warning']} warnings",
            "",
        ]
        for level in LEVELS:
            group = [f for f in self.findings if f.level == level]
            if not group:
                continue
            lines += [f"## {level.capitalize()}s", ""]
            for f in group:
                lines.append(f"* **{f.check}**: {f.message}")
                if f.table is not None and len(f.table):
                    lines += ["", md_table(f.table, _cell, max_rows=60), ""]
            lines.append("")
        return "\n".join(lines)

    def write(self, folder: str | Path, name: str = "verification") -> Path:
        folder = Path(folder)
        md = atomic_write_text(folder / f"{name}.md", self.markdown())
        atomic_write_json(
            folder / f"{name}.json",
            {
                "title": self.title,
                "status": self.status,
                "summary": self.summary,
                "findings": [{"level": f.level, "check": f.check, "message": f.message} for f in self.findings],
            },
        )
        return md

    def echo(self) -> None:
        for f in self.findings:
            if f.level != "info":
                print(f"{f.level.upper():8s} {f.check}: {f.message}")
        print(f"{self.title}: {self.status}")


def _cell(v) -> str:
    if isinstance(v, float):
        return "" if pd.isna(v) else f"{v:.3f}" if abs(v) < 1 else f"{v:,.1f}"
    return str(v).replace("|", "\\|")
