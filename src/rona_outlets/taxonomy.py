"""Categories and macro-categories (config/taxonomy.json, config/macro_categories.json)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from rona_outlets.utils.io import load_json

NO_MACRO = "NONE"
OTHER = "OTHER"


def read_split(path: str | Path | None) -> dict | None:
    if path is None or str(path) in ("", ".") or not Path(path).is_file():
        return None
    return load_json(path)


@dataclass(frozen=True)
class Taxonomy:
    macro_ids: tuple[str, ...]
    macro_names: dict[str, str]
    cat2macro: dict[str, str]
    category_ids: tuple[str, ...]
    category_names: dict[str, str] = field(default_factory=dict)
    category_definitions: dict[str, str] = field(default_factory=dict)
    short_names: dict[str, str] = field(default_factory=dict)
    residual: tuple[str, ...] = (OTHER,)

    @classmethod
    def for_analyses(cls, macro_file: str | Path, category_file: str | Path, split_file: str | Path | None) -> Taxonomy:
        tax = cls.load(macro_file, category_file)
        split = read_split(split_file)
        return tax.refined(split) if split else tax

    def refined(self, split: dict) -> Taxonomy:
        old_cat, old_macro = split["source_category"], split["source_macro"]
        if old_cat not in self.category_ids:
            raise ValueError(f"other_split: {old_cat} is not a category of the scheme")
        new_macros = split.get("macro_categories", [])
        macro_ids = [m for m in self.macro_ids if m != old_macro] + [m["id"] for m in new_macros]
        cat2macro = {c: m for c, m in self.cat2macro.items() if c != old_cat}
        for c in split["categories"]:
            if c["macro"] not in macro_ids:
                raise ValueError(f"other_split: category {c['id']} has an unknown macro-category {c['macro']}")
            cat2macro[c["id"]] = c["macro"]
        left = sorted(c for c, m in cat2macro.items() if m == old_macro)
        if left:
            raise ValueError(f"other_split: categories {left} would stay in {old_macro}")
        residual = tuple(m for m in self.residual if m != old_macro) + tuple(
            m["id"] for m in new_macros if not m.get("substantive", True)
        )
        return replace(
            self,
            macro_ids=tuple(macro_ids),
            macro_names={
                **{k: v for k, v in self.macro_names.items() if k != old_macro},
                **{m["id"]: m.get("name_en", m["id"]) for m in new_macros},
            },
            cat2macro=cat2macro,
            category_ids=tuple(c for c in self.category_ids if c != old_cat)
            + tuple(c["id"] for c in split["categories"]),
            category_names={
                **{k: v for k, v in self.category_names.items() if k != old_cat},
                **{c["id"]: c.get("name_en", c["id"]) for c in split["categories"]},
            },
            category_definitions={
                **{k: v for k, v in self.category_definitions.items() if k != old_cat},
                **{c["id"]: c.get("definition", "") for c in split["categories"]},
            },
            short_names={
                **{k: v for k, v in self.short_names.items() if k != old_macro},
                **{m["id"]: m.get("name_short", m.get("name_en", m["id"])) for m in new_macros},
            },
            residual=residual,
        )

    @classmethod
    def load(cls, macro_file: str | Path, category_file: str | Path) -> Taxonomy:
        macros = load_json(macro_file)["macro_categories"]
        cats = load_json(category_file)["categories"]
        cat2macro: dict[str, str] = {}
        for m in macros:
            for c in m["categories"]:
                if c in cat2macro:
                    raise ValueError(f"{macro_file}: category {c} is in both {cat2macro[c]} and {m['id']}")
                cat2macro[c] = m["id"]
        ids = [c["id"] for c in cats]
        missing, unknown = sorted(set(ids) - set(cat2macro)), sorted(set(cat2macro) - set(ids))
        if missing or unknown:
            raise ValueError(f"{macro_file}: categories without a macro-category {missing}; unknown {unknown}")
        return cls(
            macro_ids=tuple(m["id"] for m in macros),
            macro_names={m["id"]: m.get("name_en", m["id"]) for m in macros},
            cat2macro=cat2macro,
            category_ids=tuple(ids),
            category_names={c["id"]: c.get("name_en", c["id"]) for c in cats},
            category_definitions={c["id"]: c.get("definition", "") for c in cats},
            short_names={m["id"]: m.get("name_short", m.get("name_en", m["id"])) for m in macros},
        )

    def units(self, macros: str | tuple[str, ...] = "all", split: tuple[str, ...] = ()) -> tuple[str, ...]:
        if macros == "all":
            chosen = list(self.macro_ids)
        elif macros == "substantive":
            chosen = [m for m in self.macro_ids if m not in self.residual]
        else:
            unknown = sorted(set(macros) - set(self.macro_ids))
            if unknown:
                raise ValueError(f"unknown macro-categories {unknown}")
            chosen = [m for m in self.macro_ids if m in macros]
        out: list[str] = []
        for m in chosen:
            if m in split:
                out += [c for c in self.category_ids if self.cat2macro[c] == m]
            else:
                out.append(m)
        return tuple(out)

    def unit_of(self, split: tuple[str, ...] = ()) -> dict[str, str]:
        return {c: (c if m in split else m) for c, m in self.cat2macro.items()}

    def name(self, unit: str) -> str:
        return self.macro_names.get(unit) or self.category_names.get(unit) or unit

    def short(self, unit: str) -> str:
        return self.short_names.get(unit) or self.category_names.get(unit) or unit
