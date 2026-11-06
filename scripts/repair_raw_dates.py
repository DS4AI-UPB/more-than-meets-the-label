"""Re-date the raw articles of outlets that were fetched again and keep only the study period.

    python scripts/repair_raw_dates.py --raw data/raw/articles_2026.csv --fixed FIXED.csv \
        --rejected REJECTED.csv --phase1 COLLECTED_URLS.csv --backup data/raw/old/articles_2026.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rona_outlets.utils.io import iter_csv

REFETCHED = ("luju.ro", "euronews.ro")
PHASE1_DATED = ("libertatea.ro",)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--fixed", type=Path, required=True)
    ap.add_argument("--rejected", type=Path, required=True)
    ap.add_argument("--phase1", type=Path, required=True)
    ap.add_argument("--backup", type=Path, required=True)
    ap.add_argument("--period-start", default="2026-01-01")
    ap.add_argument("--period-end", default="2026-09-30")
    a = ap.parse_args()

    fixed = {row["URL"]: (row["Published Date"], row["Date Source"]) for row in iter_csv(a.fixed)}
    not_2026 = {row["URL"] for row in iter_csv(a.rejected) if row["Reason"] == "not_target_year"}
    phase1 = {
        row["URL"]: (row["Published Date"], f"phase1_{row['Date Source']}")
        for row in iter_csv(a.phase1)
        if row["Domain"].strip().lower() in PHASE1_DATED and row["Published Date"]
    }

    if a.backup.exists():
        sys.exit(f"{a.backup} exists: refusing to overwrite a backup")
    a.backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(a.raw, a.backup)

    stats: dict[str, Counter] = defaultdict(Counter)
    tmp = a.raw.with_name(a.raw.name + ".tmp")
    with open(a.backup, newline="", encoding="utf-8") as src, open(tmp, "w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            outlet = row["Domain"].strip().lower()
            s = stats[outlet]
            s["input"] += 1
            if outlet in REFETCHED:
                if row["URL"] in not_2026:
                    s["dropped_not_2026"] += 1
                    continue
                if row["URL"] in fixed:
                    new = fixed[row["URL"]]
                    s["date_changed" if new[0] != row["Published Date"] else "date_same"] += 1
                    row["Published Date"], row["Date Source"] = new
                else:
                    s["not_refetched"] += 1
            elif outlet in PHASE1_DATED and row["Date Source"] == "trafilatura":
                if row["URL"] in phase1:
                    row["Published Date"], row["Date Source"] = phase1[row["URL"]]
                    s["date_from_phase1"] += 1
                else:
                    row["Published Date"], row["Date Source"] = "", "unknown"
                    s["undated_no_phase1"] += 1
            day = (row["Published Date"] or "")[:10]
            if day and not (a.period_start <= day <= a.period_end):
                s["dropped_outside_period"] += 1
                continue
            s["kept"] += 1
            writer.writerow(row)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(tmp, a.raw)

    changed = {o: dict(c) for o, c in sorted(stats.items()) if set(c) != {"input", "kept"}}
    total = Counter()
    for c in stats.values():
        total.update(c)
    json.dump({"total": dict(total), "outlets_changed": changed}, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
