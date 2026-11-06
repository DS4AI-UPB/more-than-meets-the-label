"""Seeded sampling of articles."""

from __future__ import annotations

import pandas as pd


def cap_per_outlet(df: pd.DataFrame, cap: int, seed: int = 13) -> pd.DataFrame:
    if not cap:
        return df.reset_index(drop=True)
    return df.sample(frac=1, random_state=seed).groupby("outlet", sort=False).head(cap).reset_index(drop=True)


def balance_groups(df: pd.DataFrame, seed: int = 13) -> pd.DataFrame:
    n = df["group"].value_counts().min()
    return df.sample(frac=1, random_state=seed).groupby("group", sort=False).head(n).reset_index(drop=True)
