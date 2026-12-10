"""Chia cặp (spectrum, structure) key-disjoint cho fine-tune/eval experiments."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.casmi.log import get_logger


@dataclass
class PairSplit:
    frame: pd.DataFrame
    keys: list[str]


def load_pairs(
    df: pd.DataFrame,
    val_frac: float = 0.05,
    seed: int = 0,
    key_col: str = "key",
) -> tuple[PairSplit, PairSplit]:
    """Chia dataframe theo key (InChIKey14) — val là tập key rời train."""
    if not 0 < val_frac < 1:
        raise ValueError(f"val_frac phải trong (0, 1): {val_frac}")
    keys = df[key_col].drop_duplicates().sample(frac=1.0, random_state=seed).tolist()
    n_val = max(1, int(len(keys) * val_frac))
    val_keys = set(keys[:n_val])
    val = df[df[key_col].isin(val_keys)]
    train = df[~df[key_col].isin(val_keys)]
    lg = get_logger("shared.data")
    lg.info(f"load_pairs: train={len(train)} rows / {train[key_col].nunique()} keys, "
            f"val={len(val)} rows / {val[key_col].nunique()} keys (seed={seed})")
    return PairSplit(train, sorted(set(train[key_col]))), PairSplit(val, sorted(val_keys))
