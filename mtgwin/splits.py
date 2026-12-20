"""Time-aware, draft-grouped splits.

Games from one draft share a deck and a player, so they are strongly
correlated. Splitting by row would put the same deck in train and test and make
scores look better than they are. Everything here splits whole drafts, ordered
by the draft's start time, so test data is strictly later than training data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def draft_starts(meta: pd.DataFrame, id_col: str, time_col: str) -> pd.Series:
    """Start time per draft (earliest game's draft_time), sorted ascending."""
    return meta.groupby(id_col, sort=False)[time_col].min().sort_values(kind="stable")


def _rows_for(meta: pd.DataFrame, id_col: str, ids) -> np.ndarray:
    return np.flatnonzero(meta[id_col].isin(set(ids)).to_numpy())


def time_split(
    meta: pd.DataFrame,
    id_col: str,
    time_col: str,
    fracs: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, np.ndarray]:
    """Train / validation / test row indices; later drafts go to later splits."""
    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError("fracs must sum to 1")
    ids = draft_starts(meta, id_col, time_col).index.to_numpy()
    n = len(ids)
    i1, i2 = int(n * fracs[0]), int(n * (fracs[0] + fracs[1]))
    return {
        "train": _rows_for(meta, id_col, ids[:i1]),
        "val": _rows_for(meta, id_col, ids[i1:i2]),
        "test": _rows_for(meta, id_col, ids[i2:]),
    }


def holdout_tail(
    meta: pd.DataFrame, idx: np.ndarray, id_col: str, time_col: str, frac: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Within ``idx``, hold out the latest ``frac`` of drafts as validation."""
    sub = meta.iloc[idx]
    ids = draft_starts(sub, id_col, time_col).index.to_numpy()
    k = int(len(ids) * (1 - frac))
    val_mask = sub[id_col].isin(set(ids[k:])).to_numpy()
    return idx[~val_mask], idx[val_mask]


def walk_forward_folds(
    meta: pd.DataFrame,
    id_col: str,
    time_col: str,
    n_folds: int = 4,
    initial_frac: float = 0.5,
) -> list[dict[str, np.ndarray]]:
    """Expanding-window folds: train on everything before a chunk, test on that chunk."""
    ids = draft_starts(meta, id_col, time_col).index.to_numpy()
    n = len(ids)
    start = int(n * initial_frac)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    folds = []
    for k in range(n_folds):
        folds.append(
            {
                "train": _rows_for(meta, id_col, ids[: edges[k]]),
                "test": _rows_for(meta, id_col, ids[edges[k] : edges[k + 1]]),
            }
        )
    return folds


def assert_valid_split(
    meta: pd.DataFrame, id_col: str, time_col: str, split: dict[str, np.ndarray]
) -> None:
    """Drafts never straddle splits, and splits are ordered in time."""
    names = [k for k in ("train", "val", "test") if k in split]
    id_sets = {k: set(meta[id_col].iloc[split[k]]) for k in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = id_sets[a] & id_sets[b]
            if overlap:
                raise AssertionError(f"{len(overlap)} drafts appear in both {a} and {b}")
    starts = draft_starts(meta, id_col, time_col)
    bounds = {k: (starts.loc[list(id_sets[k])].min(), starts.loc[list(id_sets[k])].max()) for k in names}
    for a, b in zip(names, names[1:]):
        if bounds[a][1] > bounds[b][0]:
            raise AssertionError(f"{a} contains drafts that start after the first {b} draft")
