"""Load the prepared Parquet and build feature matrices.

Stage 0 uses deck counts + light context. A separate study can additionally opt in
to the skill-proxy columns, which are potentially leaky and so are guarded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from .config import ATTRIBUTE_COLUMNS, DECK_PREFIX, HAND_PREFIX, EXCLUDED_COLUMNS, EXCLUDED_PREFIXES, ColumnMap

RANK_ORDER = {"bronze": 0, "silver": 1, "gold": 2, "platinum": 3, "diamond": 4, "mythic": 5}


class LeakageError(ValueError):
    """Raised when a feature source column is not allowed."""


@dataclass
class Dataset:
    meta: pd.DataFrame  # one row per game, non-card columns
    deck: sparse.csr_matrix  # games x cards, float32 copies-in-deck counts
    deck_cols: list[str]  # full column names (with prefix)


@dataclass
class FeatureSet:
    X: sparse.csr_matrix
    names: list[str]
    groups: np.ndarray  # 'deck' | 'context' | 'skill' per column

    def columns(self, wanted: Sequence[str]) -> np.ndarray:
        return np.flatnonzero(np.isin(self.groups, list(wanted)))


def load_dataset(path: str, batch_size: int = 100_000) -> Dataset:
    """Read Parquet in batches, keeping card counts sparse (the matrix is mostly zeros)."""
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    deck_cols = [n for n in names if n.startswith(DECK_PREFIX)]
    meta_cols = [n for n in names if not n.startswith(DECK_PREFIX)]
    if not deck_cols:
        raise ValueError(f"{path} has no {DECK_PREFIX}* columns")
    metas, mats = [], []
    for batch in pf.iter_batches(batch_size=batch_size):
        df = batch.to_pandas()
        metas.append(df[meta_cols])
        dense = df[deck_cols].fillna(0).to_numpy(dtype=np.float32)
        mats.append(sparse.csr_matrix(dense))
    meta = pd.concat(metas, ignore_index=True)
    deck = sparse.vstack(mats, format="csr")
    return Dataset(meta=meta, deck=deck, deck_cols=deck_cols)


def check_feature_sources(
    sources: Iterable[str], cols: ColumnMap = ColumnMap(), allow_skill: bool = False, allow_hand: bool = False
) -> None:
    """Fail loudly if any column feeding the model is not allowed.

    Skill-proxy columns are potentially leaky (they may include the game being predicted
    and later games), so they pass only with ``allow_skill=True``.
    """
    allowed = set(cols.allowed_context_sources)
    if allow_skill:
        allowed |= set(cols.skill_sources)
    for s in sources:
        if allow_hand and (s.startswith(HAND_PREFIX) or s == "num_mulligans"):
            continue  # known at the start of the game (Stage 1); everything else in-game stays excluded
        if s.startswith(EXCLUDED_PREFIXES) or s in EXCLUDED_COLUMNS:
            raise LeakageError(f"{s!r} is in-game or outcome information; not allowed")
        if s in cols.skill_sources and not allow_skill:
            raise LeakageError(f"{s!r} is a skill proxy that may leak the outcome; pass allow_skill=True to opt in")
        if not (s.startswith(DECK_PREFIX) or s in allowed):
            raise LeakageError(f"{s!r} is not on the allow-list")


def check_attribute_columns(columns: Iterable[str]) -> None:
    """Attribute tables may carry only static card properties (see ``ATTRIBUTE_COLUMNS``)."""
    bad = [c for c in columns if c not in ATTRIBUTE_COLUMNS]
    if bad:
        raise LeakageError(f"attribute columns not on the allow-list: {bad}")


def build_context(meta: pd.DataFrame, cols: ColumnMap = ColumnMap()) -> pd.DataFrame:
    """Small set of context features known when the game starts."""
    ctx = pd.DataFrame(index=meta.index)
    gn = meta[cols.game_number].to_numpy(dtype=float)
    ctx["ctx_game_2"] = (gn == 2).astype(np.float32)
    ctx["ctx_game_3"] = (gn >= 3).astype(np.float32)
    ctx["ctx_on_play"] = meta[cols.on_play].astype(float).fillna(0.5).to_numpy(dtype=np.float32)
    if cols.rank is not None and cols.rank in meta.columns:
        r = meta[cols.rank].astype("string").str.lower().map(RANK_ORDER)
        ctx["ctx_rank_missing"] = r.isna().to_numpy(dtype=np.float32)
        ctx["ctx_rank_ord"] = r.fillna(-1).to_numpy(dtype=np.float32)
    return ctx.astype(np.float32)


def build_skill(meta: pd.DataFrame, cols: ColumnMap = ColumnMap()) -> pd.DataFrame:
    """Skill-proxy features from the player's win-rate and volume buckets.

    The win-rate bucket is only trustworthy when the player has many games, so a
    win-rate x log-volume interaction is included for linear models.
    """
    sk = pd.DataFrame(index=meta.index)
    wr = meta[cols.skill_win_rate].astype(float)
    med = float(wr.median())
    wr_filled = wr.fillna(med)
    sk["skill_wr"] = wr_filled
    sk["skill_wr_missing"] = wr.isna().astype(float)
    if cols.skill_n_games is not None and cols.skill_n_games in meta.columns:
        logn = np.log10(meta[cols.skill_n_games].astype(float).clip(lower=1)).fillna(0.0)
        sk["skill_log_n"] = logn
        sk["skill_wr_x_logn"] = (wr_filled - med) * logn
    return sk.astype(np.float32)


def skill_available(meta: pd.DataFrame, cols: ColumnMap = ColumnMap()) -> bool:
    return cols.skill_win_rate is not None and cols.skill_win_rate in meta.columns


def context_sources(meta: pd.DataFrame, cols: ColumnMap = ColumnMap()) -> list[str]:
    src = [cols.game_number, cols.on_play]
    if cols.rank is not None and cols.rank in meta.columns:
        src.append(cols.rank)
    return src


def build_feature_table(
    ds: Dataset,
    cols: ColumnMap = ColumnMap(),
    include_skill: bool = False,
    attributes: pd.DataFrame | None = None,
) -> FeatureSet:
    """Deck counts + context (+ optionally skill proxies and deck-level card attributes).

    ``attributes`` is a table of static card properties (see ``mtgwin.attributes``); its aggregates form the
    'attr' group.
    """
    sources = list(ds.deck_cols) + context_sources(ds.meta, cols)
    use_skill = include_skill and skill_available(ds.meta, cols)
    if use_skill:
        sources += [c for c in cols.skill_sources if c in ds.meta.columns]
    check_feature_sources(sources, cols, allow_skill=include_skill)

    ctx = build_context(ds.meta, cols)
    deck_total = np.asarray(ds.deck.sum(axis=1)).astype(np.float32)
    blocks = [ds.deck, sparse.csr_matrix(deck_total), sparse.csr_matrix(ctx.to_numpy())]
    names = [c[len(DECK_PREFIX):] for c in ds.deck_cols] + ["deck_total_cards"] + list(ctx.columns)
    groups = ["deck"] * (len(ds.deck_cols) + 1) + ["context"] * ctx.shape[1]
    if use_skill:
        sk = build_skill(ds.meta, cols)
        blocks.append(sparse.csr_matrix(sk.to_numpy()))
        names += list(sk.columns)
        groups += ["skill"] * sk.shape[1]
    if attributes is not None:
        from .attributes import align_attributes, deck_aggregates

        check_attribute_columns(attributes.columns)
        aligned, _ = align_attributes(ds.deck_cols, attributes, ds.deck)
        agg = deck_aggregates(ds.deck, aligned)
        blocks.append(sparse.csr_matrix(agg.to_numpy()))
        names += list(agg.columns)
        groups += ["attr"] * agg.shape[1]
    X = sparse.hstack(blocks, format="csr").astype(np.float32)
    return FeatureSet(X=X, names=names, groups=np.array(groups))


def build_features(ds: Dataset, cols: ColumnMap = ColumnMap()) -> tuple[sparse.csr_matrix, list[str]]:
    """Stage 0 features: deck counts + context only (no skill proxies)."""
    fs = build_feature_table(ds, cols, include_skill=False)
    return fs.X, fs.names
