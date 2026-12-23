"""Opening-hand data for Stage 1.

The hand columns (``opening_hand_<card>``) and ``num_mulligans`` describe the start of a game, after the
mulligan decision and before any card is played, so they are legitimate inputs for a model of the game's
outcome. They are NOT legitimate for Stage 0 (deck only) and are excluded there. Per the first file, the hand
columns always sum to 7, even after mulligans, so they appear to be the seven cards drawn for the final hand
(including any later bottomed), not the kept hand; this is an inference to confirm with 17Lands.

    python -m mtgwin.hands --src game_data_*.csv.gz --dst data/hands.parquet --expansion TRK --event-type TradDraft
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from .attributes import deck_aggregates
from .config import DECK_PREFIX, HAND_PREFIX, ColumnMap
from .prepare import _bool_to_int, _ident, _lit

MULLIGANS = "num_mulligans"


@dataclass
class Hands:
    keys: pd.DataFrame  # draft_id, game_number: used to check row alignment with the deck table
    mulligans: np.ndarray
    hand: sparse.csr_matrix  # games x cards, copies in the seven cards seen
    hand_cols: list[str]


def prepare_hands(src, dst, cols: ColumnMap = ColumnMap(), expansion=None, event_type=None, sample_size=100_000) -> dict:
    src, dst = str(src), str(dst)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    reader = f"read_parquet({_lit(src)})" if src.endswith(".parquet") else f"read_csv({_lit(src)}, header=true, sample_size={int(sample_size)})"
    names = [d[0] for d in con.execute(f"SELECT * FROM {reader} LIMIT 0").description]
    hand_cols = [n for n in names if n.startswith(HAND_PREFIX)]
    if not hand_cols or MULLIGANS not in names:
        raise ValueError(f"file needs {HAND_PREFIX}* columns and {MULLIGANS!r}")
    parts = [_ident(cols.draft_id), f"CAST({_ident(cols.game_number)} AS SMALLINT) AS {_ident(cols.game_number)}",
             f"CAST({_ident(MULLIGANS)} AS SMALLINT) AS {_ident(MULLIGANS)}"]
    parts += [f"CAST(COALESCE({_ident(c)}, 0) AS SMALLINT) AS {_ident(c)}" for c in hand_cols]
    where = [f"{_ident(cols.won)} IS NOT NULL"]
    if expansion:
        where.append(f"{_ident(cols.expansion)} = {_lit(expansion)}")
    if event_type:
        where.append(f"{_ident(cols.event_type)} = {_lit(event_type)}")
    con.execute(f"COPY (SELECT {', '.join(parts)} FROM {reader} WHERE {' AND '.join(where)}) TO {_lit(dst)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    n = con.execute(f"SELECT count(*) FROM read_parquet({_lit(dst)})").fetchone()[0]
    return {"dst": dst, "n_rows": int(n), "n_hand_columns": len(hand_cols)}


def load_hands(path: str, cols: ColumnMap = ColumnMap(), batch_size: int = 100_000) -> Hands:
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    hand_cols = [n for n in names if n.startswith(HAND_PREFIX)]
    keys, mull, mats = [], [], []
    for b in pf.iter_batches(batch_size=batch_size):
        df = b.to_pandas()
        keys.append(df[[cols.draft_id, cols.game_number]])
        mull.append(df[MULLIGANS].to_numpy())
        mats.append(sparse.csr_matrix(df[hand_cols].fillna(0).to_numpy(dtype=np.float32)))
    return Hands(pd.concat(keys, ignore_index=True), np.concatenate(mull).astype(float), sparse.vstack(mats, format="csr"), hand_cols)


def align_hands(hands: Hands, deck_cols: list[str], meta: pd.DataFrame, cols: ColumnMap = ColumnMap()) -> None:
    """Fail if the hand table is not row-for-row the same games, or its cards differ from the deck's."""
    if [c[len(HAND_PREFIX):] for c in hands.hand_cols] != [c[len(DECK_PREFIX):] for c in deck_cols]:
        raise ValueError("hand and deck columns name different cards, or in a different order")
    if len(hands.keys) != len(meta):
        raise ValueError("hand table and game table have different numbers of rows")
    if not (hands.keys[cols.draft_id].to_numpy() == meta[cols.draft_id].to_numpy()).all() or not (
        hands.keys[cols.game_number].to_numpy() == meta[cols.game_number].to_numpy()
    ).all():
        raise ValueError("hand table rows are not aligned with the game table (draft_id/game_number differ)")


def hand_features(hands: Hands, deck: sparse.spmatrix, aligned_attrs: pd.DataFrame) -> pd.DataFrame:
    """Hand-level features from the seven cards seen: lands, curve, types, plus lands relative to the deck's land share."""
    agg = deck_aggregates(hands.hand, aligned_attrs).add_prefix("hand_")
    agg = agg.rename(columns={"hand_attr_n_lands": "hand_lands"})
    deck_agg = deck_aggregates(deck, aligned_attrs)
    n_deck = np.maximum(np.asarray(deck.sum(axis=1)).ravel(), 1.0)
    expected = 7.0 * deck_agg["attr_n_lands"].to_numpy() / n_deck
    out = agg[[c for c in agg.columns if c.startswith("hand_") and c not in ("hand_lands",)]].copy()
    out["hand_lands"] = agg["hand_lands"]
    out["hand_lands_excess"] = agg["hand_lands"].to_numpy() - expected
    for k in range(7):
        out[f"hand_lands_eq{k}"] = (agg["hand_lands"].to_numpy() == k).astype(np.float32)
    out["hand_lands_ge7"] = (agg["hand_lands"].to_numpy() >= 7).astype(np.float32)
    out["hand_mulligans"] = hands.mulligans.astype(np.float32)
    out["hand_mull_ge2"] = (hands.mulligans >= 2).astype(np.float32)
    return out.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data/hands.parquet")
    ap.add_argument("--expansion")
    ap.add_argument("--event-type")
    a = ap.parse_args()
    print(prepare_hands(a.src, a.dst, expansion=a.expansion, event_type=a.event_type))


if __name__ == "__main__":
    main()
