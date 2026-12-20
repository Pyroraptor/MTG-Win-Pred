"""One-time conversion: 17Lands game-data CSV(.gz) -> slim Parquet.

Uses DuckDB so the (very wide) file is streamed rather than loaded into memory.
Only the columns Stage 0 needs are kept: identifiers, a few context columns,
the label, and the per-card ``deck_*`` counts.

    python -m mtgwin.prepare --src game_data_*.csv.gz --dst data/game.parquet \
        --expansion FDN --event-type TradDraft
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from .config import DECK_PREFIX, ColumnMap


def _lit(value: object) -> str:
    """SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _ident(name: str) -> str:
    """SQL quoted identifier (card names contain spaces, commas, apostrophes)."""
    return '"' + name.replace('"', '""') + '"'


def _bool_to_int(col: str) -> str:
    c = _ident(col)
    return (
        f"CASE WHEN {c} IS NULL THEN NULL "
        f"WHEN CAST({c} AS VARCHAR) IN ('True','true','TRUE','1') THEN 1 ELSE 0 END"
    )


def prepare(
    src: str | Path,
    dst: str | Path,
    cols: ColumnMap = ColumnMap(),
    expansion: str | None = None,
    event_type: str | None = None,
    sample_size: int = 100_000,
) -> dict:
    src, dst = str(src), str(dst)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    if src.endswith(".parquet"):
        reader = f"read_parquet({_lit(src)})"
    else:
        reader = f"read_csv({_lit(src)}, header=true, sample_size={int(sample_size)})"

    names = [d[0] for d in con.execute(f"SELECT * FROM {reader} LIMIT 0").description]
    missing = [c for c in cols.required if c not in names]
    if missing:
        raise ValueError(
            f"Required columns not found: {missing}. Adjust ColumnMap in mtgwin/config.py. "
            f"First 30 columns in file: {names[:30]}"
        )
    deck_cols = [n for n in names if n.startswith(DECK_PREFIX)]
    if not deck_cols:
        raise ValueError(f"No columns start with {DECK_PREFIX!r}; cannot build deck features.")

    optional_present = [c for c in cols.optional if c in names]
    optional_missing = [c for c in cols.optional if c not in names]
    optional_empty: list[str] = []
    if optional_present:  # columns that exist but are entirely empty (e.g. rank in some sets)
        counts = con.execute(
            f"SELECT {', '.join(f'count({_ident(c)})' for c in optional_present)} FROM {reader}"
        ).fetchone()
        optional_empty = [c for c, k in zip(optional_present, counts) if k == 0]
        optional_present = [c for c in optional_present if c not in optional_empty]

    parts = [
        _ident(cols.draft_id),
        f"CAST({_ident(cols.draft_time)} AS TIMESTAMP) AS {_ident(cols.draft_time)}",
        f"CAST({_ident(cols.game_number)} AS SMALLINT) AS {_ident(cols.game_number)}",
        f"{_bool_to_int(cols.on_play)} AS {_ident(cols.on_play)}",
        f"{_bool_to_int(cols.won)} AS {_ident(cols.won)}",
    ]
    for c in optional_present:
        if c in (cols.build_index, cols.skill_n_games):
            parts.append(f"CAST({_ident(c)} AS INTEGER) AS {_ident(c)}")
        elif c == cols.skill_win_rate:
            parts.append(f"CAST({_ident(c)} AS DOUBLE) AS {_ident(c)}")
        else:
            parts.append(_ident(c))
    parts += [f"CAST(COALESCE({_ident(c)}, 0) AS SMALLINT) AS {_ident(c)}" for c in deck_cols]

    where = [f"{_ident(cols.won)} IS NOT NULL"]
    if expansion:
        if cols.expansion not in names:
            raise ValueError("--expansion given but the file has no expansion column")
        where.append(f"{_ident(cols.expansion)} = {_lit(expansion)}")
    if event_type:
        if cols.event_type not in names:
            raise ValueError("--event-type given but the file has no event_type column")
        where.append(f"{_ident(cols.event_type)} = {_lit(event_type)}")

    query = f"SELECT {', '.join(parts)} FROM {reader} WHERE {' AND '.join(where)}"
    con.execute(f"COPY ({query}) TO {_lit(dst)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    n_rows = con.execute(f"SELECT count(*) FROM read_parquet({_lit(dst)})").fetchone()[0]
    return {
        "dst": dst,
        "n_rows": int(n_rows),
        "n_deck_columns": len(deck_cols),
        "optional_columns_missing": optional_missing,
        "optional_columns_empty_dropped": optional_empty,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="CSV/CSV.GZ (globs allowed) or Parquet game-data file(s)")
    ap.add_argument("--dst", required=True, help="Output Parquet path")
    ap.add_argument("--expansion", help="Keep only this expansion code, e.g. FDN")
    ap.add_argument("--event-type", help="Keep only this event type, e.g. TradDraft")
    args = ap.parse_args()
    info = prepare(args.src, args.dst, expansion=args.expansion, event_type=args.event_type)
    print(info)
    if info["optional_columns_missing"]:
        print("Note: optional columns absent from file:", info["optional_columns_missing"])
    if info["optional_columns_empty_dropped"]:
        print("Note: dropped columns that are entirely empty:", info["optional_columns_empty_dropped"])


if __name__ == "__main__":
    main()
