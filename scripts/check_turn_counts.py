"""Re-runnable data check: what do `num_turns` and `opening_hand_*` actually measure?

    python scripts/check_turn_counts.py path/to/game_data_public.SET.TradDraft.csv.gz

Prints
  1. kept-hand size minus (7 - mulligans): if the opening-hand columns held only the kept
     hand, every row would be 0. If they always sum to 7, the columns record all seven cards
     drawn for the final hand (including any bottomed under the London mulligan).
  2. cards drawn vs num_turns, split by play/draw. If num_turns is a round counter, the
     player on the play has drawn at least num_turns - 1 cards (no draw on turn 1), and the
     player on the draw has drawn at least num_turns - 1 and at most num_turns before extra
     draw effects. Anything above that is extra draws from card effects.
"""

from __future__ import annotations

import sys

import duckdb
import pandas as pd


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def main(path: str) -> None:
    con = duckdb.connect()
    reader = "read_csv(?, header=true, sample_size=50000)"
    names = [d[0] for d in con.execute(f"SELECT * FROM {reader} LIMIT 0", [path]).description]

    def total(prefix: str) -> str:
        cols = [n for n in names if n.startswith(prefix)]
        return "+".join(f"COALESCE(CAST({ident(c)} AS INTEGER),0)" for c in cols)

    df = con.execute(
        f"""SELECT CASE WHEN CAST(on_play AS VARCHAR) IN ('True','true','1') THEN 1 ELSE 0 END AS on_play,
                   CAST(num_turns AS INTEGER) AS turns, CAST(num_mulligans AS INTEGER) AS mull,
                   ({total('drawn_')}) AS drawn, ({total('opening_hand_')}) AS hand
            FROM {reader}""",
        [path],
    ).df()

    print(f"games: {len(df):,}")
    print("\nopening-hand size minus (7 - mulligans), by mulligan count:")
    print(pd.crosstab(df["mull"], df["hand"] - (7 - df["mull"])).to_string())
    print("\nopening_hand columns always sum to 7:", bool((df["hand"] == 7).all()))

    play, draw = df[df.on_play == 1], df[df.on_play == 0]
    print("\nON THE PLAY: drawn - (num_turns - 1)   (floor should be 0)")
    print((play.drawn - (play.turns - 1)).value_counts().sort_index().head(10).to_string())
    print("\nON THE DRAW: drawn - num_turns   (floor should be -1; -1 = game ended on the opponent's turn)")
    print((draw.drawn - draw.turns).value_counts().sort_index().head(10).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
