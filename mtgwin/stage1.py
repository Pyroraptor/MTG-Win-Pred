"""Stage 1: how much does the opening hand (and mulligan count) tell us about winning?

Features known at the start of the game: the seven cards seen, the mulligan count, play/draw, game number.
Compared against context-only and the Stage 0 deck model, on the same draft-grouped time split with
draft-clustered intervals. Runs with and without the skill proxy; the proxy is leaky, so the trustworthy
statement is what the hand adds on top of whichever baseline is used.

    python -m mtgwin.stage1 --parquet data/game.parquet --hands data/hands.parquet \
        --attributes data/card_attributes.csv --out results/stage1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .attributes import align_attributes, load_attributes
from .config import DECK_PREFIX, ColumnMap
from .evaluate import cluster_bootstrap_delta, metrics
from .features import build_feature_table, check_feature_sources, load_dataset, skill_available
from .hands import align_hands, hand_features, load_hands
from .models import LGBMModel, LogisticModel
from .splits import assert_valid_split, time_split
from .stage0 import _md_table

COMPARISONS = [
    ("mull+context", "context", "Does the mulligan count alone help?"),
    ("hand+context", "mull+context", "Does the hand help beyond the mulligan count?"),
    ("deck+hand+context", "deck+context", "Do hand and mulligans help beyond the deck?"),
    ("hand+context", "deck+context", "Hand vs deck as the main predictor"),
]


def run(parquet: str, hands_path: str, attributes: str, out_dir: str, seed: int = 0, n_boot: int = 300, with_skill: bool = True) -> dict:
    cols = ColumnMap()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(parquet)
    meta = ds.meta
    hands = load_hands(hands_path)
    align_hands(hands, ds.deck_cols, meta)
    check_feature_sources(list(ds.deck_cols) + hands.hand_cols + ["num_mulligans"] + [cols.game_number, cols.on_play], cols, allow_hand=True)
    aligned, rep = align_attributes(ds.deck_cols, load_attributes(attributes), ds.deck)
    hf = hand_features(hands, ds.deck, aligned)
    base = build_feature_table(ds, cols, include_skill=with_skill and skill_available(meta, cols))
    mull_cols = ["hand_mulligans", "hand_mull_ge2"]
    hand_cols = [c for c in hf.columns if c not in mull_cols]
    blocks = {
        "context": base.X[:, base.columns(["context"])],
        "deck": base.X[:, base.columns(["deck"])],
        "mull": sparse.csr_matrix(hf[mull_cols].to_numpy()),
        "hand": sparse.csr_matrix(hf[hand_cols].to_numpy()),
        "skill": base.X[:, base.columns(["skill"])] if with_skill else None,
    }

    def stack(*names):
        return sparse.hstack([blocks[n] for n in names], format="csr")

    sets = {
        "context": ("context",), "mull+context": ("mull", "context"), "hand+context": ("hand", "mull", "context"),
        "deck+context": ("deck", "context"), "deck+hand+context": ("deck", "hand", "mull", "context"),
    }
    if with_skill:
        sets.update({"skill+context": ("skill", "context"), "skill+hand+context": ("skill", "hand", "mull", "context"),
                     "skill+deck+context": ("skill", "deck", "context"),
                     "skill+deck+hand+context": ("skill", "deck", "hand", "mull", "context")})
    comps = list(COMPARISONS)
    if with_skill:
        comps += [("skill+hand+context", "skill+context", "Does the hand help once skill is known?")]
    slices = {k: stack(*v) for k, v in sets.items()}
    y = meta[cols.won].to_numpy(dtype=int)
    draft_ids = meta[cols.draft_id].to_numpy()
    split = time_split(meta, cols.draft_id, cols.draft_time, (0.70, 0.15, 0.15))
    assert_valid_split(meta, cols.draft_id, cols.draft_time, split)

    pops = {"all games": np.ones(len(meta), dtype=bool), "no mulligan": (hands.mulligans == 0)}
    mrows, drows = [], []
    for pop, mask in pops.items():
        tr, va, te = (split[k][mask[split[k]]] for k in ("train", "val", "test"))
        preds = {}
        for sn, X in slices.items():
            if pop == "no mulligan" and sn == "mull+context":
                continue  # the mulligan count is constant here
            for model in (LogisticModel(), LGBMModel(seed=seed)):
                model.fit(X[tr], y[tr], X[va], y[va], None, None)
                p = model.predict(X[te], None)
                preds[(sn, model.name)] = p
                mrows.append({"population": pop, "feature_set": sn, "model": model.name, **metrics(y[te], p)})
        for mn in ("logreg", "lightgbm"):
            for a, b, q in comps:
                if (a, mn) in preds and (b, mn) in preds:
                    d = cluster_bootstrap_delta(y[te], preds[(a, mn)], preds[(b, mn)], draft_ids[te], n_boot, seed)
                    drows.append({"population": pop, "model": mn, "a": a, "b": b, **d})
    m, d = pd.DataFrame(mrows), pd.DataFrame(drows)
    m.to_csv(out / "stage1_metrics.csv", index=False)
    d.to_csv(out / "stage1_deltas.csv", index=False)
    # win rate by lands in the seven cards seen, by mulligan count
    tab = pd.DataFrame({"mulligans": hands.mulligans.astype(int), "lands_in_seven": hf["hand_lands"].astype(int), "won": y})
    land_tab = tab.groupby(["mulligans", "lands_in_seven"])["won"].agg(games="size", win_rate="mean").reset_index()
    land_tab.to_csv(out / "win_rate_by_lands_and_mulligans.csv", index=False)
    info = {"n_games": int(len(meta)), "with_skill": with_skill, "unmatched_cards": rep["unmatched"]}
    (out / "stage1_info.json").write_text(json.dumps(info, indent=2))
    md = ["# Stage 1: opening hand and mulligans", "", "## Win rate by lands in the seven cards seen, per mulligan count",
          _md_table(land_tab.assign(mulligans=land_tab.mulligans.astype(str), lands_in_seven=land_tab.lands_in_seven.astype(str),
                                    games=land_tab.games.astype(str)), "{:.3f}"), "", "## Test metrics", _md_table(m[["population", "feature_set", "model", "n", "log_loss", "auc"]], "{:.4f}"),
          "", "## Differences (a - b log loss, 95% draft-clustered interval; negative = a better)", _md_table(d, "{:.5f}")]
    (out / "stage1.md").write_text("\n".join(md) + "\n")
    return {"metrics": m, "deltas": d, "land_tab": land_tab}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--hands", required=True)
    ap.add_argument("--attributes", required=True)
    ap.add_argument("--out", default="results/stage1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--no-skill", action="store_true")
    a = ap.parse_args()
    run(a.parquet, a.hands, a.attributes, a.out, a.seed, a.n_boot, not a.no_skill)
    print((Path(a.out) / "stage1.md").read_text())


if __name__ == "__main__":
    main()
