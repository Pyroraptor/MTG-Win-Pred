"""Stage 0.5: do deck-level card attributes (curve, types, colors, ...) predict wins?

Compared against context-only, with and without the (leaky) skill proxy, using the same draft-grouped
time split and draft-clustered bootstrap intervals as the other studies.

    python -m mtgwin.stage05 --parquet data/game.parquet --attributes data/card_attributes.csv --out results/stage05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .attributes import align_attributes, load_attributes
from .config import ColumnMap
from .evaluate import cluster_bootstrap_delta, metrics
from .features import build_feature_table, load_dataset, skill_available
from .models import LGBMModel, LogisticModel
from .splits import assert_valid_split, time_split
from .stage0 import _md_table

FEATURE_SETS = {
    "context": ["context"],
    "attr+context": ["attr", "context"],
    "deck+context": ["deck", "context"],
    "attr+deck+context": ["attr", "deck", "context"],
    "skill+context": ["skill", "context"],
    "attr+skill+context": ["attr", "skill", "context"],
    "deck+skill+context": ["deck", "skill", "context"],
}
COMPARISONS = [
    ("attr+context", "context", "Do deck attributes add anything?"),
    ("attr+deck+context", "deck+context", "Do attributes add on top of card indicators?"),
    ("attr+skill+context", "skill+context", "Do attributes add once skill is known?"),
    ("attr+context", "deck+context", "Do ~30 attributes beat ~340 card indicators?"),
]


def run(parquet: str, attributes: str, out_dir: str, seed: int = 0, n_boot: int = 300, high_volume: int = 100) -> dict:
    cols = ColumnMap()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(parquet)
    meta = ds.meta
    attrs = load_attributes(attributes)
    _, report = align_attributes(ds.deck_cols, attrs, ds.deck)
    use_skill = skill_available(meta, cols)
    fs = build_feature_table(ds, cols, include_skill=use_skill, attributes=attrs)
    sets = {k: v for k, v in FEATURE_SETS.items() if use_skill or "skill" not in k}
    y = meta[cols.won].to_numpy(dtype=int)
    draft_ids = meta[cols.draft_id].to_numpy()
    split = time_split(meta, cols.draft_id, cols.draft_time, (0.70, 0.15, 0.15))
    assert_valid_split(meta, cols.draft_id, cols.draft_time, split)
    slices = {n: fs.X[:, fs.columns(g)] for n, g in sets.items()}

    pops = {"all players": np.ones(len(meta), dtype=bool)}
    if cols.skill_n_games in meta.columns:
        pops[f"players with >= {high_volume} games"] = (meta[cols.skill_n_games] >= high_volume).to_numpy()

    mrows, drows = [], []
    for pop, mask in pops.items():
        tr, va, te = (split[k][mask[split[k]]] for k in ("train", "val", "test"))
        preds = {}
        for sn, X in slices.items():
            for model in (LogisticModel(), LGBMModel(seed=seed)):
                model.fit(X[tr], y[tr], X[va], y[va], None, None)
                p = model.predict(X[te], None)
                preds[(sn, model.name)] = p
                mrows.append({"population": pop, "feature_set": sn, "model": model.name, **metrics(y[te], p)})
        for mn in ("logreg", "lightgbm"):
            for a, b, q in COMPARISONS:
                if (a, mn) in preds and (b, mn) in preds:
                    d = cluster_bootstrap_delta(y[te], preds[(a, mn)], preds[(b, mn)], draft_ids[te], n_boot, seed)
                    drows.append({"population": pop, "model": mn, "a": a, "b": b, **d})
    m, d = pd.DataFrame(mrows), pd.DataFrame(drows)
    m.to_csv(out / "stage05_metrics.csv", index=False)
    d.to_csv(out / "stage05_deltas.csv", index=False)
    attr_idx = fs.columns(["attr"])
    pd.Series(np.array(fs.names)[attr_idx]).to_csv(out / "attr_feature_names.csv", index=False, header=["feature"])
    lgb = LGBMModel(seed=seed)
    tr, va = split["train"], split["val"]
    cols_ac = fs.columns(["attr", "context"])
    lgb.fit(fs.X[tr][:, cols_ac], y[tr], fs.X[va][:, cols_ac], y[va], None, None)
    imp = lgb.importances(list(np.array(fs.names)[cols_ac]))
    imp.to_csv(out / "attr_importances.csv", index=False)
    info = {"n_games": int(len(meta)), "n_attr_features": int(len(attr_idx)), "n_cards": report["n_cards"],
            "n_matched": report["n_matched"], "unmatched": report["unmatched"]}
    (out / "stage05_info.json").write_text(json.dumps(info, indent=2))
    md = ["# Stage 0.5: deck-level card attributes", "",
          f"{info['n_games']:,} games; {info['n_attr_features']} attribute features from {info['n_matched']}/{info['n_cards']} matched cards.",
          "", "## Test metrics", _md_table(m[["population", "feature_set", "model", "n", "log_loss", "auc"]], "{:.4f}"),
          "", "## Differences (a - b log loss, 95% draft-clustered interval; negative = a better)",
          _md_table(d, "{:.5f}")]
    (out / "stage05.md").write_text("\n".join(md) + "\n")
    return {"metrics": m, "deltas": d, "info": info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--attributes", required=True)
    ap.add_argument("--out", default="results/stage05")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    run(a.parquet, a.attributes, a.out, a.seed, a.n_boot)
    print((Path(a.out) / "stage05.md").read_text())


if __name__ == "__main__":
    main()
