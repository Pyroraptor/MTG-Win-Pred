"""Skill-controlled study: do the cards matter once we account for who is playing?

Skill proxies (the player's win-rate and volume buckets) are potentially leaky: they may
include the game being predicted and later games. This study therefore

  * never judges the deck by raw scores; it judges the deck by what it ADDS on top of
    skill + context (a leak inflates both sides about equally, so the gap is more robust),
  * repeats everything on high-volume players, where one game barely moves the bucket,
  * asks directly whether per-card effects look like noise (clustered z-scores,
    split-half replication).

    python -m mtgwin.skill_study --parquet data/game.parquet --out results/skill_study
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from .config import DECK_PREFIX, ColumnMap
from .diagnostics import card_effects, noise_check, split_half_stability
from .evaluate import cluster_bootstrap_delta, metrics, plot_study_deltas
from .features import build_feature_table, load_dataset, skill_available
from .models import ConstantBaseline, LGBMModel, LogisticModel
from .splits import assert_valid_split, time_split
from .stage0 import _md_table

FEATURE_SETS = {
    "context": ["context"],
    "skill": ["skill"],
    "skill+context": ["skill", "context"],
    "deck": ["deck"],
    "deck+context": ["deck", "context"],
    "deck+skill+context": ["deck", "skill", "context"],
}

# (a, b, what the comparison answers); the delta is log_loss(a) - log_loss(b), negative = a better
COMPARISONS = [
    ("deck+skill+context", "skill+context", "Do cards add anything once skill and context are known?"),
    ("deck+context", "context", "Do cards add anything with no skill information?"),
    ("skill+context", "context", "Does the skill proxy help? (inflated if it leaks)"),
]


@dataclass
class StudyConfig:
    parquet: str
    out_dir: str
    seed: int = 0
    fracs: tuple[float, float, float] = (0.70, 0.15, 0.15)
    n_boot: int = 300
    high_volume_min_games: int = 100
    min_card_games: int = 50
    n_splits: int = 40


def run(cfg: StudyConfig, cols: ColumnMap = ColumnMap()) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg.parquet)
    meta = ds.meta
    if not skill_available(meta, cols):
        raise ValueError(f"Column {cols.skill_win_rate!r} not found; the skill study needs it.")
    y = meta[cols.won].to_numpy(dtype=int)
    fs = build_feature_table(ds, cols, include_skill=True)
    card_names = [c[len(DECK_PREFIX):] for c in ds.deck_cols]
    draft_ids = meta[cols.draft_id].to_numpy()

    split = time_split(meta, cols.draft_id, cols.draft_time, cfg.fracs)
    assert_valid_split(meta, cols.draft_id, cols.draft_time, split)
    slices = {name: fs.X[:, fs.columns(groups)] for name, groups in FEATURE_SETS.items()}

    n_bucket = meta[cols.skill_n_games] if cols.skill_n_games in meta.columns else pd.Series(np.nan, index=meta.index)
    populations = {"all players": np.ones(len(meta), dtype=bool)}
    if n_bucket.notna().any():
        populations[f"players with >= {cfg.high_volume_min_games} games"] = (
            n_bucket >= cfg.high_volume_min_games
        ).to_numpy()

    # ---- how much of the data sits where the skill proxy is leak-prone?
    bucket_tbl = (
        meta.assign(_won=y)
        .groupby(cols.skill_n_games, dropna=False)
        .agg(games=("_won", "size"), drafts=(cols.draft_id, "nunique"), win_rate=("_won", "mean"))
        .reset_index()
    )
    bucket_tbl["share_of_games"] = bucket_tbl["games"] / len(meta)
    bucket_tbl.to_csv(out / "volume_buckets.csv", index=False)

    metric_rows, delta_rows, noise_rows, half_rows = [], [], [], []
    for pop, mask in populations.items():
        tr, va, te = (split[k][mask[split[k]]] for k in ("train", "val", "test"))
        preds: dict[tuple[str, str], np.ndarray] = {}
        const = ConstantBaseline().fit(None, y[tr], None, None, None, None)
        p_const = const.predict(slices["context"][te], None)
        metric_rows.append({"population": pop, "feature_set": "(none)", "model": "const", **metrics(y[te], p_const)})
        for set_name, X in slices.items():
            for model in (LogisticModel(), LGBMModel(seed=cfg.seed)):
                model.fit(X[tr], y[tr], X[va], y[va], None, None)
                p = model.predict(X[te], None)
                preds[(set_name, model.name)] = p
                metric_rows.append({"population": pop, "feature_set": set_name, "model": model.name, **metrics(y[te], p)})
        groups_te = draft_ids[te]
        for model_name in ("logreg", "lightgbm"):
            for a, b, question in COMPARISONS:
                d = cluster_bootstrap_delta(
                    y[te], preds[(a, model_name)], preds[(b, model_name)], groups_te, cfg.n_boot, cfg.seed
                )
                delta_rows.append({"population": pop, "model": model_name, "a": a, "b": b, "question": question, **d})

        # ---- are per-card effects distinguishable from noise?
        rows = np.flatnonzero(mask)
        xs = slices["skill+context"][rows]
        sc = MaxAbsScaler().fit(xs)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(xs), y[rows])
        p_skill = lr.predict_proba(sc.transform(xs))[:, 1]
        deck = ds.deck[rows]
        clusters = draft_ids[rows]
        slug = "all" if pop == "all players" else f"n{cfg.high_volume_min_games}plus"
        for label, resid in (("raw", y[rows] - y[rows].mean()), ("skill_adjusted", y[rows] - p_skill)):
            eff = card_effects(deck, resid, clusters, card_names, outcome=y[rows], min_games=cfg.min_card_games)
            eff.to_csv(out / f"card_effects_{slug}_{label}.csv", index=False)
            noise_rows.append({"population": pop, "adjustment": label, **noise_check(eff)})
            half_rows.append(
                {
                    "population": pop,
                    "adjustment": label,
                    **split_half_stability(deck, resid, clusters, cfg.n_splits, cfg.seed, min_games=30),
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    deltas_df = pd.DataFrame(delta_rows)
    noise_df = pd.DataFrame(noise_rows)
    half_df = pd.DataFrame(half_rows)
    metrics_df.to_csv(out / "study_metrics.csv", index=False)
    deltas_df.to_csv(out / "study_deltas.csv", index=False)
    plot_study_deltas(deltas_df, str(out / "study_deltas.png"))
    noise_df.to_csv(out / "card_noise_check.csv", index=False)
    half_df.to_csv(out / "card_split_half.csv", index=False)

    info = {
        "n_games": int(len(meta)),
        "n_drafts": int(meta[cols.draft_id].nunique()),
        "first_draft": str(meta[cols.draft_time].min()),
        "last_draft": str(meta[cols.draft_time].max()),
        "populations": {k: int(v.sum()) for k, v in populations.items()},
        "config": asdict(cfg),
    }
    (out / "study_info.json").write_text(json.dumps(info, indent=2, default=str))

    compact = metrics_df[["population", "feature_set", "model", "n", "log_loss", "auc"]].copy()
    md = [
        "# Skill-controlled study",
        "",
        f"{info['n_games']:,} games, {info['n_drafts']:,} drafts, {info['first_draft'][:10]} to {info['last_draft'][:10]}. "
        "Splits are by draft and time (test = latest drafts).",
        "",
        "**Read the numbers with the leak in mind.** The skill proxy may include the predicted game itself, "
        "so any model using it is optimistic, especially for low-volume players. The trustworthy comparisons are "
        "the *differences* below, and the high-volume population where the leak is small.",
        "",
        "## Games by player-volume bucket",
        _md_table(bucket_tbl, "{:.3f}"),
        "",
        "## Held-out test metrics (lower log loss is better)",
        _md_table(compact, "{:.4f}"),
        "",
        "## What each block adds (log-loss difference a - b, 95% draft-clustered interval; negative = a better)",
        "![What each block adds](study_deltas.png)",
        "",
        _md_table(deltas_df.drop(columns="question"), "{:.5f}"),
        "",
        "## Do per-card effects look like noise?",
        "If no card matters, the z-score spread (`sd_z`) is near 1 and about 4.6% of cards exceed |z| = 2.",
        _md_table(noise_df, "{:.3f}"),
        "",
        "## Do card effects replicate across random halves of the drafts?",
        "Rank correlation near 0 means the card ranking does not replicate (noise); clearly positive means real effects.",
        _md_table(half_df, "{:.3f}"),
        "",
        "Per-card tables: `card_effects_*_raw.csv` and `card_effects_*_skill_adjusted.csv` (effect = change in win "
        "probability when the card is in the deck; `testable` marks cards with enough games on both sides).",
    ]
    (out / "skill_study.md").write_text("\n".join(md) + "\n")
    return {"metrics": metrics_df, "deltas": deltas_df, "noise": noise_df, "half": half_df, "info": info, "out_dir": str(out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default="results/skill_study")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--high-volume-min-games", type=int, default=100)
    a = ap.parse_args()
    res = run(StudyConfig(a.parquet, a.out, a.seed, n_boot=a.n_boot, high_volume_min_games=a.high_volume_min_games))
    print((Path(res["out_dir"]) / "skill_study.md").read_text())


if __name__ == "__main__":
    main()
