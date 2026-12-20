"""Stage 0: deck composition (+ light context) -> win probability.

Run on the prepared Parquet:

    python -m mtgwin.stage0 --parquet data/game.parquet --out results/stage0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ColumnMap
from .evaluate import (
    calibration_table,
    cluster_bootstrap_delta,
    deck_level,
    metrics,
    plot_calibration,
    plot_weekly,
    weekly_log_loss,
)
from .features import build_features, load_dataset
from .models import ConstantBaseline, GroupMeanBaseline, LGBMModel, LogisticModel
from .splits import assert_valid_split, holdout_tail, time_split, walk_forward_folds


@dataclass
class Stage0Config:
    parquet: str
    out_dir: str
    seed: int = 0
    fracs: tuple[float, float, float] = (0.70, 0.15, 0.15)
    walk_forward: int = 0
    min_deck_games: int = 8
    n_boot: int = 500


def _fit_all(X, y, meta, tr, va, cols: ColumnMap, seed: int) -> dict:
    models = [ConstantBaseline()]
    if cols.main_colors and cols.main_colors in meta.columns:
        models.append(GroupMeanBaseline(cols.main_colors))
    models += [LogisticModel(), LGBMModel(seed=seed)]
    fitted = {}
    for m in models:
        m.fit(X[tr], y[tr], X[va], y[va], meta.iloc[tr], meta.iloc[va])
        fitted[m.name] = m
    return fitted


def _predict_all(fitted: dict, X, meta, idx) -> dict[str, np.ndarray]:
    return {name: m.predict(X[idx], meta.iloc[idx]) for name, m in fitted.items()}


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(cfg: Stage0Config, cols: ColumnMap = ColumnMap()) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg.parquet)
    meta = ds.meta
    y = meta[cols.won].to_numpy(dtype=int)
    X, names = build_features(ds, cols)

    split = time_split(meta, cols.draft_id, cols.draft_time, cfg.fracs)
    assert_valid_split(meta, cols.draft_id, cols.draft_time, split)
    tr, va, te = split["train"], split["val"], split["test"]

    fitted = _fit_all(X, y, meta, tr, va, cols, cfg.seed)
    preds_te = _predict_all(fitted, X, meta, te)
    preds_va = _predict_all(fitted, X, meta, va)
    y_te, y_va = y[te], y[va]
    meta_te = meta.iloc[te].reset_index(drop=True)

    # ---- headline metrics
    rows = []
    for name in fitted:
        rows.append({"model": name, "split": "val", **metrics(y_va, preds_va[name])})
        rows.append({"model": name, "split": "test", **metrics(y_te, preds_te[name])})
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out / "metrics.csv", index=False)
    test_df = metrics_df[metrics_df["split"] == "test"].drop(columns="split")

    # ---- uncertainty: clustered (by draft) bootstrap of log-loss differences
    groups_te = meta_te[cols.draft_id].to_numpy()
    comps = [(m, "const") for m in fitted if m != "const"]
    if "logreg" in fitted and "lightgbm" in fitted:
        comps.append(("lightgbm", "logreg"))
    delta_rows = []
    for a, b in comps:
        d = cluster_bootstrap_delta(y_te, preds_te[a], preds_te[b], groups_te, cfg.n_boot, cfg.seed)
        delta_rows.append({"a": a, "b": b, **d})
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(out / "log_loss_deltas.csv", index=False)

    # ---- calibration
    tables = {n: calibration_table(y_te, p) for n, p in preds_te.items() if n != "const"}
    for n, t in tables.items():
        t.to_csv(out / f"calibration_{n}.csv", index=False)
    plot_calibration(tables, str(out / "calibration.png"), "Calibration on held-out later drafts")

    # ---- drift view
    weekly = weekly_log_loss(meta_te, y_te, preds_te, cols.draft_time)
    weekly.to_csv(out / "weekly_log_loss.csv", index=False)
    plot_weekly(weekly, str(out / "weekly_log_loss.png"), "Held-out log loss by week")

    # ---- deck-level view
    deck_rows, quint = [], {}
    for n, p in preds_te.items():
        decks, summ, q = deck_level(meta_te, y_te, p, cols.draft_id, cols.build_index, cfg.min_deck_games)
        deck_rows.append({"model": n, **summ})
        quint[n] = q
        decks.to_csv(out / f"decks_{n}.csv", index=False)
    deck_summary = pd.DataFrame(deck_rows)
    deck_summary.to_csv(out / "deck_level_summary.csv", index=False)

    best = min((n for n in fitted if n != "const"), key=lambda n: fitted[n].val_log_loss if hasattr(fitted[n], "val_log_loss") else 9)
    if not quint[best].empty:
        quint[best].to_csv(out / f"deck_quantiles_{best}.csv", index=False)

    # ---- interpretability: sanity-check the learned cards
    if "logreg" in fitted:
        fitted["logreg"].coefficients(names).to_csv(out / "logreg_coefficients.csv", index=False)
    if "lightgbm" in fitted:
        fitted["lightgbm"].importances(names).to_csv(out / "lightgbm_importance.csv", index=False)

    # ---- optional walk-forward robustness check
    wf_df = None
    if cfg.walk_forward > 0:
        wf_rows = []
        for k, fold in enumerate(walk_forward_folds(meta, cols.draft_id, cols.draft_time, cfg.walk_forward)):
            ftr, fva = holdout_tail(meta, fold["train"], cols.draft_id, cols.draft_time, 0.15)
            f_fitted = _fit_all(X, y, meta, ftr, fva, cols, cfg.seed)
            f_preds = _predict_all(f_fitted, X, meta, fold["test"])
            for n, p in f_preds.items():
                wf_rows.append({"fold": k, "model": n, **metrics(y[fold["test"]], p)})
        wf_df = pd.DataFrame(wf_rows)
        wf_df.to_csv(out / "walk_forward_metrics.csv", index=False)

    # ---- summary
    info = {
        "n_games": int(len(meta)),
        "n_drafts": int(meta[cols.draft_id].nunique()),
        "n_cards": len(ds.deck_cols),
        "split_games": {k: int(len(v)) for k, v in split.items()},
        "logreg_C": getattr(fitted.get("logreg"), "C", None),
        "lightgbm_best_iteration": getattr(fitted.get("lightgbm"), "best_iteration", None),
        "config": asdict(cfg),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    md = [
        "# Stage 0 results (deck composition -> win probability)",
        "",
        f"Games: {info['n_games']:,} across {info['n_drafts']:,} drafts, {info['n_cards']} cards. "
        f"Split by draft and time: train {info['split_games']['train']:,} / val {info['split_games']['val']:,} / "
        f"test {info['split_games']['test']:,} games (test drafts are the latest).",
        "",
        "## Held-out test metrics",
        _md_table(test_df.reset_index(drop=True)),
        "",
        "## Log-loss difference with 95% draft-clustered bootstrap interval (negative = first model better)",
        _md_table(deltas, "{:.5f}"),
        "",
        f"## Deck-level check (decks with at least {cfg.min_deck_games} test games)",
        _md_table(deck_summary),
        "",
        "Figures: `calibration.png`, `weekly_log_loss.png`. Per-card sanity checks: "
        "`logreg_coefficients.csv`, `lightgbm_importance.csv`.",
    ]
    if wf_df is not None:
        wf_mean = wf_df.groupby("model", as_index=False).mean(numeric_only=True).drop(columns="fold")
        wf_mean["n"] = wf_mean["n"].round().astype(int)
        md += ["", "## Walk-forward folds (mean over folds)", _md_table(wf_mean)]
    (out / "summary.md").write_text("\n".join(md) + "\n")

    return {"metrics": metrics_df, "deltas": deltas, "deck_summary": deck_summary, "info": info, "out_dir": str(out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default="results/stage0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--walk-forward", type=int, default=0, help="number of expanding-window folds (0 = skip)")
    ap.add_argument("--min-deck-games", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    res = run(Stage0Config(a.parquet, a.out, a.seed, walk_forward=a.walk_forward,
                           min_deck_games=a.min_deck_games, n_boot=a.n_boot))
    print((Path(res["out_dir"]) / "summary.md").read_text())


if __name__ == "__main__":
    main()
