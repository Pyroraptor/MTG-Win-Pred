"""Which deck features go with longer or shorter games?

Descriptive, on all games (the held-out predictive check is in stage2_check.py). Everything here is an
association: card and colour choices travel together (archetypes), and the opposing deck is unseen.

  * per-feature effect: change in game length (turns) per +1 SD of a deck-level feature, with draft-clustered
    bootstrap intervals, and whether it replicates from the earlier 70% of drafts to the later 30%
  * a small joint model of ~12 interpretable features (so collinear counts don't trade places)
  * per-card effects with the same noise and split-half checks used for wins

    python -m mtgwin.length_drivers --src game_data.csv.gz --expansion TRK --event-type TradDraft \
        --parquet data/game.parquet --attributes data/card_attributes.csv --out results/length_drivers
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from .attributes import align_attributes, deck_aggregates, load_attributes  # noqa: E402
from .config import DECK_PREFIX, ColumnMap  # noqa: E402
from .diagnostics import card_effects, noise_check, split_half_stability  # noqa: E402
from .evaluate import AXIS, GRID, INK, SECONDARY, SURFACE, _style_axes  # noqa: E402
from .features import load_dataset  # noqa: E402
from .splits import draft_starts  # noqa: E402
from .stage0 import _md_table  # noqa: E402
from .stage2_check import load_turns  # noqa: E402

LONGER, SHORTER, NEUTRAL = "#f47230", "#257de0", "#9c9c9c"
JOINT = ["attr_n_lands", "attr_avg_mv", "noncreature_spells", "attr_n_enchantment",
         "attr_n_artifact", "attr_n_colors", "attr_top_color_share", "attr_avg_power", "attr_avg_toughness",
         "attr_n_multicolor", "rare_plus"]


COLOUR = {"W": "white", "U": "blue", "B": "black", "R": "red", "G": "green"}


def label(name: str) -> str:
    if name.startswith("attr_n_color_") and name[-1] in COLOUR:
        return f"# {COLOUR[name[-1]]} cards"
    return name.replace("attr_", "").replace("n_", "# ", 1).replace("_", " ")


def _cluster_sums(F: np.ndarray, y: np.ndarray, codes: np.ndarray, k: int):
    """Per-cluster sums needed for slopes: n, sum x, sum y, sum xy, sum xx."""
    n = np.bincount(codes, minlength=k).astype(float)
    sy = np.bincount(codes, weights=y, minlength=k)
    sx = np.column_stack([np.bincount(codes, weights=F[:, j], minlength=k) for j in range(F.shape[1])])
    sxy = np.column_stack([np.bincount(codes, weights=F[:, j] * y, minlength=k) for j in range(F.shape[1])])
    sxx = np.column_stack([np.bincount(codes, weights=F[:, j] ** 2, minlength=k) for j in range(F.shape[1])])
    return n, sy, sx, sxy, sxx


def _slopes_from_sums(w, n, sy, sx, sxy, sxx, sd) -> np.ndarray:
    """Slope of y on each standardized feature from (weighted) cluster sums; w = cluster weights."""
    N, Sy = (w @ n)[:, None], (w @ sy)[:, None]
    Sx, Sxy, Sxx = w @ sx, w @ sxy, w @ sxx
    cov = Sxy - Sx * Sy / N
    var = Sxx - Sx**2 / N
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, cov / var, np.nan) * sd


def feature_effects(F: pd.DataFrame, y: np.ndarray, clusters, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    codes, uniq = pd.factorize(pd.Series(np.asarray(clusters)))
    k = len(uniq)
    X = F.to_numpy(dtype=float)
    sd = X.std(axis=0)
    sums = _cluster_sums(X, y, codes, k)
    point = _slopes_from_sums(np.ones((1, k)), *sums, sd)[0]
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)]).astype(float)
    boots = _slopes_from_sums(W, *sums, sd)
    return pd.DataFrame({"feature": F.columns, "mean": X.mean(axis=0), "sd": sd, "turns_per_sd": point,
                         "ci_lo": np.nanpercentile(boots, 2.5, axis=0), "ci_hi": np.nanpercentile(boots, 97.5, axis=0)})


def joint_model(F: pd.DataFrame, y: np.ndarray, clusters, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """OLS of length on standardized features, with draft-clustered bootstrap intervals."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(clusters)))
    k = len(uniq)
    X = F.to_numpy(dtype=float)
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    p = Z1.shape[1]
    XtX = np.zeros((k, p, p))
    Xty = np.zeros((k, p))
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(k + 1))
    for c in range(k):
        rows = order[bounds[c]:bounds[c + 1]]
        zc = Z1[rows]
        XtX[c] = zc.T @ zc
        Xty[c] = zc.T @ y[rows]
    beta = np.linalg.solve(XtX.sum(0) + 1e-9 * np.eye(p), Xty.sum(0))[1:]
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, p - 1))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        boots[b] = np.linalg.solve(np.tensordot(w, XtX, 1) + 1e-9 * np.eye(p), w @ Xty)[1:]
    return pd.DataFrame({"feature": F.columns, "turns_per_sd": beta, "ci_lo": np.percentile(boots, 2.5, axis=0),
                         "ci_hi": np.percentile(boots, 97.5, axis=0)})


def plot_effects(df: pd.DataFrame, path: str, title: str, xlabel: str, value="turns_per_sd", name_col="label") -> None:
    d = df.sort_values(value).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(d) + 1.6), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    ax.grid(False, axis="y")
    for i, r in d.iterrows():
        sig = (r.ci_lo > 0) or (r.ci_hi < 0)
        c = (LONGER if r[value] > 0 else SHORTER) if sig else NEUTRAL
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=c, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(r[value], i, "o", color=c, ms=5.5, mec=SURFACE, mew=1.2, zorder=3)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d[name_col], fontsize=8.5, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=SECONDARY)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)
    ax.text(0.99, 0.01, "orange: longer games   blue: shorter   gray: interval includes 0", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=SECONDARY)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


SIMPLE = {
    "attr_avg_mv": ("Average mana value", "{:.2f}"),
    "attr_n_lands": ("Lands", "{:.1f}"),
    "noncreature_spells": ("Instants + sorceries", "{:.1f} cards"),
    "attr_top_color_share": ("Concentration in main colour", "{:.2f}"),
    "attr_n_color_R": ("Red cards", "{:.1f} cards"),
    "attr_n_color_W": ("White cards", "{:.1f} cards"),
    "attr_n_color_B": ("Black cards", "{:.1f} cards"),
    "attr_n_color_G": ("Green cards", "{:.1f} cards"),
    "attr_n_color_U": ("Blue cards", "{:.1f} cards"),
}


def plot_simple(alone: pd.DataFrame, joint: pd.DataFrame, path: str) -> pd.DataFrame:
    """Nine non-overlapping features; effect on its own and with the other eight held fixed."""
    a = alone.set_index("feature")
    j = joint.set_index("feature")
    d = pd.DataFrame({k: {"label": f"{SIMPLE[k][0]} (1 SD = {SIMPLE[k][1].format(a.loc[k, 'sd'])})",
                          "alone": a.loc[k, "turns_per_sd"], "alone_lo": a.loc[k, "ci_lo"], "alone_hi": a.loc[k, "ci_hi"],
                          "joint": j.loc[k, "turns_per_sd"], "joint_lo": j.loc[k, "ci_lo"], "joint_hi": j.loc[k, "ci_hi"]}
                      for k in SIMPLE if k in a.index and k in j.index}).T
    for c in d.columns[1:]:
        d[c] = d[c].astype(float)
    d = d.sort_values("joint").reset_index()
    d = d.rename(columns={"index": "feature"})
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(d) + 2.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    ax.grid(False, axis="y")
    off = 0.16
    for i, r in d.iterrows():
        ax.plot([r.alone_lo, r.alone_hi], [i + off, i + off], color=SHORTER, lw=1.5, solid_capstyle="round", zorder=2)
        ax.plot(r.alone, i + off, "s", color=SHORTER, ms=5.5, mec=SURFACE, mew=1.2, zorder=3)
        ax.plot([r.joint_lo, r.joint_hi], [i - off, i - off], color=LONGER, lw=1.5, solid_capstyle="round", zorder=2)
        ax.plot(r.joint, i - off, "o", color=LONGER, ms=6, mec=SURFACE, mew=1.2, zorder=3)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["label"], fontsize=8.5, color=INK)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlabel("Turns of game length per +1 SD of the feature (95% draft-clustered interval)", fontsize=9, color=SECONDARY)
    ax.set_title("What goes with longer games: nine deck features", fontsize=11, color=INK, loc="left", pad=10)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=SHORTER, marker="s", lw=1.5, ms=5.5, label="on its own"),
                        Line2D([], [], color=LONGER, marker="o", lw=1.5, ms=6, label="with the other eight held fixed")],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return d


def run(src, expansion, event_type, parquet, attributes, out_dir, seed=0, n_boot=1000) -> dict:
    cols = ColumnMap()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(parquet)
    meta = ds.meta
    turns = load_turns(src, cols, expansion, event_type)
    if len(turns) != len(meta) or not (turns.draft_id.to_numpy() == meta[cols.draft_id].to_numpy()).all() or not (
        turns.game_number.to_numpy() == meta[cols.game_number].to_numpy()
    ).all():
        raise ValueError("num_turns rows are not aligned with the prepared games")
    T = turns["num_turns"].to_numpy(dtype=float)
    ok = ~np.isnan(T)
    aligned, _ = align_attributes(ds.deck_cols, load_attributes(attributes), ds.deck)
    F = deck_aggregates(ds.deck, aligned).astype(float)
    F["noncreature_spells"] = F["attr_n_instant"] + F["attr_n_sorcery"]
    F["rare_plus"] = F["attr_n_rare"] + F["attr_n_mythic"]
    F = F.loc[:, F.std() > 0]
    clusters = meta[cols.draft_id].to_numpy()

    eff = feature_effects(F[ok], T[ok], clusters[ok], n_boot, seed)
    # replication: earlier 70% of drafts vs later 30%
    starts = draft_starts(meta, cols.draft_id, cols.draft_time)
    early_ids = set(starts.index[: int(len(starts) * 0.7)])
    early = meta[cols.draft_id].isin(early_ids).to_numpy() & ok
    late = (~meta[cols.draft_id].isin(early_ids).to_numpy()) & ok
    e_early = feature_effects(F[early], T[early], clusters[early], 200, seed).set_index("feature")["turns_per_sd"]
    e_late = feature_effects(F[late], T[late], clusters[late], 200, seed).set_index("feature")["turns_per_sd"]
    eff["early_70pct"] = eff.feature.map(e_early)
    eff["late_30pct"] = eff.feature.map(e_late)
    eff["label"] = eff.feature.map(label)
    eff = eff.sort_values("turns_per_sd", key=np.abs, ascending=False).reset_index(drop=True)
    eff.to_csv(out / "feature_effects.csv", index=False)
    both = eff.dropna(subset=["early_70pct", "late_30pct"])
    rep = {"features": int(len(both)), "spearman_early_vs_late": float(spearmanr(both.early_70pct, both.late_30pct).statistic),
           "sign_agreement": float((np.sign(both.early_70pct) == np.sign(both.late_30pct)).mean())}
    plot_effects(eff, str(out / "feature_effects.png"), "Deck features and game length (all deck-level attributes)",
                 "Turns of game length per +1 SD of the feature (95% draft-clustered interval)")

    joint = joint_model(F.loc[ok, [c for c in JOINT if c in F.columns]], T[ok], clusters[ok], 500, seed)
    joint["label"] = joint.feature.map(label)
    joint.to_csv(out / "joint_model.csv", index=False)

    simple_cols = [c for c in SIMPLE if c in F.columns]
    joint_simple = joint_model(F.loc[ok, simple_cols], T[ok], clusters[ok], 500, seed)
    simple_tbl = plot_simple(eff, joint_simple, str(out / "feature_effects_simple.png"))
    simple_tbl.to_csv(out / "feature_effects_simple.csv", index=False)
    max_corr = float(F[simple_cols].corr().abs().where(~np.eye(len(simple_cols), dtype=bool)).max().max())

    names = [c[len(DECK_PREFIX):] for c in ds.deck_cols]
    resid = T[ok] - T[ok].mean()
    ce = card_effects(ds.deck[np.flatnonzero(ok)], resid, clusters[ok], names, outcome=T[ok], min_games=100)
    ce = ce.rename(columns={"effect": "turns_effect", "win_rate_with_card": "mean_turns_with_card"})
    ce.to_csv(out / "card_effects_length.csv", index=False)
    nz = noise_check(ce)
    sh = split_half_stability(ds.deck[np.flatnonzero(ok)], resid, clusters[ok], 40, seed, min_games=30)
    # how much of the card ranking is just colour and curve? Remove those from length first and repeat the checks.
    adj_cols = ["attr_n_color_W", "attr_n_color_U", "attr_n_color_B", "attr_n_color_R", "attr_n_color_G", "attr_avg_mv", "attr_n_lands"]
    A = np.column_stack([np.ones(ok.sum()), F.loc[ok, [c for c in adj_cols if c in F.columns]].to_numpy()])
    coef, *_ = np.linalg.lstsq(A, T[ok], rcond=None)
    resid_adj = T[ok] - A @ coef
    ce_adj = card_effects(ds.deck[np.flatnonzero(ok)], resid_adj, clusters[ok], names, outcome=T[ok], min_games=100)
    ce_adj = ce_adj.rename(columns={"effect": "turns_effect_adjusted", "win_rate_with_card": "mean_turns_with_card"})
    ce_adj.to_csv(out / "card_effects_length_adjusted.csv", index=False)
    nz_adj = noise_check(ce_adj)
    sh_adj = split_half_stability(ds.deck[np.flatnonzero(ok)], resid_adj, clusters[ok], 40, seed, min_games=30)
    r2_adj = 1 - resid_adj.var() / T[ok].var()
    t = ce[ce.testable].copy()
    t["ci_lo"], t["ci_hi"] = t.turns_effect - 1.96 * t.se, t.turns_effect + 1.96 * t.se
    top = pd.concat([t.sort_values("turns_effect").head(10), t.sort_values("turns_effect").tail(10)])
    top["label"] = top.card
    plot_effects(top, str(out / "card_effects_extremes.png"), "Ten cards each way: game length with vs without the card",
                 "Turns, difference in mean game length (95% draft-clustered interval)", value="turns_effect")

    md = ["# What goes with game length?", "", "Associations only (descriptive, all games). Archetypes bundle features together, and the opposing deck is unseen.",
          "", "## Nine deck features, simplified",
          f"Largest correlation between any two of these features: {max_corr:.2f}.", "![simple](feature_effects_simple.png)", "",
          "## All deck-level features, one at a time", "![feature effects](feature_effects.png)", "",
          _md_table(eff[["feature", "mean", "sd", "turns_per_sd", "ci_lo", "ci_hi", "early_70pct", "late_30pct"]], "{:.3f}"), "",
          f"Replication, earlier 70% of drafts vs later 30%: Spearman {rep['spearman_early_vs_late']:.2f}, "
          f"same sign for {rep['sign_agreement']:.0%} of {rep['features']} features.", "",
          f"## Joint model of {len(joint)} interpretable features (turns per +1 SD, holding the others fixed)",
          _md_table(joint[["feature", "turns_per_sd", "ci_lo", "ci_hi"]], "{:.3f}"), "",
          "## Per-card effects on length", f"Noise check (if no card mattered, sd_z is about 1): {nz}", "", f"Split-half replication of the card ranking: {sh}", "",
          "## Same, after removing deck colour mix, average mana value and land count from length",
          f"In-sample R2 of that adjustment: {r2_adj:.3f}", f"Noise check: {nz_adj}", f"Split-half replication: {sh_adj}", "",
          "![card extremes](card_effects_extremes.png)", "",
          _md_table(t.sort_values("turns_effect")[["card", "games_with_card", "mean_turns_with_card", "turns_effect", "se", "z"]].head(10), "{:.3f}"), "",
          _md_table(t.sort_values("turns_effect", ascending=False)[["card", "games_with_card", "mean_turns_with_card", "turns_effect", "se", "z"]].head(10), "{:.3f}")]
    (out / "length_drivers.md").write_text("\n".join(md) + "\n")
    return {"effects": eff, "joint": joint, "noise": nz, "split_half": sh, "replication": rep,
            "noise_adjusted": nz_adj, "split_half_adjusted": sh_adj, "r2_adjustment": float(r2_adj)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--expansion")
    ap.add_argument("--event-type")
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--attributes", required=True)
    ap.add_argument("--out", default="results/length_drivers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    run(a.src, a.expansion, a.event_type, a.parquet, a.attributes, a.out, a.seed, a.n_boot)
    print((Path(a.out) / "length_drivers.md").read_text())


if __name__ == "__main__":
    main()
