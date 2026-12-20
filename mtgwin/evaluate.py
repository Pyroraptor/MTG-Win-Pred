"""Metrics, calibration, deck-level checks, clustered bootstrap, and plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402

EPS = 1e-6

# Plot styling: fixed categorical slots per model, recessive chrome.
INK, SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
MODEL_STYLE = {
    "colors_shrunk": {"color": "#257de0", "marker": "o", "label": "Color-pair win rate"},
    "logreg": {"color": "#f47230", "marker": "s", "label": "Logistic regression"},
    "lightgbm": {"color": "#00b894", "marker": "^", "label": "LightGBM"},
    "const": {"color": "#9c9c9c", "marker": None, "label": "Overall win rate"},
}


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Equal-mass bins of predicted probability vs observed win rate."""
    y, p = np.asarray(y, dtype=float), _clip(p)
    order = np.argsort(p, kind="stable")
    rows = []
    for i, idx in enumerate(np.array_split(order, bins)):
        if len(idx) == 0:
            continue
        rows.append({"bin": i, "n": len(idx), "mean_pred": p[idx].mean(), "obs_rate": y[idx].mean()})
    return pd.DataFrame(rows)


def ece(y, p, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t["n"] * (t["mean_pred"] - t["obs_rate"]).abs()).sum() / t["n"].sum())


def metrics(y, p) -> dict:
    y, p = np.asarray(y, dtype=int), _clip(p)
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 and np.ptp(p) > 0 else float("nan")
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "mean_pred": float(p.mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(auc),
        "ece": ece(y, p),
    }


def weekly_log_loss(meta: pd.DataFrame, y, preds: dict[str, np.ndarray], time_col: str) -> pd.DataFrame:
    """Log loss per calendar week for each model: a quick drift view."""
    week = pd.to_datetime(meta[time_col]).dt.to_period("W").dt.start_time.to_numpy()
    y = np.asarray(y, dtype=int)
    rows = []
    for w in np.unique(week):
        m = week == w
        row = {"week": pd.Timestamp(w), "n": int(m.sum())}
        for name, p in preds.items():
            row[name] = float(log_loss(y[m], _clip(p[m]), labels=[0, 1]))
        rows.append(row)
    return pd.DataFrame(rows)


def _weighted_corr(x, y, w) -> float:
    x, y, w = (np.asarray(a, dtype=float) for a in (x, y, w))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    sx = np.sqrt(np.average((x - mx) ** 2, weights=w))
    sy = np.sqrt(np.average((y - my) ** 2, weights=w))
    return float(cov / (sx * sy)) if sx > 1e-12 and sy > 1e-12 else float("nan")


def deck_level(
    meta: pd.DataFrame, y, p, id_col: str, build_col: str | None, min_games: int = 8, groups: int = 5
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Aggregate games to decks; compare predicted vs observed deck win rate.

    A deck's observed rate over ~10-20 games is noisy (binomial), so expect modest
    correlations even from a perfect model; the quantile table is the clearer view.
    """
    df = pd.DataFrame({"draft_id": meta[id_col].to_numpy(), "y": np.asarray(y, float), "p": np.asarray(p, float)})
    keys = ["draft_id"]
    if build_col and build_col in meta.columns:
        df["build"] = meta[build_col].to_numpy()
        keys.append("build")
    decks = (
        df.groupby(keys, observed=True)
        .agg(n_games=("y", "size"), obs_win_rate=("y", "mean"), pred_win_rate=("p", "mean"))
        .reset_index()
    )
    decks = decks[decks["n_games"] >= min_games].reset_index(drop=True)
    summary = {"n_decks": int(len(decks)), "min_games": int(min_games)}
    if len(decks) < groups * 2:
        summary.update(weighted_corr=float("nan"), weighted_mae=float("nan"))
        return decks, summary, pd.DataFrame()
    w = decks["n_games"]
    summary["weighted_corr"] = _weighted_corr(decks["pred_win_rate"], decks["obs_win_rate"], w)
    summary["weighted_mae"] = float(np.average((decks["pred_win_rate"] - decks["obs_win_rate"]).abs(), weights=w))
    decks["pred_group"] = pd.qcut(decks["pred_win_rate"], groups, labels=False, duplicates="drop")
    q = (
        decks.groupby("pred_group")
        .apply(
            lambda g: pd.Series(
                {
                    "n_decks": len(g),
                    "n_games": int(g["n_games"].sum()),
                    "mean_pred": np.average(g["pred_win_rate"], weights=g["n_games"]),
                    "obs_rate": np.average(g["obs_win_rate"], weights=g["n_games"]),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return decks, summary, q


def cluster_bootstrap_delta(y, p_a, p_b, groups, n_boot: int = 500, seed: int = 0) -> dict:
    """Mean per-game log-loss difference (a - b) with a bootstrap over drafts.

    Negative means model a is better. Resampling whole drafts respects the fact
    that games within a draft are correlated, so the interval is honest.
    """
    y = np.asarray(y, dtype=float)
    pa, pb = _clip(p_a), _clip(p_b)
    la = -(y * np.log(pa) + (1 - y) * np.log(1 - pa))
    lb = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    codes, uniq = pd.factorize(pd.Series(np.asarray(groups)))
    g = len(uniq)
    d = np.bincount(codes, weights=la - lb, minlength=g)
    n = np.bincount(codes, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, g, g)
        boots[b] = d[idx].sum() / n[idx].sum()
    return {
        "delta_log_loss": float(d.sum() / n.sum()),
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
    }


# ----------------------------------------------------------------------------- plots


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_calibration(tables: dict[str, pd.DataFrame], path: str, title: str) -> None:
    """Reliability curves (equal-mass bins). The dashed diagonal is perfect calibration."""
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160, facecolor=SURFACE)
    lo = min(t[["mean_pred", "obs_rate"]].to_numpy().min() for t in tables.values())
    hi = max(t[["mean_pred", "obs_rate"]].to_numpy().max() for t in tables.values())
    pad = 0.02
    lo, hi = max(0.0, lo - pad), min(1.0, hi + pad)
    ax.plot([lo, hi], [lo, hi], color=AXIS, linewidth=1.2, linestyle="--", zorder=1)
    for name, t in tables.items():
        st = MODEL_STYLE.get(name, {"color": SECONDARY, "marker": "o", "label": name})
        ax.plot(
            t["mean_pred"], t["obs_rate"], color=st["color"], marker=st["marker"], linewidth=2.0,
            markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5, label=st["label"], zorder=3,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Predicted win probability (equal-size bins)", color=SECONDARY, fontsize=10)
    ax.set_ylabel("Observed win rate", color=SECONDARY, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    _style_axes(ax)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in leg.get_texts():
        text.set_color(SECONDARY)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_weekly(weekly: pd.DataFrame, path: str, title: str) -> None:
    """Held-out log loss by week (lower is better)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160, facecolor=SURFACE)
    for name in [c for c in weekly.columns if c not in ("week", "n")]:
        st = MODEL_STYLE.get(name, {"color": SECONDARY, "marker": "o", "label": name})
        ax.plot(
            weekly["week"], weekly[name], color=st["color"], marker=st["marker"],
            linewidth=2.0, markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5,
            linestyle="--" if name == "const" else "-", label=st["label"],
        )
    ax.set_ylabel("Log loss (lower is better)", color=SECONDARY, fontsize=10)
    ax.set_xlabel("Week starting", color=SECONDARY, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    _style_axes(ax)
    step = max(1, len(weekly) // 10)  # label only real week starts, thinned if there are many
    ax.set_xticks(weekly["week"].iloc[::step].to_numpy())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.margins(x=0.08)
    leg = ax.legend(frameon=False, fontsize=9, loc="best")
    for text in leg.get_texts():
        text.set_color(SECONDARY)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


_COMPARISON_LABELS = {
    ("deck+skill+context", "skill+context"): "Cards added to skill + context",
    ("deck+context", "context"): "Cards added to context only",
    ("skill+context", "context"): "Skill proxy added to context",
}


def plot_study_deltas(deltas: pd.DataFrame, path: str) -> None:
    """What each block adds, as log-loss change with 95% draft-clustered intervals.

    Left of zero = adding the block helps. Intervals that cross zero mean the data cannot
    tell the block from noise. One panel per player population.
    """
    pops = list(dict.fromkeys(deltas["population"]))
    fig, axes = plt.subplots(1, len(pops), figsize=(5.6 * len(pops), 3.9), dpi=160, sharex=True, sharey=True, facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    keys = list(_COMPARISON_LABELS)
    offsets = {"logreg": -0.14, "lightgbm": 0.14}
    for ax, pop in zip(axes, pops):
        sub = deltas[deltas["population"] == pop]
        for model, off in offsets.items():
            st = MODEL_STYLE[model]
            ys, xs, lo, hi = [], [], [], []
            for i, key in enumerate(keys):
                r = sub[(sub["model"] == model) & (sub["a"] == key[0]) & (sub["b"] == key[1])]
                if r.empty:
                    continue
                r = r.iloc[0]
                ys.append(i + off)
                xs.append(r["delta_log_loss"])
                lo.append(r["delta_log_loss"] - r["ci_lo"])
                hi.append(r["ci_hi"] - r["delta_log_loss"])
            ax.errorbar(
                xs, ys, xerr=[lo, hi], fmt=st["marker"], color=st["color"], ecolor=st["color"], elinewidth=2.0,
                capsize=3, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2, label=st["label"], zorder=3,
            )
        ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([_COMPARISON_LABELS[k] for k in keys], color=INK, fontsize=9)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_title(pop, color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel("Log-loss change (left of 0: adding it helps)", color=SECONDARY, fontsize=9)
        _style_axes(ax)
        ax.grid(False, axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=len(labels))
    for text in leg.get_texts():
        text.set_color(SECONDARY)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
