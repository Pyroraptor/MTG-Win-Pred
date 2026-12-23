"""Stage 1, part 2: from a decklist to P(win) by simulating opening hands and mulligans.

  1. Estimate the keep/mulligan policy by land count from the training games (no rejected hands needed; see
     mtgwin/simulate.py) and check it on held-out later drafts.
  2. Fit the hand model on real games (hand features + mulligan count + context) and average it over simulated
     hands: P(win | deck, context) = sum_m P(m | deck) * E[ P(win | hand, m, context) | kept at stage m ].
  3. Judge that deck-level estimate against context-only and the Stage 0 deck model, on held-out drafts.

    python -m mtgwin.stage1_sim --parquet data/game.parquet --hands data/hands.parquet \
        --attributes data/card_attributes.csv --out results/stage1_sim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from .attributes import align_attributes, load_attributes
from .config import ColumnMap
from .evaluate import cluster_bootstrap_delta, metrics
from .features import build_feature_table, load_dataset
from .hands import Hands, align_hands, hand_features, load_hands
from .models import LGBMModel, LogisticModel
from .simulate import (BIN_LABELS, N_BINS, N_STAGES, binned, estimate_keep_policy, final_land_distribution, land_bin,
                       land_pmf, mulligan_distribution, policy_array, sample_hands_by_lands)
from .splits import assert_valid_split, time_split
from .stage0 import _md_table

CONTEXTS = [(g, p) for g in (1, 2, 3) for p in (0, 1)]  # (game number, on_play)
MULL_COLS = ["hand_mulligans", "hand_mull_ge2"]


def _deck_key(row: sparse.csr_matrix) -> bytes:
    return row.indices.tobytes() + row.data.tobytes()


def run(parquet, hands_path, attributes, out_dir, seed=0, per_k=12, n_boot=300, hand_features_kind="full") -> dict:
    cols = ColumnMap()
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(parquet)
    meta = ds.meta
    hands = load_hands(hands_path)
    align_hands(hands, ds.deck_cols, meta)
    aligned, _ = align_attributes(ds.deck_cols, load_attributes(attributes), ds.deck)
    is_land = aligned["type_line"].fillna("").astype(str).str.contains("Land").to_numpy() & aligned["mana_value"].notna().to_numpy()
    deck_size = np.asarray(ds.deck.sum(axis=1)).ravel()
    deck_lands = np.asarray(ds.deck[:, np.flatnonzero(is_land)].sum(axis=1)).ravel()
    hf = hand_features(hands, ds.deck, aligned)
    hand_lands = hf["hand_lands"].to_numpy().astype(int)
    m_obs = np.minimum(hands.mulligans.astype(int), 2)
    y = meta[cols.won].to_numpy(dtype=int)
    draft_ids = meta[cols.draft_id].to_numpy()
    split = time_split(meta, cols.draft_id, cols.draft_time, (0.70, 0.15, 0.15))
    assert_valid_split(meta, cols.draft_id, cols.draft_time, split)
    tr, va, te = split["train"], split["val"], split["test"]

    # ---- 1. keep policy: fit on train, validate on the held-out games
    policy = estimate_keep_policy(deck_lands[tr], deck_size[tr], hand_lands[tr], m_obs[tr])
    policy.to_csv(out / "keep_policy_train.csv", index=False)
    keep = policy_array(policy)
    pb_te = binned(land_pmf(deck_lands[te].astype(float), deck_size[te].astype(float)))
    pm_te = mulligan_distribution(pb_te, keep)
    val_rows = [{"quantity": f"P(mulligans = {lbl})", "predicted": pm_te[:, i].mean(), "observed": float((m_obs[te] == i).mean())}
                for i, lbl in enumerate(["0", "1", "2+"])]
    fl = final_land_distribution(pb_te, keep).mean(axis=0)
    obs_fl = np.bincount(land_bin(hand_lands[te]), minlength=N_BINS) / len(te)
    val_rows += [{"quantity": f"final seven has {b} lands", "predicted": fl[i], "observed": obs_fl[i]} for i, b in enumerate(BIN_LABELS)]
    val_tbl = pd.DataFrame(val_rows)
    val_tbl.to_csv(out / "policy_validation.csv", index=False)
    p_ge1 = 1 - pm_te[:, 0]
    q = pd.qcut(p_ge1, 5, duplicates="drop")
    calib = pd.DataFrame({"q": q, "p": p_ge1, "obs": (m_obs[te] >= 1).astype(float)}).groupby("q", observed=True).agg(
        games=("obs", "size"), predicted=("p", "mean"), observed=("obs", "mean")).reset_index()
    calib["q"] = calib["q"].astype(str)
    calib.to_csv(out / "mulligan_calibration.csv", index=False)

    # ---- 2. hand model on real games (hand + mulligan + context), then average over simulated hands
    base = build_feature_table(ds, cols, include_skill=False)
    ctx_names = [n for n, g in zip(base.names, base.groups) if g == "context"]
    if ctx_names != ["ctx_game_2", "ctx_game_3", "ctx_on_play"]:
        raise ValueError(f"unexpected context columns {ctx_names}")
    hand_cols = [c for c in hf.columns if c not in MULL_COLS]
    if hand_features_kind == "lands":  # only land-count features: isolates what deck land count does
        hand_cols = [c for c in hand_cols if c in ("hand_lands", "hand_lands_excess", "hand_lands_ge7") or c.startswith("hand_lands_eq")]
    elif hand_features_kind != "full":
        raise ValueError("hand_features_kind must be 'full' or 'lands'")
    Xreal = sparse.hstack([sparse.csr_matrix(hf[hand_cols].to_numpy()), sparse.csr_matrix(hf[MULL_COLS].to_numpy()),
                           base.X[:, base.columns(["context"])]], format="csr")
    hand_model = LogisticModel().fit(Xreal[tr], y[tr], Xreal[va], y[va], None, None)

    eval_rows = np.concatenate([va, te])
    keys, uniq_of_row, uniq_rows = {}, {}, []
    for r in eval_rows:
        k = _deck_key(ds.deck[r])
        if k not in keys:
            keys[k] = len(uniq_rows)
            uniq_rows.append(r)
        uniq_of_row[r] = keys[k]
    n_u = len(uniq_rows)
    H, ks, owner = [], [], []
    for u, r in enumerate(uniq_rows):
        h, k = sample_hands_by_lands(ds.deck[r], is_land, per_k, rng)
        H.append(h); ks.append(k); owner.append(np.full(len(k), u))
    H, ks, owner = sparse.vstack(H, format="csr"), np.concatenate(ks), np.concatenate(owner)
    urows = np.array(uniq_rows)
    hf_sim = hand_features(Hands(None, np.zeros(H.shape[0]), H, hands.hand_cols), ds.deck[urows[owner]], aligned)
    sim_hand = sparse.csr_matrix(hf_sim[hand_cols].to_numpy())
    u_pmf = land_pmf(deck_lands[urows].astype(float), deck_size[urows].astype(float))
    w_k = u_pmf[owner, ks] / per_k  # P(k lands) shared across that deck's per_k hands with k lands
    bins_h = land_bin(ks)
    E = np.zeros((len(CONTEXTS), n_u, N_STAGES))
    for ci, (g, p) in enumerate(CONTEXTS):
        ctx = np.tile(np.array([[g == 2, g >= 3, p]], dtype=np.float32), (H.shape[0], 1))
        for m in range(N_STAGES):
            mc = np.tile(np.array([[m, m >= 2]], dtype=np.float32), (H.shape[0], 1))
            X = sparse.hstack([sim_hand, sparse.csr_matrix(mc), sparse.csr_matrix(ctx)], format="csr")
            p_h = hand_model.predict(X, None)
            a = w_k * keep[m][bins_h]
            num = np.bincount(owner, weights=a * p_h, minlength=n_u)
            den = np.bincount(owner, weights=a, minlength=n_u)
            E[ci, :, m] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

    ctx_index = {c: i for i, c in enumerate(CONTEXTS)}
    p_deck = np.full(len(meta), np.nan)
    pm_all = mulligan_distribution(binned(land_pmf(deck_lands.astype(float), deck_size.astype(float))), keep)
    for r in eval_rows:
        ci = ctx_index[(min(int(meta[cols.game_number].iloc[r]), 3), int(meta[cols.on_play].iloc[r]))]
        e = E[ci, uniq_of_row[r]]
        p_deck[r] = float(np.nansum(pm_all[r] * np.nan_to_num(e, nan=0.0)) / max(pm_all[r][~np.isnan(e)].sum(), 1e-12))

    # ---- 3. evaluate deck-level predictions on held-out drafts
    sc = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(sc(p_deck[va])[:, None], y[va])
    p_cal = cal.predict_proba(sc(p_deck[te])[:, None])[:, 1]
    ctx_X = base.X[:, base.columns(["context"])]
    deck_X = base.X[:, base.columns(["deck", "context"])]
    preds = {"simulated deck (uncalibrated)": p_deck[te], "simulated deck (recalibrated on val)": p_cal}
    for name, X in (("context", ctx_X), ("deck+context", deck_X)):
        for model in (LogisticModel(), LGBMModel(seed=seed)):
            model.fit(X[tr], y[tr], X[va], y[va], None, None)
            preds[f"{name} / {model.name}"] = model.predict(X[te], None)
    mrows = [{"model": k, **metrics(y[te], v)} for k, v in preds.items()]
    drows = []
    for a in ("simulated deck (uncalibrated)", "simulated deck (recalibrated on val)"):
        for b in ("context / logreg", "context / lightgbm", "deck+context / logreg", "deck+context / lightgbm"):
            drows.append({"a": a, "b": b, **cluster_bootstrap_delta(y[te], preds[a], preds[b], draft_ids[te], n_boot, seed)})
    mt, dt = pd.DataFrame(mrows), pd.DataFrame(drows)
    mt.to_csv(out / "deck_level_metrics.csv", index=False)
    dt.to_csv(out / "deck_level_deltas.csv", index=False)

    # how much do simulated decks differ at all? spread of P(win) within a context
    ctxk = meta[cols.game_number].clip(upper=3).astype(int).astype(str) + "_" + meta[cols.on_play].astype(int).astype(str)
    dev = pd.Series(p_deck[te]) - pd.Series(p_deck[te]).groupby(ctxk.iloc[te].to_numpy()).transform("mean")
    spread = {"sd_within_context": float(dev.std()), "min": float(dev.min()), "max": float(dev.max()),
              "slope_on_logit": float(cal.coef_[0, 0]), "hand_features": hand_features_kind, "n_unique_decks": int(n_u), "hands_per_deck": int(per_k * 8)}
    land_effect = pd.DataFrame({"deck_lands": deck_lands[te], "p": p_deck[te], "ctx": ctxk.iloc[te].to_numpy()})
    land_effect["p_rel"] = land_effect.p - land_effect.groupby("ctx").p.transform("mean")
    by_lands = land_effect.groupby("deck_lands").agg(games=("p", "size"), mean_rel_p=("p_rel", "mean")).reset_index()
    by_lands = by_lands[by_lands.games >= 20]
    by_lands.to_csv(out / "predicted_effect_by_land_count.csv", index=False)
    (out / "stage1_sim_info.json").write_text(json.dumps(spread, indent=2))

    md = ["# Stage 1, part 2: simulated opening hands", "", "## Keep policy estimated on training games", _md_table(policy.assign(
              stage=policy.stage.astype(str), kept=policy.kept.astype(str)), "{:.3f}"), "",
          "## Policy check on held-out later drafts (fit on training games only)", _md_table(val_tbl, "{:.4f}"), "",
          "Mulligan rate by predicted quintile (held-out):", _md_table(calib.assign(games=calib.games.astype(str)), "{:.4f}"), "",
          "## Deck-level win probability: held-out test metrics", _md_table(mt[["model", "n", "log_loss", "auc"]], "{:.4f}"), "",
          "## Differences (a - b log loss, 95% draft-clustered interval; negative = a better)", _md_table(dt, "{:.5f}"), "",
          "## How much do decks differ in the simulation?", json.dumps(spread, indent=2), "",
          "Predicted win probability relative to the context average, by deck land count:", _md_table(by_lands.assign(
              deck_lands=by_lands.deck_lands.astype(int).astype(str), games=by_lands.games.astype(str)), "{:.4f}")]
    (out / "stage1_sim.md").write_text("\n".join(md) + "\n")
    return {"metrics": mt, "deltas": dt, "policy": policy, "validation": val_tbl, "spread": spread}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--hands", required=True)
    ap.add_argument("--attributes", required=True)
    ap.add_argument("--out", default="results/stage1_sim")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-k", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--hand-features", choices=["full", "lands"], default="full")
    a = ap.parse_args()
    run(a.parquet, a.hands, a.attributes, a.out, a.seed, a.per_k, a.n_boot, a.hand_features)
    print((Path(a.out) / "stage1_sim.md").read_text())


if __name__ == "__main__":
    main()
