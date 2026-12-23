"""Card attributes -> deck-level features.

Attributes are static properties of a card, known long before a game starts, so these features
use only deck-building-time information. They replace ~340 sparse card indicators with about
30 dense numbers (counts by type and color, the mana curve, averages), which have far more
signal per parameter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .config import DECK_PREFIX

REQUIRED_COLUMNS = ["card", "mana_value", "type_line", "colors", "rarity", "power", "toughness"]
TYPES = ["Creature", "Instant", "Sorcery", "Enchantment", "Artifact", "Planeswalker", "Legendary"]
RARITIES = ["common", "uncommon", "rare", "mythic"]
MV_BINS = {"mv_le1": lambda mv: mv <= 1, "mv2": lambda mv: mv == 2, "mv3": lambda mv: mv == 3,
           "mv4": lambda mv: mv == 4, "mv5": lambda mv: mv == 5, "mv6p": lambda mv: mv >= 6}


class AttributeMatchError(ValueError):
    """Too many cards in the decks have no attributes."""


def load_attributes(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    df["mana_value"] = pd.to_numeric(df["mana_value"], errors="coerce")
    return df


def align_attributes(
    deck_cols: list[str],
    attrs: pd.DataFrame,
    deck: sparse.spmatrix | None = None,
    max_unmatched_slot_share: float = 0.01,
) -> tuple[pd.DataFrame, dict]:
    """Attributes in the same order as the deck columns, plus a match report.

    Fails loudly if cards with no attributes make up more than ``max_unmatched_slot_share`` of
    all deck slots (copies of cards across games), since silently dropping them would bias features.
    """
    names = [c[len(DECK_PREFIX):] for c in deck_cols]
    aligned = attrs.drop_duplicates("card").set_index("card").reindex(names)
    matched = aligned["mana_value"].notna().to_numpy()
    report: dict = {
        "n_cards": len(names),
        "n_matched": int(matched.sum()),
        "unmatched": [n for n, m in zip(names, matched) if not m],
    }
    if deck is not None:
        copies = np.asarray(deck.sum(axis=0)).ravel()
        share = float(copies[~matched].sum() / max(copies.sum(), 1.0))
        report["unmatched_slot_share"] = share
        if share > max_unmatched_slot_share:
            raise AttributeMatchError(
                f"Cards without attributes fill {share:.1%} of deck slots (limit {max_unmatched_slot_share:.1%}). "
                f"Unmatched: {report['unmatched'][:10]}"
            )
    return aligned, report


def deck_aggregates(deck: sparse.spmatrix, aligned: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-card attributes over each game's deck (weighted by copies)."""
    matched = aligned["mana_value"].notna().to_numpy()
    tl = aligned["type_line"].fillna("").astype(str)
    colors = aligned["colors"].fillna("").astype(str)
    rarity = aligned["rarity"].fillna("").astype(str)
    mv = aligned["mana_value"].fillna(0.0).to_numpy(dtype=float)

    land = tl.str.contains("Land").to_numpy() & matched
    non = matched & ~land
    per_card: dict[str, np.ndarray] = {"land": land, "nonland": non, "mv_sum": mv * non}
    for k, fn in MV_BINS.items():
        per_card[k] = fn(mv) & non
    for t in TYPES:
        per_card[t.lower()] = tl.str.contains(t).to_numpy() & non
    for r in RARITIES:
        per_card["rarity_" + r] = (rarity == r).to_numpy() & non
    for c in "WUBRG":
        per_card["color_" + c] = colors.str.contains(c).to_numpy() & non
    per_card["colorless"] = (colors == "").to_numpy() & non
    per_card["multicolor"] = (colors.str.len() >= 2).to_numpy() & non
    power = pd.to_numeric(aligned["power"], errors="coerce").to_numpy(dtype=float)
    tough = pd.to_numeric(aligned["toughness"], errors="coerce").to_numpy(dtype=float)
    has_pt = per_card["creature"] & ~np.isnan(power) & ~np.isnan(tough)
    per_card["pt_n"] = has_pt
    per_card["power_sum"] = np.where(has_pt, power, 0.0)
    per_card["toughness_sum"] = np.where(has_pt, tough, 0.0)

    keys = list(per_card)
    mat = np.column_stack([per_card[k].astype(np.float32) for k in keys])  # cards x K
    agg = pd.DataFrame(np.asarray(deck @ mat), columns=keys)

    nl = np.maximum(agg["nonland"].to_numpy(), 1.0)
    out = pd.DataFrame(index=agg.index)
    out["attr_n_lands"] = agg["land"]
    out["attr_n_nonland"] = agg["nonland"]
    out["attr_avg_mv"] = agg["mv_sum"] / nl
    for k in MV_BINS:
        out["attr_" + k] = agg[k]
    for t in TYPES:
        out["attr_n_" + t.lower()] = agg[t.lower()]
    out["attr_creature_share"] = agg["creature"] / nl
    for r in RARITIES:
        out["attr_n_" + r] = agg["rarity_" + r]
    color_counts = agg[["color_" + c for c in "WUBRG"]].to_numpy()
    for i, c in enumerate("WUBRG"):
        out["attr_n_color_" + c] = color_counts[:, i]
    out["attr_n_colorless"] = agg["colorless"]
    out["attr_n_multicolor"] = agg["multicolor"]
    out["attr_n_colors"] = (color_counts >= 5).sum(axis=1)
    out["attr_top_color_share"] = color_counts.max(axis=1) / np.maximum(color_counts.sum(axis=1), 1.0)
    pt = np.maximum(agg["pt_n"].to_numpy(), 1.0)
    out["attr_avg_power"] = agg["power_sum"] / pt
    out["attr_avg_toughness"] = agg["toughness_sum"] / pt
    return out.astype(np.float32)
