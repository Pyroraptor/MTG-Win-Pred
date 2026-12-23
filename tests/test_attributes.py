import numpy as np
import pandas as pd
import pytest

from mtgwin.attributes import AttributeMatchError, align_attributes, deck_aggregates
from mtgwin.card_data import fetch_attributes, normalize_name, parse_card
from mtgwin.features import load_dataset
from mtgwin.synthetic import card_names


def fake_attrs(names):
    rows = []
    for i, n in enumerate(names):
        land = n.lower().startswith("land") or i % 9 == 0
        rows.append({
            "card": n, "scryfall_name": n, "mana_value": 0 if land else 1 + i % 6,
            "type_line": "Basic Land" if land else ("Creature - Elf" if i % 2 else "Instant"),
            "colors": "" if land else "WUBRG"[i % 5], "rarity": ["common", "uncommon", "rare", "mythic"][i % 4],
            "power": "" if land or i % 2 == 0 else str(1 + i % 4), "toughness": "" if land or i % 2 == 0 else str(2 + i % 3),
        })
    return pd.DataFrame(rows)


def test_aggregates_count_and_average(synthetic_paths):
    ds = load_dataset(str(synthetic_paths["parquet"]))
    attrs = fake_attrs([c[len("deck_"):] for c in ds.deck_cols])
    aligned, rep = align_attributes(ds.deck_cols, attrs, ds.deck)
    assert rep["n_matched"] == rep["n_cards"] and not rep["unmatched"]
    agg = deck_aggregates(ds.deck, aligned)
    total = np.asarray(ds.deck.sum(axis=1)).ravel()
    assert np.allclose(agg["attr_n_lands"] + agg["attr_n_nonland"], total)
    # curve bins partition the nonland cards
    bins = agg[[c for c in agg if c.startswith("attr_mv")]].sum(axis=1)
    assert np.allclose(bins, agg["attr_n_nonland"])
    assert np.isfinite(agg.to_numpy()).all()


def test_unmatched_fails_loudly(synthetic_paths):
    ds = load_dataset(str(synthetic_paths["parquet"]))
    names = [c[len("deck_"):] for c in ds.deck_cols]
    attrs = fake_attrs(names).iloc[20:]  # drop many cards
    with pytest.raises(AttributeMatchError):
        align_attributes(ds.deck_cols, attrs, ds.deck)


def test_name_normalization_and_double_faced_fallback():
    assert normalize_name("Dr. Leonard \u201cBones\u201d  McCoy") == 'dr. leonard "bones" mccoy'
    cards = {"Front // Back": {"name": "Front // Back", "cmc": 3, "type_line": "Creature // Land",
                               "colors": ["G"], "color_identity": ["G"], "rarity": "rare",
                               "card_faces": [{"power": "2", "toughness": "3", "type_line": "Creature"}, {}]}}

    def post(ids):
        return {"data": [cards["Front // Back"]] if any(i["name"] in ("Front // Back", "Front") for i in ids) else []}

    df, unmatched = fetch_attributes(["Front", "Nothing"], post=post, delay=0)
    assert list(df["card"]) == ["Front"] and unmatched == ["Nothing"]
    assert parse_card(cards["Front // Back"])["power"] == "2"


def test_ellipsis_title_matches():
    assert normalize_name("All Good Things . . .") == normalize_name("All Good Things...")
    card = {"name": "All Good Things...", "cmc": 5, "type_line": "Saga", "colors": ["G"], "rarity": "rare"}

    def post(ids):
        return {"data": [card] if any(i["name"] == "All Good Things..." for i in ids) else []}

    df, unmatched = fetch_attributes(["All Good Things . . ."], post=post, delay=0)
    assert not unmatched and df["card"].iloc[0] == "All Good Things . . ."


def test_feature_table_adds_attr_group_and_guards_columns(synthetic_paths):
    from mtgwin.features import LeakageError, build_feature_table, check_attribute_columns

    ds = load_dataset(str(synthetic_paths["parquet"]))
    attrs = fake_attrs([c[len("deck_"):] for c in ds.deck_cols])
    fs = build_feature_table(ds, attributes=attrs)
    assert (fs.groups == "attr").sum() == 32
    with pytest.raises(LeakageError):
        check_attribute_columns(["card", "mana_value", "price_usd"])
    with pytest.raises(LeakageError):
        build_feature_table(ds, attributes=attrs.assign(win_rate=0.5))
