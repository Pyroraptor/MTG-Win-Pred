import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from mtgwin.features import LeakageError, check_feature_sources
from mtgwin.hands import Hands, align_hands, hand_features


def test_hand_columns_only_with_flag():
    src = ["deck_A", "opening_hand_A", "num_mulligans", "game_number", "on_play"]
    with pytest.raises(LeakageError):
        check_feature_sources(src)
    check_feature_sources(src, allow_hand=True)
    for bad in ("drawn_A", "won", "num_turns", "opp_num_mulligans", "tutored_A", "sideboard_A"):
        with pytest.raises(LeakageError):
            check_feature_sources(["deck_A", bad], allow_hand=True)


def _fixture():
    names = ["L", "S1", "S2"]
    attrs = pd.DataFrame({"mana_value": [0, 1, 5], "type_line": ["Basic Land", "Creature", "Instant"],
                          "colors": ["", "W", "U"], "rarity": ["common"] * 3, "power": ["", "2", ""], "toughness": ["", "2", ""]},
                         index=pd.Index(names, name="card"))
    deck = sparse.csr_matrix(np.array([[17, 12, 11], [16, 12, 12]], dtype=np.float32))
    hand = sparse.csr_matrix(np.array([[3, 3, 1], [0, 4, 3]], dtype=np.float32))
    keys = pd.DataFrame({"draft_id": ["a", "b"], "game_number": [1, 1]})
    return names, attrs, deck, Hands(keys, np.array([0.0, 2.0]), hand, ["opening_hand_" + n for n in names])


def test_hand_features_lands_and_excess():
    names, attrs, deck, hands = _fixture()
    hf = hand_features(hands, deck, attrs)
    assert list(hf["hand_lands"]) == [3, 0]
    assert hf.loc[0, "hand_lands_excess"] == pytest.approx(3 - 7 * 17 / 40, abs=1e-5)
    assert list(hf["hand_lands_eq0"]) == [0, 1] and list(hf["hand_mull_ge2"]) == [0, 1]


def test_alignment_checks():
    names, attrs, deck, hands = _fixture()
    meta = pd.DataFrame({"draft_id": ["a", "b"], "game_number": [1, 1]})
    deck_cols = ["deck_" + n for n in names]
    align_hands(hands, deck_cols, meta)
    with pytest.raises(ValueError):
        align_hands(hands, deck_cols, meta.assign(draft_id=["b", "a"]))
    with pytest.raises(ValueError):
        align_hands(hands, deck_cols[::-1], meta)
