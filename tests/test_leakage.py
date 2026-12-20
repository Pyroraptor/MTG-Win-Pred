import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from mtgwin.config import ColumnMap
from mtgwin.features import LeakageError, build_features, check_feature_sources, load_dataset
from mtgwin.models import LogisticModel
from mtgwin.splits import time_split


def test_allows_deck_and_context():
    check_feature_sources(["deck_Plains", "deck_Forest", "game_number", "on_play", "rank"])


@pytest.mark.parametrize(
    "bad",
    ["opening_hand_Plains", "drawn_Forest", "tutored_X", "sideboard_X", "won", "num_turns",
     "num_mulligans", "opp_rank", "some_new_column"],
)
def test_rejects_in_game_outcome_and_unknown_columns(bad):
    with pytest.raises(LeakageError):
        check_feature_sources(["deck_Plains", bad])


def test_prepared_parquet_has_no_in_game_columns(synthetic_paths):
    import pyarrow.parquet as pq

    names = pq.ParquetFile(synthetic_paths["parquet"]).schema_arrow.names
    assert not [n for n in names if n.startswith(("opening_hand_", "drawn_", "tutored_", "sideboard_"))]
    assert "num_turns" not in names


def test_feature_names_are_deck_and_context_only(synthetic_paths):
    ds = load_dataset(str(synthetic_paths["parquet"]))
    X, names = build_features(ds)
    assert X.shape == (len(ds.meta), len(names))
    allowed_ctx = {"deck_total_cards"} | {n for n in names if n.startswith("ctx_")}
    cards = {c[len("deck_"):] for c in ds.deck_cols}
    assert set(names) == cards | allowed_ctx


def test_shuffled_labels_give_chance_level_auc(synthetic_paths):
    """If row alignment or a leak were wrong, a model fit on shuffled labels would still score above 0.5."""
    cols = ColumnMap()
    ds = load_dataset(str(synthetic_paths["parquet"]))
    X, _ = build_features(ds)
    meta = ds.meta
    split = time_split(meta, cols.draft_id, cols.draft_time)
    rng = np.random.default_rng(0)
    y = rng.permutation(meta[cols.won].to_numpy(dtype=int))
    tr, va, te = split["train"], split["val"], split["test"]
    m = LogisticModel(grid=(0.01, 0.1)).fit(X[tr], y[tr], X[va], y[va], None, None)
    auc = roc_auc_score(y[te], m.predict(X[te], None))
    assert 0.44 < auc < 0.56, auc
