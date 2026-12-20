import numpy as np
import pytest

from mtgwin.config import ColumnMap
from mtgwin.features import load_dataset
from mtgwin.splits import (
    assert_valid_split,
    draft_starts,
    holdout_tail,
    time_split,
    walk_forward_folds,
)

C = ColumnMap()


@pytest.fixture(scope="module")
def meta(synthetic_paths):
    return load_dataset(str(synthetic_paths["parquet"])).meta


def test_time_split_is_disjoint_ordered_and_complete(meta):
    s = time_split(meta, C.draft_id, C.draft_time)
    assert_valid_split(meta, C.draft_id, C.draft_time, s)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert len(all_idx) == len(meta) and len(set(all_idx)) == len(meta)
    drafts = meta[C.draft_id].nunique()
    n_train = meta[C.draft_id].iloc[s["train"]].nunique()
    assert abs(n_train / drafts - 0.70) < 0.01


def test_validator_catches_overlap_and_misordering(meta):
    s = time_split(meta, C.draft_id, C.draft_time)
    bad = {**s, "val": np.concatenate([s["val"], s["train"][:5]])}
    with pytest.raises(AssertionError):
        assert_valid_split(meta, C.draft_id, C.draft_time, bad)
    swapped = {"train": s["test"], "val": s["val"], "test": s["train"]}
    with pytest.raises(AssertionError):
        assert_valid_split(meta, C.draft_id, C.draft_time, swapped)


def test_holdout_tail_takes_latest_drafts(meta):
    s = time_split(meta, C.draft_id, C.draft_time)
    tr, va = holdout_tail(meta, s["train"], C.draft_id, C.draft_time, 0.2)
    assert_valid_split(meta, C.draft_id, C.draft_time, {"train": tr, "val": va})
    assert set(tr) | set(va) == set(s["train"])


def test_walk_forward_expands_and_never_peeks(meta):
    folds = walk_forward_folds(meta, C.draft_id, C.draft_time, n_folds=3)
    starts = draft_starts(meta, C.draft_id, C.draft_time)
    prev_train = 0
    for f in folds:
        assert_valid_split(meta, C.draft_id, C.draft_time, f)
        assert len(f["train"]) > prev_train
        prev_train = len(f["train"])
        tr_ids = set(meta[C.draft_id].iloc[f["train"]])
        te_ids = set(meta[C.draft_id].iloc[f["test"]])
        assert starts.loc[list(tr_ids)].max() <= starts.loc[list(te_ids)].min()
