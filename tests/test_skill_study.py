import pytest

from mtgwin.config import ColumnMap
from mtgwin.features import LeakageError, build_feature_table, check_feature_sources, load_dataset
from mtgwin.skill_study import StudyConfig, run


def test_skill_columns_are_rejected_unless_opted_in():
    with pytest.raises(LeakageError):
        check_feature_sources(["deck_Plains", "user_game_win_rate_bucket"])
    check_feature_sources(["deck_Plains", "user_game_win_rate_bucket", "user_n_games_bucket"], allow_skill=True)
    # opting in to skill never opens the door to in-game columns
    with pytest.raises(LeakageError):
        check_feature_sources(["drawn_Plains"], allow_skill=True)


def test_stage0_features_exclude_skill_but_study_features_include_it(synthetic_paths):
    ds = load_dataset(str(synthetic_paths["parquet"]))
    base = build_feature_table(ds, ColumnMap(), include_skill=False)
    full = build_feature_table(ds, ColumnMap(), include_skill=True)
    assert "skill" not in set(base.groups)
    assert {"deck", "context", "skill"} == set(full.groups)
    assert full.X.shape[1] > base.X.shape[1]


def test_skill_study_runs_and_skill_helps_on_synthetic(synthetic_paths, tmp_path):
    res = run(StudyConfig(str(synthetic_paths["parquet"]), str(tmp_path / "study"), n_boot=60, n_splits=8, min_card_games=30))
    m = res["metrics"]
    allp = m[m["population"] == "all players"].set_index(["feature_set", "model"])
    # planted skill signal: skill+context must beat context alone
    assert allp.loc[("skill+context", "logreg"), "log_loss"] < allp.loc[("context", "logreg"), "log_loss"]
    for f in ["skill_study.md", "study_metrics.csv", "study_deltas.csv", "card_noise_check.csv", "card_split_half.csv", "study_deltas.png"]:
        assert (tmp_path / "study" / f).exists(), f
    # synthetic data has real card effects, so the z-spread must exceed 1 in the adjusted analysis
    nz = res["noise"].set_index(["population", "adjustment"])
    assert nz.loc[("all players", "skill_adjusted"), "sd_z"] > 1.2
