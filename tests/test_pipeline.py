from pathlib import Path

import pandas as pd

from mtgwin.prepare import prepare
from mtgwin.stage0 import Stage0Config, run


def test_prepare_keeps_only_needed_columns(synthetic_paths):
    info = synthetic_paths["info"]
    assert info["n_rows"] > 1000
    assert info["n_deck_columns"] == 75
    # card names with apostrophes and commas survive quoting
    import pyarrow.parquet as pq

    names = pq.ParquetFile(synthetic_paths["parquet"]).schema_arrow.names
    assert "deck_W's Edict, Greater" in names


def test_prepare_filters_by_expansion(synthetic_paths, tmp_path):
    out = tmp_path / "none.parquet"
    info = prepare(synthetic_paths["csv"], out, expansion="NOPE")
    assert info["n_rows"] == 0


def test_end_to_end_beats_baseline_and_writes_outputs(synthetic_paths, tmp_path):
    cfg = Stage0Config(parquet=str(synthetic_paths["parquet"]), out_dir=str(tmp_path / "out"),
                       walk_forward=2, n_boot=100, min_deck_games=6)
    res = run(cfg)
    out = Path(res["out_dir"])
    for f in ["metrics.csv", "summary.md", "calibration.png", "weekly_log_loss.png",
              "log_loss_deltas.csv", "deck_level_summary.csv", "logreg_coefficients.csv",
              "lightgbm_importance.csv", "walk_forward_metrics.csv", "run_info.json"]:
        assert (out / f).exists(), f

    m = res["metrics"]
    test = m[m["split"] == "test"].set_index("model")
    assert test.loc["logreg", "log_loss"] < test.loc["const", "log_loss"]
    assert test.loc["lightgbm", "log_loss"] < test.loc["const", "log_loss"]
    assert test.loc["logreg", "auc"] > 0.58

    d = res["deltas"].set_index(["a", "b"])
    lo_hi = d.loc[("logreg", "const")]
    assert lo_hi["ci_hi"] < 0  # planted signal: improvement over baseline is clearly nonzero

    coefs = pd.read_csv(out / "logreg_coefficients.csv")
    assert len(coefs) > 50
