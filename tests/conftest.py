import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mtgwin.prepare import prepare  # noqa: E402
from mtgwin.synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    csv = d / "game_data.csv.gz"
    parquet = d / "game.parquet"
    make_synthetic(n_drafts=500, seed=1).to_csv(csv, index=False)
    info = prepare(csv, parquet, expansion="SYN", event_type="TradDraft")
    return {"csv": csv, "parquet": parquet, "info": info}
