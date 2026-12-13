"""Tests for src/export.py and a smoke test for the Streamlit dashboard."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.export import export_winrates
from src.load import build_database

FIXTURE = Path(__file__).parent / "fixtures" / "game_data_small.csv"
APP = Path(__file__).parents[1] / "app" / "dashboard.py"
APP_FILES = ["tiers", "color_pairs", "color_pairs_by_tier", "cards", "model_test", "model_auc_ci"]


@pytest.fixture
def con(tmp_path):
    db_path = tmp_path / "test.duckdb"
    build_database(FIXTURE, db_path)
    connection = duckdb.connect(str(db_path), read_only=True)
    yield connection
    connection.close()


def test_export_winrates_writes_tables(con, tmp_path):
    out = tmp_path / "out"
    export_winrates(con, out, min_games=0)
    assert sorted(p.stem for p in out.glob("*.csv")) == ["cards", "color_pairs", "color_pairs_by_tier", "tiers"]

    pairs = pd.read_csv(out / "color_pairs.csv").set_index("color_pair")
    assert pairs.loc["WU", "games"] == 3 and pairs.loc["WU", "wins"] == 2
    assert (pairs["ci_low"] <= pairs["win_rate"]).all() and (pairs["win_rate"] <= pairs["ci_high"]).all()

    # The CSV round trip keeps what the dashboard needs.
    cards = pd.read_csv(out / "cards.csv")
    assert {"card", "raw_wr", "adjusted_wr", "high_share", "rank_shift"} <= set(cards.columns)


@pytest.mark.skipif(
    not all((APP.parent / "data" / f"{name}.csv").exists() for name in APP_FILES),
    reason="app/data/ not built; run python -m src.export",
)
def test_dashboard_runs():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Color pairs", "Cards", "Win model"]
    at.text_input[0].input("zzz-no-such-card").run()
    assert not at.exception
