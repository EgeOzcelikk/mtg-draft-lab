"""Export small summary tables for the Streamlit dashboard.

The dashboard reads only these CSVs (a few hundred KB), never the DuckDB file or the
raw dump, so it can run on a free host. All numbers come from the functions in
src/winrates.py, src/skill.py and src/model.py; nothing is computed here.

Files written to app/data/:
    tiers.csv                 games, share and win rate per skill tier
    color_pairs.csv           overall win rate per two-color pair (with 95% Wilson CI)
    color_pairs_by_tier.csv   win rate per (color pair, tier)
    cards.csv                 raw vs skill-adjusted GIH win rate per card
    model_test.csv            test metrics per model
    model_auc_ci.csv          test AUC with 95% cluster bootstrap intervals

Usage:
    python -m src.export                # all tables (the model part takes a few minutes)
    python -m src.export --skip-model   # win rate tables only
"""

import argparse
from pathlib import Path

import duckdb

from src.features import DEFAULT_CARDS, build_features
from src.load import DEFAULT_DB
from src.model import score_on_test, time_split
from src.skill import (
    color_pair_winrates_by_tier,
    skill_adjusted_card_winrates,
    tier_summary,
    wilson_ci,
)
from src.winrates import color_pair_winrates

DEFAULT_OUT = Path("app/data")


def export_winrates(con: duckdb.DuckDBPyConnection, out_dir: Path, min_games: int = 200) -> None:
    """Write the win rate tables; min_games is the per-tier GIH minimum for cards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tier_summary(con).to_csv(out_dir / "tiers.csv", index=False)

    pairs = color_pair_winrates(con)
    pairs["ci_low"], pairs["ci_high"] = wilson_ci(pairs["wins"], pairs["games"])
    pairs.to_csv(out_dir / "color_pairs.csv", index=False)

    color_pair_winrates_by_tier(con).to_csv(out_dir / "color_pairs_by_tier.csv", index=False)
    skill_adjusted_card_winrates(con, min_games).to_csv(out_dir / "cards.csv", index=False)


def export_model(con: duckdb.DuckDBPyConnection, cards_csv: Path, out_dir: Path) -> None:
    """Write test metrics and bootstrap AUC intervals of the win models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, boot, _ = score_on_test(*time_split(build_features(con, cards_csv)))
    metrics.to_csv(out_dir / "model_test.csv", index=False)
    boot.rename_axis("model").reset_index().to_csv(out_dir / "model_auc_ci.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--cards", type=Path, default=DEFAULT_CARDS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-games", type=int, default=200, help="minimum GIH games per tier for a card")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    con = duckdb.connect(str(args.db), read_only=True)
    export_winrates(con, args.out, args.min_games)
    if not args.skip_model:
        export_model(con, args.cards, args.out)
    con.close()
    for path in sorted(args.out.glob("*.csv")):
        print(f"{path}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
