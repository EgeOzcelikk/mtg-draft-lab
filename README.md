# mtg-draft-lab

> **Data from [17Lands](https://www.17lands.com)** (public datasets, CC BY 4.0). This project is not affiliated with or endorsed by 17Lands.

## Question
In MTG draft, which cards and color pairs really win, and where are the popular 17Lands win rates misleading (for example player skill bias, or different archetypes of the same colors grouped together)?

## Data source
- [17Lands public datasets](https://www.17lands.com/public_datasets), set **Secrets of Strixhaven (SOS)**, Premier Draft, downloaded on 2026-11-20:
  - `game_data_public.SOS.PremierDraft.csv.gz`: one row per game (582,914 games), with the deck list, the result and the player's 17Lands win rate bucket.
  - `cards.csv`: the 17Lands card list, used for mana values.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), used under the [17Lands usage guidelines](https://www.17lands.com/usage_guidelines). Raw files are not in this repository; download them yourself (see "How to run").
- Card names are Magic: The Gathering content, used under the Wizards of the Coast Fan Content Policy. Not approved or endorsed by Wizards.

## Approach
1. Load the dump into DuckDB and compute win rates per two-color pair and per card (GP, GIH, OH, GD).
2. Split players into three skill tiers by their overall 17Lands game win rate (`user_game_win_rate_bucket`): low < 0.52 <= mid < 0.58 <= high, roughly a third of the games each. Compare card and color pair win rates per tier, with 95% Wilson confidence intervals.
3. Skill-adjusted card win rate (direct standardization): weight a card's per-tier GIH win rates by the tier mix of all games, so a card is not rewarded for being picked mostly by strong players.
4. Logistic regression that predicts a game win from deck features known before the game (colors, splash, play/draw, land count, mana curve). Time-based train/validation/test split; compared with a prior-only and a colors-only baseline; 95% bootstrap intervals for test AUC, resampled by player.
5. A Streamlit dashboard (`app/dashboard.py`) shows all results from small precomputed CSVs.

## Results

![Color pair win rates by player skill tier](figures/color_pairs_by_tier.png)

**1. Who plays a color pair matters more than which pair.** Five pairs (WB, WR, UG, BG, UR) cover 99.6% of the 461,120 two-color games. Within each pair, high-tier players win 14.5 to 16.9 percentage points more often than low-tier players. Within one skill tier, the best and the worst of these five pairs differ by only 2.9 (high tier) to 4.2 points (low tier). A color pair's overall win rate therefore partly reflects who drafts it. The other five pairs have 213 to 718 games each; their confidence intervals are too wide to rank them.

**2. Raw card win rates reward cards that strong players pick.** For the 317 cards with >= 200 GIH games in every tier, the share of a card's games played by the high tier correlates with its raw GIH win rate at r = 0.80. Skill adjustment changes card win rates by -1.4 to +3.5 percentage points (adjusted minus raw). For 104 cards the change is larger than half the width of the card's own 95% CI. The median card moves 9 places in the ranking; the largest move is 63 places.

**3. The deck list alone barely predicts a win.** On 87,436 test games, the deck model reaches AUC 0.541 (95% CI 0.537–0.545), colors only reach 0.522 and the prior 0.500. The deck features add a real but very small signal (+0.019 AUC, CI 0.015–0.023). As a classifier the model is not useful: it predicts "win" for 95.6% of games, and its precision (54.7%) is barely above the base win rate (54.3%). Player skill and play decisions, which the model does not see, matter much more than the deck structure.

## Limitations
- The skill bucket is computed from the player's games, including the games analysed here. It is usable for grouping, but not as a model feature (target leakage).
- 131 games have no skill bucket and are all wins; they are excluded from the skill analysis.
- Standardization only removes the observed skill difference. Other confounders (deck quality, draft position, archetype within the same colors) remain.
- The skill tiers are coarse (three buckets from the player's overall win rate), so some skill difference remains inside each tier.
- One set and one format (SOS Premier Draft). The tier cut-offs and minimum game counts were chosen for this set and may need to change for others.
- 17Lands users are not a random sample of Arena players (they install a tracker and are likely more engaged), so the absolute win rates do not describe the whole player base.

## How to run
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# put game_data_public.SOS.PremierDraft.csv.gz from the 17Lands public datasets page into data/raw/
python -m src.load                       # builds data/processed/sos.duckdb (games, card_games)
python -m src.winrates --min-games 500   # color pair and card win rates
python -m src.skill --min-games 200      # win rates by skill tier, skill-adjusted card win rates
python -m src.model                      # win prediction model and baselines (needs data/raw/cards.csv)
python -m src.export                     # small summary CSVs for the dashboard (app/data/)
python -m src.figure                     # README chart from app/data/ (figures/color_pairs_by_tier.png)
streamlit run app/dashboard.py           # dashboard; reads only app/data/
python -m pytest -q                      # tests on a small synthetic fixture
```

The dashboard reads only the summary CSVs in `app/data/` (about 50 KB, committed), so it runs without the raw dump.

## Tech stack
Python, DuckDB (SQL), pandas, scikit-learn, matplotlib, Streamlit, pytest.
