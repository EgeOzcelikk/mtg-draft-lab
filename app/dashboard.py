"""Streamlit dashboard: which cards and color pairs really win in SOS Premier Draft.

Reads only the small CSVs in app/data/ (built by `python -m src.export`).

Run locally:
    streamlit run app/dashboard.py
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
TIERS = ["low", "mid", "high"]
# Ordinal one-hue ramp (light -> dark = low -> high skill).
TIER_COLORS = ["#86b6ef", "#2a78d6", "#104281"]
TIER_SCALE = alt.Scale(domain=TIERS, range=TIER_COLORS)
PCT = ".1%"


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


st.set_page_config(page_title="MTG Draft Lab", layout="wide")
st.title("MTG Draft Lab: which cards and color pairs really win?")
st.markdown(
    "**Data from [17Lands](https://www.17lands.com/public_datasets)** "
    "(public game data, SOS Premier Draft, CC BY 4.0). "
    "This project is not affiliated with or endorsed by 17Lands."
)
st.caption(
    "MTG Draft Lab is unofficial Fan Content permitted under the Fan Content Policy. "
    "Not approved/endorsed by Wizards. Portions of the materials used are property of "
    "Wizards of the Coast. ©Wizards of the Coast LLC."
)

tiers = load("tiers")
st.markdown(
    "Players are split into three skill tiers by their overall 17Lands game win rate "
    "(low < 52% ≤ mid < 58% ≤ high), about a third of the games each. "
    "Intervals are 95% Wilson confidence intervals."
)

tab_pairs, tab_cards, tab_model = st.tabs(["Color pairs", "Cards", "Win model"])

with tab_pairs:
    pairs = load("color_pairs")
    by_tier = load("color_pairs_by_tier")
    order = pairs.sort_values("win_rate", ascending=False)["color_pair"].tolist()

    st.subheader("Color pair win rate by skill tier")
    st.markdown(
        "The overall win rate of a color pair mixes players of very different skill. "
        "A pair with a wide gap between tiers rewards skill; its overall number says "
        "little about how it plays for an average drafter."
    )
    base = alt.Chart(by_tier).encode(
        y=alt.Y("color_pair:N", sort=order, title="Color pair (sorted by overall win rate)"),
        yOffset=alt.YOffset("tier:N", sort=TIERS),
        color=alt.Color("tier:N", scale=TIER_SCALE, sort=TIERS, title="Skill tier"),
        tooltip=[
            alt.Tooltip("color_pair:N", title="Color pair"),
            alt.Tooltip("tier:N", title="Tier"),
            alt.Tooltip("games:Q", title="Games", format=","),
            alt.Tooltip("win_rate:Q", title="Win rate", format=PCT),
            alt.Tooltip("ci_low:Q", title="CI low", format=PCT),
            alt.Tooltip("ci_high:Q", title="CI high", format=PCT),
        ],
    )
    x = alt.X("win_rate:Q", title="Game win rate", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False))
    chart = (
        base.mark_rule(strokeWidth=2).encode(x=alt.X("ci_low:Q", scale=alt.Scale(zero=False)), x2="ci_high:Q")
        + base.mark_point(filled=True, size=70, opacity=1).encode(x=x)
    ).properties(height=34 * len(order))
    st.altair_chart(chart, width="stretch")

    with st.expander("Table"):
        wide = by_tier.pivot(index="color_pair", columns="tier", values="win_rate")[TIERS]
        table = pairs.set_index("color_pair")[["games", "win_rate"]].join(wide)
        table["gap high - low"] = table["high"] - table["low"]
        st.dataframe(
            table.loc[order].style.format({c: "{:.1%}" for c in table.columns if c != "games"} | {"games": "{:,}"}),
            width="stretch",
        )

with tab_cards:
    cards = load("cards")
    st.subheader("Raw vs skill-adjusted card win rate (games in hand)")
    st.markdown(
        "Strong players pick some cards more often, so those cards look better than they are. "
        "The **skill-adjusted** win rate weights a card's per-tier win rates by the tier mix of "
        "all games (direct standardization). Only cards with at least 200 games in hand in every "
        f"tier are shown ({len(cards)} cards)."
    )
    r = cards["high_share"].corr(cards["raw_wr"])
    st.markdown(f"Correlation between a card's share of high-tier games and its raw win rate: **r = {r:.2f}**.")

    scatter = alt.Chart(cards).mark_circle(size=60, opacity=0.7, color=TIER_COLORS[1]).encode(
        x=alt.X("high_share:Q", title="Share of the card's games played by the high tier",
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        y=alt.Y("raw_wr:Q", title="Raw win rate in hand", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("card:N", title="Card"),
            alt.Tooltip("games:Q", title="Games", format=","),
            alt.Tooltip("raw_wr:Q", title="Raw win rate", format=PCT),
            alt.Tooltip("adjusted_wr:Q", title="Adjusted win rate", format=PCT),
            alt.Tooltip("rank_raw:Q", title="Rank raw"),
            alt.Tooltip("rank_adjusted:Q", title="Rank adjusted"),
        ],
    ).properties(height=420)
    st.altair_chart(scatter, width="stretch")

    query = st.text_input("Search a card", placeholder="e.g. Library")
    shown = cards[cards["card"].str.contains(query, case=False, regex=False)] if query else cards
    cols = {
        "card": "Card", "games": "Games", "raw_wr": "Raw WR", "adjusted_wr": "Adjusted WR",
        "bias": "Raw - adjusted", "rank_raw": "Rank raw", "rank_adjusted": "Rank adjusted",
        "rank_shift": "Rank shift",
    }
    st.dataframe(
        shown.sort_values("rank_adjusted")[list(cols)].rename(columns=cols).style.format(
            {"Games": "{:,}", "Raw WR": "{:.1%}", "Adjusted WR": "{:.1%}", "Raw - adjusted": "{:+.1%}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("Rank shift > 0: the card ranks better after adjusting for skill.")

with tab_model:
    metrics = load("model_test")
    auc = load("model_auc_ci")
    st.subheader("How much does the deck alone predict a win?")
    st.markdown(
        "Logistic regression on deck features (colors, splash, play/draw, lands, mana curve), "
        "trained on the earliest 70% of drafts and tested once on the latest 15%. "
        "Baselines: the training win rate for every game, and a model that only knows the colors."
    )
    st.dataframe(
        metrics.style.format({"auc": "{:.3f}", "log_loss": "{:.4f}", "precision": "{:.3f}",
                              "recall": "{:.3f}", "predicted_win_share": "{:.1%}"}),
        hide_index=True,
        width="stretch",
    )
    st.markdown("Test AUC with 95% cluster bootstrap intervals (whole drafts resampled, 1000 times):")
    st.dataframe(auc.style.format({c: "{:.3f}" for c in ["estimate", "ci_low", "ci_high"]}),
                 hide_index=True, width="stretch")
    deck_auc = auc.set_index("model").loc["deck", "estimate"]
    st.markdown(
        f"The deck model beats the colors-only baseline, but an AUC of {deck_auc:.3f} (0.5 = guessing) "
        "means these deck features explain only a small part of who wins. What they leave out, "
        "for example play skill, the exact cards and the opponent, is not measured here."
    )
