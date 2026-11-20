"""Streamlit dashboard: which cards and color pairs really win in SOS Premier Draft.

Reads only the small CSVs in app/data/ (built by `python -m src.export`).

Run locally:
    streamlit run app/dashboard.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
TIERS = ["low", "mid", "high"]
# Ordinal one-hue ramp: the high tier has the most contrast against the background,
# the low tier the least (all >= 3:1). Light theme: dark = salient; dark theme: bright = salient.
TIER_COLORS = {
    "light": ["#5598e7", "#256abf", "#0d366b"],
    "dark": ["#256abf", "#5598e7", "#9ec5f4"],
}
MIN_PAIR_GAMES = 1000  # pairs below this are left out of the chart (CIs too wide), kept in the table
LINE_COLOR = "#8a8a86"  # neutral connector, >= 3:1 on both themes
PCT = ".1%"


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


def is_dark() -> bool:
    return st.context.theme.type == "dark"


def tier_colors() -> list[str]:
    return TIER_COLORS["dark" if is_dark() else "light"]


def text_color() -> str:
    # Streamlit's default text colors; Altair text marks are black unless set.
    return "#fafafa" if is_dark() else "#31333f"


def pct_axis(lo: float, hi: float, step: float = 0.05) -> tuple[alt.Scale, alt.Axis]:
    """x scale from lo to hi rounded out to whole steps, with one gridline per step."""
    lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
    ticks = np.round(np.arange(lo, hi + step / 2, step), 4).tolist()
    return alt.Scale(domain=[lo, hi]), alt.Axis(format="%", values=ticks)


def dumbbell_chart(long: pd.DataFrame, wide: pd.DataFrame, order: list[str]) -> alt.LayerChart:
    """One row per color pair: low-tier dot -- high-tier dot, mid tier in between, gap label on the right.

    long: one row per (color pair, tier) with win_rate, games, CI; wide: one row per pair with low/mid/high/gap.
    """
    # Leave room on the right of the high dot for the gap label.
    scale, axis = pct_axis(long["ci_low"].min(), long["ci_high"].max() + 0.04)
    y = alt.Y("color_pair:N", sort=order, title=None)
    line = alt.Chart(wide).mark_rule(strokeWidth=3, color=LINE_COLOR).encode(
        y=y, x=alt.X("low:Q", scale=scale, axis=axis, title="Game win rate"), x2="high:Q"
    )
    dots = alt.Chart(long).mark_circle(size=160, opacity=1).encode(
        y=y,
        x=alt.X("win_rate:Q", scale=scale),
        color=alt.Color("tier:N", scale=alt.Scale(domain=TIERS, range=tier_colors()), sort=TIERS,
                        title="Skill tier", legend=alt.Legend(orient="top")),
        tooltip=[
            alt.Tooltip("color_pair:N", title="Color pair"),
            alt.Tooltip("tier:N", title="Tier"),
            alt.Tooltip("games:Q", title="Games (n)", format=","),
            alt.Tooltip("win_rate:Q", title="Win rate", format=PCT),
            alt.Tooltip("ci_low:Q", title="95% CI low", format=PCT),
            alt.Tooltip("ci_high:Q", title="95% CI high", format=PCT),
        ],
    )
    labels = alt.Chart(wide).mark_text(align="left", dx=12, fontSize=13, color=text_color()).encode(
        y=y, x=alt.X("high:Q", scale=scale), text=alt.Text("gap_label:N")
    )
    return (line + dots + labels).properties(height=60 * len(order))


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

    big = [p for p in order if pairs.set_index("color_pair").loc[p, "games"] >= MIN_PAIR_GAMES]
    wide = by_tier.pivot(index="color_pair", columns="tier", values="win_rate")[TIERS]
    wide["gap"] = wide["high"] - wide["low"]
    main = wide.loc[big]
    skill_gap = main["gap"]
    pair_spread = main[TIERS].max() - main[TIERS].min()  # best minus worst pair, per tier

    st.subheader(
        f"Skill moves the win rate by {skill_gap.min() * 100:.0f}–{skill_gap.max() * 100:.0f} points in every "
        f"color pair; the choice of pair by only {pair_spread.min() * 100:.0f}–{pair_spread.max() * 100:.0f}"
    )
    st.markdown(
        "Each row is a color pair: the left dot is the win rate of low-tier players, the right dot of high-tier "
        "players. Long lines mean skill matters a lot; how far the rows shift left or right is the effect of the "
        "pair itself. So a pair's overall win rate mostly tells you **who** plays it."
    )
    plot = main.reset_index()
    plot["gap_label"] = plot["gap"].map(lambda g: f"+{g * 100:.1f} pts")
    st.altair_chart(
        dumbbell_chart(by_tier[by_tier["color_pair"].isin(big)], plot, big), width="stretch"
    )
    share = pairs.loc[pairs["color_pair"].isin(big), "games"].sum() / pairs["games"].sum()
    st.caption(
        f"Pairs sorted by overall win rate. {', '.join(big)} account for {share:.1%} of all two-color games; "
        f"their 95% CIs are about ±1 point or less (hover a dot for n and the CI). Pairs with fewer than "
        f"{MIN_PAIR_GAMES:,} games are only in the table below."
    )

    with st.expander("Table: all color pairs"):
        table = pairs.set_index("color_pair")[["games", "win_rate"]].join(wide)
        table["note"] = np.where(table["games"] < MIN_PAIR_GAMES, f"n < {MIN_PAIR_GAMES:,}: too few games", "")
        table = table.loc[order].rename(columns={"win_rate": "overall", "gap": "gap high - low"})
        st.dataframe(
            table.style.format({c: "{:.1%}" for c in ["overall", *TIERS, "gap high - low"]} | {"games": "{:,}"}),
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

    scatter = alt.Chart(cards).mark_circle(size=60, opacity=0.7, color=tier_colors()[1]).encode(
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
