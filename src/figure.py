"""Result chart for the README: color pair win rates by player skill tier.

Reads only the summary CSVs in app/data/ (built by `python -m src.export`) and writes
figures/color_pairs_by_tier.png.

    python -m src.figure
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, file output only
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app" / "data"
OUT = ROOT / "figures" / "color_pairs_by_tier.png"

TIERS = ["low", "mid", "high"]
# Same values as app/dashboard.py (light theme): ordinal one-hue ramp, darkest = high tier.
TIER_COLORS = ["#5598e7", "#256abf", "#0d366b"]
MIN_PAIR_GAMES = 1000  # same cut as the dashboard: smaller pairs have CIs too wide to compare
LINE_COLOR = "#8a8a86"


def main() -> None:
    pairs = pd.read_csv(DATA / "color_pairs.csv")
    by_tier = pd.read_csv(DATA / "color_pairs_by_tier.csv")

    big = pairs[pairs["games"] >= MIN_PAIR_GAMES].sort_values("win_rate")  # best pair on top
    order = big["color_pair"].tolist()
    rows = by_tier[by_tier["color_pair"].isin(order)].set_index(["color_pair", "tier"])

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    for y, pair in enumerate(order):
        low, high = rows.loc[(pair, "low"), "win_rate"], rows.loc[(pair, "high"), "win_rate"]
        ax.plot([low, high], [y, y], color=LINE_COLOR, linewidth=2, zorder=1)
        for tier, color in zip(TIERS, TIER_COLORS):
            r = rows.loc[(pair, tier)]
            ax.errorbar(r["win_rate"], y, xerr=[[r["win_rate"] - r["ci_low"]], [r["ci_high"] - r["win_rate"]]],
                        fmt="o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=1.5,
                        elinewidth=1.5, capsize=0, zorder=2, label=tier if y == 0 else None)
        ax.text(rows.loc[(pair, "high"), "ci_high"] + 0.006, y, f"+{(high - low) * 100:.1f} pp", va="center", fontsize=9, color="#333333")

    ax.set_yticks(range(len(order)), labels=[f"{p}  ({g:,} games)" for p, g in zip(order, big["games"])])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0.44, 0.69)
    ax.set_xlabel("Game win rate (whiskers: 95% Wilson CI)")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(title="Player skill tier", loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
              fontsize=9, title_fontsize=9, alignment="left")
    ax.set_title("Who plays a color pair matters more than which pair\n"
                 "SOS Premier Draft, two-color decks with >= 1,000 games", loc="left", fontsize=11, pad=40)
    fig.patch.set_facecolor("white")
    fig.tight_layout()

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
