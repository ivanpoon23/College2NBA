"""Shared colors and per-model styles for the report figures (added in Task 3).

Every model keeps one look in every figure: color = model family (pick_only ink,
logistic blue, GBM orange, majority light gray), solid line / filled marker = with
pick, dashed line / hollow marker = stats only.
"""
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, LIGHT = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#b5b5b5"

STYLE = {
    "majority": {"color": LIGHT, "ls": ":", "filled": True, "label": "Majority"},
    "pick_only": {"color": INK, "ls": "-", "filled": True, "label": "Pick only"},
    "logreg_stats": {"color": BLUE, "ls": "--", "filled": False, "label": "Logistic, stats"},
    "logreg_stats_pick": {"color": BLUE, "ls": "-", "filled": True,
                          "label": "Logistic, stats + pick"},
    "gbm_stats": {"color": ORANGE, "ls": "--", "filled": False, "label": "GBM, stats"},
    "gbm_stats_pick": {"color": ORANGE, "ls": "-", "filled": True,
                       "label": "GBM, stats + pick"},
}


def style_axes(ax, grid_axis="y"):
    """Light grid, no top/right spines, muted ticks."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
