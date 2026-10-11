from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent / "results_v2" / "figures" / "dual_control_architecture.png"


def box(ax, x, y, width, height, title, body, color, title_color="white"):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.02",
        linewidth=1.6,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(patch)
    header = FancyBboxPatch(
        (x, y + height - 0.11),
        width,
        0.11,
        boxstyle="round,pad=0.018,rounding_size=0.02",
        linewidth=0,
        facecolor=color,
    )
    ax.add_patch(header)
    ax.text(x + width / 2, y + height - 0.055, title, ha="center", va="center", color=title_color, weight="bold", fontsize=15)
    ax.text(x + width / 2, y + (height - 0.11) / 2 - 0.012, body, ha="center", va="center", color="#263238", fontsize=13.2, linespacing=1.12)


def arrow(ax, start, end, color="#546E7A", text=None, text_offset=(0, 0)):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=1.8, color=color)
    )
    if text:
        ax.text(
            (start[0] + end[0]) / 2 + text_offset[0],
            (start[1] + end[1]) / 2 + text_offset[1],
            text,
            ha="center",
            va="center",
            fontsize=12,
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )


def main():
    # The axes cover exactly the drawn content (x 0-1, y 0.21-1.0) so the tight
    # bounding box is the same under every matplotlib version.
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.21, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.96, "Dual-control reviewability budget", ha="center", va="center", fontsize=23, weight="bold", color="#17324D")
    ax.text(
        0.5,
        0.915,
        "Review workload is budgeted; sensitive change is never traded away.",
        ha="center",
        va="center",
        fontsize=14,
        color="#52616B",
    )

    box(ax, 0.035, 0.38, 0.17, 0.28, "Agent work unit", "Plan contract\nCurrent diff\nTest evidence", "#455A64")
    box(ax, 0.265, 0.61, 0.24, 0.23, "Capacity control", "Repo-calibrated scope estimate\nReview budget remaining\nFixed-capacity triage", "#0072B2")
    box(ax, 0.265, 0.25, 0.24, 0.23, "Risk control", "Noncompensatory gates\nAuth · migration · CI · deps\nTest-deletion policy", "#A23B3B")
    box(ax, 0.565, 0.61, 0.18, 0.23, "Scope action", "Continue\nSplit or replan\nQueue for review", "#009E73")
    box(ax, 0.565, 0.25, 0.18, 0.23, "Gate action", "Mandatory approval\nNamed owner\nNo score override", "#D55E00")
    box(ax, 0.805, 0.38, 0.16, 0.28, "Evidence pack", "Intent and scope\nRisk triggers\nTests and CI\nReviewer decision", "#6A4C93")

    arrow(ax, (0.205, 0.57), (0.265, 0.72))
    arrow(ax, (0.205, 0.47), (0.265, 0.365))
    arrow(ax, (0.505, 0.725), (0.565, 0.725))
    arrow(ax, (0.505, 0.365), (0.565, 0.365))
    arrow(ax, (0.745, 0.725), (0.805, 0.57))
    arrow(ax, (0.745, 0.365), (0.805, 0.47))

    ax.plot([0.25, 0.76], [0.535, 0.535], color="#CFD8DC", linewidth=1.2, linestyle="--")
    ax.text(
        0.505,
        0.535,
        "Two independent decisions",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        color="#17324D",
        bbox=dict(facecolor="white", edgecolor="none", pad=2.0),
    )
    fig.tight_layout(pad=0.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
