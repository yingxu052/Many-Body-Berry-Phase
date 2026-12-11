from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

root = Path(__file__).parent
fig, ax = plt.subplots(figsize=(12, 5.6), dpi=180)
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis("off")

colors = {
    "assumption": "#E8F0FA",
    "locality": "#E7F5EF",
    "result": "#FFF2D9",
    "separate": "#F6E9F5",
    "edge": "#334155",
    "text": "#172033",
}

def box(x, y, w, h, text, color):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.2, edgecolor=colors["edge"], facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=10.2, color=colors["text"], linespacing=1.35)
    return patch

def arrow(x1, y1, x2, y2, dashed=False):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.25, color=colors["edge"],
        linestyle="--" if dashed else "-",
    ))

box(0.35, 3.65, 2.45, 1.25,
    "Uniform gap and\nfinite-range Hamiltonians\nalong every path", colors["assumption"])
box(3.45, 3.65, 2.45, 1.25,
    "Quasi-adiabatic\nspectral flow is\nquasi-local", colors["locality"])
box(6.55, 3.65, 2.45, 1.25,
    "Bend response becomes\na local ground-state\nexpectation value", colors["locality"])
box(0.35, 1.35, 2.45, 1.25,
    "Matched cycles:\ncommon legs and endpoint\ngauge terms cancel", colors["assumption"])
box(3.45, 1.35, 2.45, 1.25,
    "Periodic and antiperiodic\nsectors are locally\nindistinguishable far away", colors["locality"])
box(6.55, 1.35, 2.45, 1.25,
    "Residual bound:\n$|\\epsilon_L|\\leq C e^{-c(L/\\ell)^\\alpha}$\n(general locality estimate)", colors["result"])
box(9.55, 2.48, 2.10, 1.35,
    "$\\lim_{L\\to\\infty}\\Theta_L=\\Theta_*$\n(mod $2\\pi$)\nExact limiting holonomy", colors["result"])
box(9.55, 0.35, 2.10, 1.15,
    "Separate step:\nidentify seam transport\nwith defect Wilson loops", colors["separate"])

arrow(2.80, 4.28, 3.45, 4.28)
arrow(5.90, 4.28, 6.55, 4.28)
arrow(2.80, 1.98, 3.45, 1.98)
arrow(5.90, 1.98, 6.55, 1.98)
arrow(7.78, 3.65, 7.78, 2.60)
arrow(9.00, 1.98, 9.55, 2.78)
arrow(10.60, 1.50, 10.60, 2.48, dashed=True)

ax.text(6.0, 5.55, "What locality proves—and what it does not",
        ha="center", va="center", fontsize=16, weight="bold", color=colors["text"])
ax.text(10.60, 2.10, "required for monodromy", ha="center", va="center",
        fontsize=8.5, color=colors["edge"])

fig.tight_layout()
fig.savefig(root / "thermodynamic_limit_proof_scheme.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
