"""Plot the exact 4x4 Fig.-5 Berry phases versus Gutzwiller projection strength."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "outputs" / "fig5_gutzwiller_4x4_scan_m32.json"
CSV_OUTPUT = ROOT / "outputs" / "fig5_gutzwiller_4x4_scan_m32.csv"
FIGURE_OUTPUT = ROOT / "outputs" / "fig5_gutzwiller_4x4_scan_m32.png"


def main():
    data = json.loads(INPUT.read_text())
    rows = []
    for key, subtraction in data["topological_subtraction"].items():
        g = float(key)
        rows.append({
            "g": g,
            "theta_C_over_pi": data["cycles"]["C"]["results"][key]["berry_phase_over_pi"],
            "theta_R_over_pi": data["cycles"]["R"]["results"][key]["berry_phase_over_pi"],
            "theta_top_over_pi": subtraction["theta_top_over_pi"],
            "theta_C_radians": data["cycles"]["C"]["results"][key]["berry_phase_radians"],
            "theta_R_radians": data["cycles"]["R"]["results"][key]["berry_phase_radians"],
            "theta_top_radians": subtraction["theta_top_radians"],
        })
    rows.sort(key=lambda row: row["g"])

    with CSV_OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    g_values = [row["g"] for row in rows]

    axes[0].plot(
        g_values, [row["theta_C_over_pi"] for row in rows],
        "o-", color="#0072B2", linewidth=2, markersize=5, label=r"$\theta_C$ ($XYXY$)",
    )
    axes[0].plot(
        g_values, [row["theta_R_over_pi"] for row in rows],
        "s-", color="#E69F00", linewidth=2, markersize=5, label=r"$\theta_R$ ($XXYY$)",
    )
    axes[0].set_title("Individual loop phases")
    axes[0].set_ylabel(r"Berry phase / $\pi$")
    axes[0].legend(frameon=False)

    axes[1].plot(
        g_values, [row["theta_top_over_pi"] for row in rows],
        "o-", color="#009E73", linewidth=2.2, markersize=5.5,
        label=r"$\theta_{\rm top}=\theta_C-\theta_R$",
    )
    axes[1].axhline(-0.5, color="#666666", linestyle="--", linewidth=1.3, label=r"$-\pi/2$")
    axes[1].set_title("Reference-subtracted phase")
    axes[1].legend(frameon=False)

    for axis in axes:
        axis.set_xlabel(r"Projection strength $g$")
        axis.set_xlim(-0.025, 1.025)
        axis.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.7, alpha=0.8)
        axis.set_axisbelow(True)

    fig.suptitle(
        r"Exact Gutzwiller-projected Berry phases: $4\times4$, 32 steps per leg",
        fontsize=14,
    )
    fig.savefig(FIGURE_OUTPUT, dpi=220, bbox_inches="tight")
    print(CSV_OUTPUT)
    print(FIGURE_OUTPUT)


if __name__ == "__main__":
    main()
