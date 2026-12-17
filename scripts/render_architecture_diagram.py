#!/usr/bin/env python3
"""Render the DTA-JEPA architecture / online loop as a vector figure.

Writes assets/DTA-JEPA-Framework.pdf (vector, for the paper) and
assets/DTA-JEPA-Framework.png (preview, 220 dpi).

    python scripts/render_architecture_diagram.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")

INK = "#15171b"
MUTED = "#575c65"
SLOW = "#1d4e89"
FAST = "#b45309"
SAFE = "#15803d"
GREY = "#8a8f98"
FILL_SLOW = "#e9eef4"
FILL_FAST = "#fdf1e3"
FILL_SAFE = "#e8f3ea"
FILL_GREY = "#f2f2f0"


def box(ax, x, y, w, h, title, sub="", fc="#ffffff", ec=INK, ls="-", tc=INK,
        title_size=10.5, sub_size=8.5, lw=1.4, title_y=0.62, sub_y=0.28):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                                facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=2))
    if sub:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=title_size,
                color=tc, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h * sub_y, sub, ha="center", va="center", fontsize=sub_size,
                color=MUTED, zorder=3, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size,
                color=tc, fontweight="bold", zorder=3)


def arrow(ax, p1, p2, color=INK, ls="-", rad=0.0, lw=1.5, style="-|>"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=13, linewidth=lw,
                                 color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, zorder=4))


def main():
    fig, ax = plt.subplots(figsize=(14.0, 7.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.012, 0.955, "DTA-JEPA  ·  online loop", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.012, 0.925,
            "slow context + fast recursion; one surprise signal allocates every online resource",
            fontsize=9.5, color=MUTED)

    # ---- row 1: observation -> encoder -> planner -> env -> next latent ---
    box(ax, 0.02, 0.71, 0.15, 0.14, "obs 64×64 + proprio", "current frame · 4-D pose", fc="#ffffff")
    box(ax, 0.215, 0.71, 0.15, 0.14, "encoder  E", "stride-2 conv\n128-d LayerNorm", fc=FILL_SLOW, ec=SLOW)
    box(ax, 0.41, 0.71, 0.185, 0.14, "planner  GD / CEM", "cost = latent + β·tr(Σ)\n+ γ·relu(Maha − τ)", fc="#ffffff")
    box(ax, 0.64, 0.71, 0.15, 0.14, "env", "execute chunk of 5", fc="#ffffff")
    box(ax, 0.84, 0.71, 0.14, 0.14, "z t+1", "next latent", fc=FILL_SLOW, ec=SLOW)
    arrow(ax, (0.17, 0.78), (0.215, 0.78))
    arrow(ax, (0.365, 0.78), (0.41, 0.78))
    arrow(ax, (0.595, 0.78), (0.64, 0.78))
    arrow(ax, (0.79, 0.78), (0.84, 0.78))
    ax.text(0.505, 0.682, "rollout  ŷ 1:H  with  K_t(c_t, a)", fontsize=8.2, color=MUTED, ha="center")

    # ---- row 2: slow S-module + fast R-module ------------------------------
    ax.text(0.02, 0.648, "SLOW — never modified online (immutable anchor)", fontsize=9.5,
            fontweight="bold", color=SLOW)
    box(ax, 0.02, 0.43, 0.17, 0.19, "S-module", "2-layer transformer\nhistory (z, u)_{t-2:t}\n→ dynamics context c_t",
        fc=FILL_SLOW, ec=SLOW, sub_size=8)
    box(ax, 0.215, 0.43, 0.36, 0.19, "R-module  —  fast set θ_f", "",
        fc=FILL_FAST, ec=FAST)
    ax.text(0.395, 0.555, r"$y^{(k)} = y^{(k-1)} + g\left([y^{(k-1)},\, c_t],\, u_t\right)$",
            ha="center", va="center", fontsize=10.5, color=INK, zorder=3)
    ax.text(0.395, 0.505, "k = 1 … K_t   (K_t ≤ 4, deep supervision at every depth)",
            ha="center", va="center", fontsize=8.3, color=MUTED, zorder=3)
    ax.text(0.395, 0.462, "rank-4 LoRA on the block + encoder head = 0.5947 M of 1.2906 M parameters",
            ha="center", va="center", fontsize=7.6, color=FAST, zorder=3)
    box(ax, 0.62, 0.43, 0.19, 0.19, "prediction  ŷ, Σ", "diagonal Gaussian\none-step latent", fc=FILL_FAST, ec=FAST)

    arrow(ax, (0.105, 0.71), (0.105, 0.62), color=SLOW)
    arrow(ax, (0.19, 0.525), (0.215, 0.525), color=SLOW)
    arrow(ax, (0.36, 0.71), (0.36, 0.62), color=FAST)
    arrow(ax, (0.575, 0.525), (0.62, 0.525), color=FAST)

    # ---- row 3: surprise -> controller -> safety -> memory (right to left) --
    ax.text(0.98, 0.385, "ONE SIGNAL — Mahalanobis surprise allocates everything below",
            fontsize=9.5, fontweight="bold", color=SAFE, ha="right")
    box(ax, 0.75, 0.16, 0.23, 0.18, "surprise  s_t",
        "(z_{t+1} − ŷ)ᵀ Σ⁻¹ (z_{t+1} − ŷ)", fc=FILL_SAFE, ec=SAFE, sub_size=8.5)
    box(ax, 0.46, 0.16, 0.26, 0.18, "controller",
        "U_t ∈ [1,3] gradient steps · η_t ∈ [0.2,5]× lr\nK_t ∈ [1,4] refinement depth", fc=FILL_SAFE, ec=SAFE, sub_size=7.8)
    box(ax, 0.235, 0.16, 0.20, 0.18, "safety layer",
        "anchor ball  ‖θ_f − θ_0‖ ≤ ε\nvalidation-gated rollback", fc=FILL_SAFE, ec=SAFE, sub_size=7.8)
    box(ax, 0.02, 0.16, 0.19, 0.18, "memory", "episodic priority queue\nskill bank · EWC consolidation",
        fc=FILL_GREY, ec=GREY, ls="--", tc=MUTED, sub_size=7.8)
    ax.text(0.115, 0.128, "implemented, not exercised", ha="center", va="center",
            fontsize=7.2, color=GREY, style="italic")

    arrow(ax, (0.865, 0.71), (0.865, 0.34), color=SAFE)
    arrow(ax, (0.75, 0.25), (0.72, 0.25), color=SAFE)
    arrow(ax, (0.46, 0.25), (0.435, 0.25), color=SAFE)
    arrow(ax, (0.235, 0.25), (0.21, 0.25), color=SAFE, ls="--")
    arrow(ax, (0.57, 0.34), (0.50, 0.43), color=SAFE, rad=0.12)
    arrow(ax, (0.33, 0.34), (0.33, 0.43), color=SAFE)
    ax.text(0.305, 0.385, "project θ_f", fontsize=7.4, color=SAFE, ha="right")

    ax.text(0.36, 0.075,
            "only θ_f is updated online;  the encoder trunk and the S-module are an immutable anchor",
            fontsize=8.2, color=MUTED, ha="center")

    fig.subplots_adjust(0, 0, 1, 1)
    os.makedirs(ASSETS, exist_ok=True)
    pdf = os.path.join(ASSETS, "DTA-JEPA-Framework.pdf")
    png = os.path.join(ASSETS, "DTA-JEPA-Framework.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=220)
    print("wrote", pdf)
    print("wrote", png)
    return fig


if __name__ == "__main__":
    main()
