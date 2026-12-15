"""Generate 3 publication-grade figures for docs/WRITEUP-CASMI26-257th-Silver.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

OUT_DIR = Path("docs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


def make_fig1() -> None:
    """Figure 1: Public vs Private LB Progression & Shakeup Resilience."""
    rows = [
        ("H20d v3 (OOF stacker)", 0.500, 0.361, "#C0392B"),
        ("H22 v4 (LGBM meta)", 0.502, 0.369, "#D35400"),
        ("Public 0.532 Repro", 0.532, 0.370, "#7F8C8D"),
        ("H23e (w=0.20, loose)", 0.531, 0.370, "#95A5A6"),
        ("H23b (KEEP1 + H21b)", 0.532, 0.371, "#5DADE2"),
        ("H23c (Neg+Proxy)", 0.531, 0.371, "#5DADE2"),
        ("H23d (Pos+Neg swap)", 0.532, 0.372, "#2E86C1"),
        ("H24a (5-Fam Tier2)", 0.531, 0.372, "#2E86C1"),
        ("H23f (w=0.35 + strict)", 0.533, 0.373, "#1F618D"),
        ("H25a (0.535 W3+5Fam K1)", 0.533, 0.384, "#1E8449"),
        ("H25b (Slot 1 — Best)", 0.535, 0.385, "#117A65"),
    ]
    labels = [r[0] for r in rows]
    pub = np.array([r[1] for r in rows])
    prv = np.array([r[2] for r in rows])
    cols = [r[3] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Horizontal bar chart of Private LB
    y = np.arange(len(rows))
    ax1.barh(y, prv, color=cols, height=0.68, edgecolor="none", alpha=0.92)
    ax1.axvline(0.370, color="#7F8C8D", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.annotate(
        "Public 0.532 baseline\n(Private = 0.370)",
        xy=(0.370, 0.35),
        xytext=(0.384, 0.55),
        fontsize=8.3,
        color="#555555",
        arrowprops={"arrowstyle": "->", "color": "#7F8C8D", "lw": 0.9},
    )
    for yi, pv, pb in zip(y, prv, pub):
        delta = pv - 0.370
        sign = "+" if delta >= 0 else ""
        weight = "bold" if pv >= 0.384 else "normal"
        ax1.text(pv + 0.0005, yi, f"{pv:.3f} ({sign}{delta:.3f})  [Pub {pb:.3f}]", va="center", fontsize=8.5, fontweight=weight, color="#1A1A1A")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlim(0.355, 0.402)
    ax1.set_xlabel("Private LB MRR@25 (69% hidden test)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Private LB Progression Across 11 Submissions", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Right: Public vs Private scatter
    for lbl, pb, pv, c in rows:
        sz = 110 if pv >= 0.384 else (75 if lbl.startswith(("Public", "H23f")) else 55)
        mk = "*" if pv >= 0.385 else ("D" if pv >= 0.384 else "o")
        ax2.scatter(pb, pv, s=sz, color=c, marker=mk, edgecolors="#222222", linewidths=0.7, zorder=4)

    ann = [
        ("H20d\n(stacker bug)", 0.500, 0.361, (10, -4)),
        ("H22\n(LGBM)", 0.502, 0.369, (10, 2)),
        ("Public 0.532", 0.532, 0.370, (-70, -18)),
        ("H23f (w=0.35)", 0.533, 0.373, (-84, 6)),
        ("H25a (Slot 2)\n0.384", 0.533, 0.384, (-96, -24)),
        ("H25b (Slot 1)\n0.385 (#257)", 0.535, 0.385, (-104, 12)),
    ]
    for txt, x0, y0, ofs in ann:
        ax2.annotate(
            txt,
            (x0, y0),
            xytext=ofs,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if "H25" in txt else "normal",
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7},
        )
    ax2.axhline(0.370, color="#7F8C8D", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xlim(0.496, 0.540)
    ax2.set_ylim(0.358, 0.391)
    ax2.set_xlabel("Public LB MRR@25 (31% public split)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Private LB MRR@25 (69% private split)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Public vs. Private LB (Breaking Out of 0.532 Cluster)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.suptitle("CASMI 2026 — Silver Medal (#257) Progression: +0.015 Private LB Over Public 0.532", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig1_public_vs_private_progression.png", dpi=180)
    plt.close(fig)


def make_fig2() -> None:
    """Figure 2: Clean 3-Stage Pipeline Architecture Diagram (H25a / H25b)."""
    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=8.3, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.6, "mutation_scale": 13})

    ax.text(6.75, 5.95, "H25a / H25b End-to-End 3-Stage Architecture (34 Datasets, Fail-Closed on Kaggle T4)", ha="center", va="top", fontsize=12.5, fontweight="bold")

    # Stage 0: Input
    box(0.25, 3.85, 2.5, 1.55, "Input: test.parquet", "400 hidden molecules\nPos + Neg, 10+ adducts\n(timsTOF MS/MS spectra)", "#F4F6F7", "#566573")
    arrow(2.85, 4.62, 3.35, 4.62)

    # Stage 1: Base 0.535 W3
    box(3.45, 3.85, 3.5, 1.55, "Stage 1: Base 0.535 (W=3.0)", "V66AG + Library Match (Class 1)\n+ Analog/VT + e160 6-Model\n+ UNLOCK W=3.0 + STRAT + c2a\n(Byte-exact cosmorin 0.535)", "#EBF5FB", "#2980B9", "#1B4F72")
    arrow(7.05, 4.62, 7.55, 4.62)

    # Stage 2: neon17
    box(7.65, 3.85, 2.7, 1.55, "Stage 2: neon17", "12-Arch R2-25 KEEP1\n(8 self-trained + V7..V11)\nlib_max < 0.80 shield\nStrictly r1_moved = 0", "#E8F8F5", "#16A085", "#0E6251")
    arrow(10.45, 4.62, 10.95, 4.62)

    # Shield decision
    box(11.05, 3.85, 2.2, 1.55, "Class-1 & APEX Lock", "If library_max >= 0.80\nor apex_hit:\n100% LOCKED\n(Zero regression)", "#FEF9E7", "#D4AC0D", "#7D6608")

    # Arrow down from Stage 2 to Stage 3
    arrow(9.0, 3.75, 9.0, 3.22)

    # Stage 3 container
    outer = patches.FancyBboxPatch((0.25, 0.25), 13.0, 2.85, boxstyle="round,pad=0.08,rounding_size=0.16", facecolor="#F8FAF9", edgecolor="#1E8449", linewidth=1.8, linestyle="--")
    ax.add_patch(outer)
    ax.text(0.45, 2.98, "Stage 3: Our 5-Family Physics-Heavy Overlay (Unlocked Class 2/3 Only — Zero Learned Stacker, Fail-Closed)", fontsize=9.6, fontweight="bold", color="#145A32", va="top")

    # Inside Stage 3: 3 sub-blocks
    box(0.45, 0.48, 3.8, 2.15, "5 Orthogonal Forward-MS2 Families", "1. GLACIER-ft 5f Soup (FP32, 6 Pos)\n2. ICEBERG-ft 5f Soup (FP32, 6 Pos)\n3. FIORA-PosNeg 5f Soup (zero-NIST)\n4. Pos-GLACIER 2m (timsTOF-native)\n5. Neg-GLACIER 4m (0.01 Da, all Neg)", "#E9F7EF", "#27AE60", "#145A32")
    arrow(4.35, 1.55, 4.75, 1.55)

    box(4.85, 0.48, 4.0, 2.15, "Scale-Invariant Fusion + Recall", "• Hybrid Z-RRF (0.75 z + 0.25 RRF)\n  R2-25 KEEP1 on same-formula slots\n  with Physics-Heavy w_r2 = 0.35\n• All-10-Adduct FPNet@100 Rescue\n  (tautomer-IK14 dedup, >=2 fam agree)", "#EBF5FB", "#2E86C1", "#1B4F72")
    arrow(8.95, 1.55, 9.35, 1.55)

    box(9.45, 0.48, 3.6, 2.15, "Final 2-Slot Output", "• H25a (Slot 2, Priv 0.384):\n  Strict r1_moved == 0 on 0.535\n• H25b (Slot 1, Priv 0.385):\n  + 3-Family Unanimous Pos R1 Swap\n  (d=0.12/0.08/0.08, cap=20, swap-only)", "#D5F5E3", "#117A65", "#0B5345")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_architecture_diagram.png", dpi=180)
    plt.close(fig)


def make_fig3() -> None:
    """Figure 3: Forward-MS2 vs Bi-Encoder Evidence & Private LB Waterfall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Standalone unseen isomer MRR (our 5 physics families vs dropped bi-encoder)
    models = [
        "DreaMS-GINE v4\n(Bi-encoder, DROPPED)",
        "ICEBERG-ft Soup5\n(6 Pos adducts)",
        "FIORA Zero-Shot\n(MSnLib v7 baseline)",
        "GLACIER-ft Soup5\n(6 Pos adducts)",
        "FIORA-PosNeg 5f\n(Contrastive Soup)",
        "Pos-GLACIER 2m\n(timsTOF-native)",
        "Neg-GLACIER 4m\n(0.01 Da Neg)",
    ]
    scores = [0.161, 0.419, 0.424, 0.466, 0.472, 0.524, 0.566]
    colors = ["#C0392B", "#5DADE2", "#95A5A6", "#2E86C1", "#2874A6", "#1E8449", "#117A65"]

    y = np.arange(len(models))
    ax1.barh(y, scores, color=colors, height=0.65, alpha=0.92)
    for yi, sc in zip(y, scores):
        ax1.text(sc + 0.008, yi, f"{sc:.3f}", va="center", fontsize=8.8, fontweight="bold" if sc >= 0.466 or sc < 0.2 else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=8.8)
    ax1.set_xlim(0, 0.64)
    ax1.set_xlabel("Standalone Unseen Isomer MRR", fontsize=10, fontweight="bold")
    ax1.set_title("A. Why Exact-Mass Forward-MS2 Crushed Bi-Encoders", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Right: Step-by-step Private LB Waterfall
    steps = [
        "H20d\n(OOF stacker)",
        "Remove\nstacker\n(0.532 base)",
        "+ Pillar-2\nKEEP1\n& H21b",
        "+ w_r2=0.35\n& strict\nPos swap",
        "+ UNLOCK W3\n+ neon17\n+ 5-Fam",
        "+ H23f Pos\nswap on W3\n(H25b)",
    ]
    vals = [0.361, 0.370, 0.371, 0.373, 0.384, 0.385]
    deltas = [0.0, +0.009, +0.001, +0.002, +0.011, +0.001]
    x = np.arange(len(steps))

    for i in range(len(steps)):
        if i == 0:
            ax2.bar(x[i], vals[i] - 0.355, bottom=0.355, width=0.58, color="#C0392B", alpha=0.88)
            ax2.text(x[i], vals[i] + 0.0007, f"{vals[i]:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        elif i == len(steps) - 1:
            ax2.bar(x[i], vals[i] - 0.355, bottom=0.355, width=0.58, color="#117A65", alpha=0.95)
            ax2.text(x[i], vals[i] + 0.0007, f"{vals[i]:.3f}\n(+0.001)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0B5345")
        else:
            prev = vals[i - 1]
            c = "#1E8449" if deltas[i] >= 0.005 else "#2E86C1"
            ax2.bar(x[i], vals[i] - prev, bottom=prev, width=0.58, color=c, alpha=0.9)
            ax2.bar(x[i], prev - 0.355, bottom=0.355, width=0.58, color="#D5D8DC", alpha=0.45)
            ax2.text(x[i], vals[i] + 0.0007, f"{vals[i]:.3f}\n(+{deltas[i]:.3f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(steps, fontsize=8.3)
    ax2.set_ylim(0.355, 0.391)
    ax2.set_ylabel("Private LB MRR@25", fontsize=10, fontweight="bold")
    ax2.set_title("B. Private LB Attribution Waterfall (+0.024 Total Recovery)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle("Model Evidence & Step-by-Step Private LB Attribution", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig3_model_benchmarks_and_ablation.png", dpi=180)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
