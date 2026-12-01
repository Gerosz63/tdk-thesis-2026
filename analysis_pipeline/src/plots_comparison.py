"""
================================================================================
7T MRI ePVS Modular Pipeline: Weighting & Modality Comparison Visualizations
================================================================================
Generates multi-panel Bland-Altman agreement and linear concordance figures for:
  1. Volume/Length-Weighted (w_i) vs. Unweighted subject means across all
     principal strain modes: e_axial, e_cross, e_perp1 (e_n1), e_perp2 (e_n2),
     |cos(alpha)|, tr(E), and det(J) - 1.
  2. T1 vs. T2 SyN registration modality agreement at both Macro (Subject-level)
     and Micro (1-to-1 matched Vessel-level) scales.
================================================================================
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def draw_bland_altman_panel(
    ax,
    method1: np.ndarray,
    method2: np.ndarray,
    m1_label: str,
    m2_label: str,
    title: str,
    pt_color: str = "#0984e3",
    pt_alpha: float = 0.80,
):
    """Draws a standardized Bland-Altman agreement panel with Mean Bias, 95% LoA, and paired p-value."""
    m1 = np.asarray(method1, dtype=float)
    m2 = np.asarray(method2, dtype=float)
    valid = np.isfinite(m1) & np.isfinite(m2)
    m1, m2 = m1[valid], m2[valid]

    if len(m1) < 3:
        ax.text(0.5, 0.5, "Insufficient paired observations", ha="center", va="center")
        return

    means = 0.5 * (m1 + m2)
    diffs = m1 - m2
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    loa_upper = mean_diff + 1.96 * sd_diff
    loa_lower = mean_diff - 1.96 * sd_diff

    _, p_val = stats.ttest_rel(m1, m2)
    p_str = "< 0.001" if p_val < 0.001 else f"= {p_val:.4f}"

    pt_size = 42 if len(m1) <= 50 else 14
    ax.scatter(
        means,
        diffs,
        color=pt_color,
        edgecolors="black" if len(m1) <= 100 else "none",
        linewidths=0.4,
        s=pt_size,
        alpha=pt_alpha,
    )
    ax.axhline(
        mean_diff,
        color="#2d3436",
        linestyle="-",
        linewidth=1.5,
        label=f"Bias: {mean_diff:+.4f} ($p {p_str}$)",
    )
    ax.axhline(
        loa_upper,
        color="#d63031",
        linestyle="--",
        linewidth=1.2,
        label=f"+1.96 SD: {loa_upper:+.4f}",
    )
    ax.axhline(
        loa_lower,
        color="#00b894",
        linestyle="--",
        linewidth=1.2,
        label=f"-1.96 SD: {loa_lower:+.4f}",
    )
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)

    ax.set_xlabel(f"Mean of {m1_label} & {m2_label}", fontweight="bold", fontsize=9.5)
    ax.set_ylabel(f"Difference ({m1_label} − {m2_label})", fontweight="bold", fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="upper right")


def draw_concordance_scatter_panel(
    ax,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    pt_color: str = "#6c5ce7",
    pt_alpha: float = 0.80,
):
    """Draws a 1:1 identity concordance scatter panel with Pearson r and Spearman rho."""
    x = np.asarray(x_arr, dtype=float)
    y = np.asarray(y_arr, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]

    if len(x) < 3:
        ax.text(0.5, 0.5, "Insufficient paired observations", ha="center", va="center")
        return

    pt_size = 42 if len(x) <= 50 else 14
    ax.scatter(
        x,
        y,
        color=pt_color,
        edgecolors="black" if len(x) <= 100 else "none",
        linewidths=0.4,
        s=pt_size,
        alpha=pt_alpha,
    )

    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    span = max(1e-4, hi - lo)
    lo -= 0.08 * span
    hi += 0.08 * span

    ax.plot([lo, hi], [lo, hi], "r--", lw=1.3, label="Identity ($y = x$)")

    if np.var(x) > 1e-12 and np.var(y) > 1e-12:
        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        rho_val, _ = stats.spearmanr(x, y)
        x_line = np.linspace(lo, hi, 100)
        p_str = "< 0.001" if p_val < 0.001 else f"= {p_val:.4f}"
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color="#2d3436",
            lw=1.8,
            label=f"Fit: $r={r_val:.2f}, \\rho={rho_val:.2f}$ ($p {p_str}$)",
        )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(x_label, fontweight="bold", fontsize=9.5)
    ax.set_ylabel(y_label, fontweight="bold", fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="upper left")


def plot_weighted_vs_unweighted_bland_altman(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    tp_tag: str = "tp1",
) -> Path | None:
    """Generates a 6-panel Bland-Altman figure comparing Weighted vs. Unweighted subject means

    for e_axial, e_cross, e_perp1 (e_n1), e_perp2 (e_n2), |cos(alpha)|, and det(J) - 1.
    """
    pairs = [
        (f"{tp_tag}_wmean_axial_strain", f"{tp_tag}_mean_axial_strain", "Axial Strain ($\\epsilon_{\\text{axial}}$)"),
        (f"{tp_tag}_wmean_transverse_strain", f"{tp_tag}_mean_transverse_strain", "Cross Dilation ($\\epsilon_{\\text{cross}}$)"),
        (f"{tp_tag}_wmean_perp1_strain", f"{tp_tag}_mean_perp1_strain", "Max Transverse ($\\epsilon_{\\perp,1} / \\epsilon_{n1}$)"),
        (f"{tp_tag}_wmean_perp2_strain", f"{tp_tag}_mean_perp2_strain", "Min Transverse ($\\epsilon_{\\perp,2} / \\epsilon_{n2}$)"),
        (f"{tp_tag}_wmean_radial_alignment_cos", f"{tp_tag}_mean_radial_alignment_cos", "Radial Collinearity ($|\\cos\\alpha|$)"),
        (f"{tp_tag}_wmean_jacobian_vol_strain", f"{tp_tag}_mean_jacobian_vol_strain", "Volumetric Strain ($\\det(J) - 1$)"),
    ]
    valid_pairs = [p for p in pairs if p[0] in df_cohort.columns and p[1] in df_cohort.columns]
    if not valid_pairs:
        return None

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)
    axes = axes.ravel()

    for idx, (w_col, u_col, name) in enumerate(valid_pairs):
        draw_bland_altman_panel(
            axes[idx],
            df_cohort[w_col].to_numpy(),
            df_cohort[u_col].to_numpy(),
            "Weighted",
            "Unweighted",
            name,
            pt_color="#0984e3",
        )

    for i in range(len(valid_pairs), len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(
        f"Cohort ({mod_tag}, {tp_tag.upper()}): Bland–Altman Agreement of Weighted ($w_i$) vs. Unweighted Subject Means",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = images_dir / f"cohort_bland_altman_weighted_vs_unweighted_{tp_tag}_{mod_tag}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_modality_comparison_suite(
    df_merged: pd.DataFrame,
    mod_a: str,
    mod_b: str,
    metric_specs: list[tuple[str, str, str]],
    level_tag: str,
    images_dir: Path,
    pt_color: str = "#00b894",
    pt_alpha: float = 0.80,
) -> tuple[Path | None, Path | None]:
    """Generates both a 6-panel Bland-Altman figure and a 6-panel Concordance Scatter figure

    comparing Modality A (e.g. T1) vs. Modality B (e.g. T2) at Macro (Subject) or Micro (Vessel) level.
    """
    valid_specs = [s for s in metric_specs if s[0] in df_merged.columns and s[1] in df_merged.columns]
    if not valid_specs or len(df_merged) < 3:
        return None, None

    # 1. Bland-Altman 6-panel figure
    fig_ba, axes_ba = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)
    axes_ba = axes_ba.ravel()
    for idx, (col_a, col_b, label) in enumerate(valid_specs[:6]):
        draw_bland_altman_panel(
            axes_ba[idx],
            df_merged[col_a].to_numpy(),
            df_merged[col_b].to_numpy(),
            mod_a,
            mod_b,
            label,
            pt_color=pt_color,
            pt_alpha=pt_alpha,
        )
    for i in range(len(valid_specs), len(axes_ba)):
        axes_ba[i].set_visible(False)

    fig_ba.suptitle(
        f"Cohort ({level_tag}): Bland–Altman Agreement Between {mod_a} and {mod_b} SyN Registration",
        fontsize=13,
        fontweight="bold",
    )
    fig_ba.tight_layout()
    ba_path = images_dir / f"cohort_bland_altman_{mod_a}_vs_{mod_b}_{level_tag.lower().replace(' ', '_')}.png"
    fig_ba.savefig(ba_path)
    plt.close(fig_ba)

    # 2. Concordance Scatter 6-panel figure
    fig_sc, axes_sc = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)
    axes_sc = axes_sc.ravel()
    for idx, (col_a, col_b, label) in enumerate(valid_specs[:6]):
        draw_concordance_scatter_panel(
            axes_sc[idx],
            df_merged[col_a].to_numpy(),
            df_merged[col_b].to_numpy(),
            f"{mod_a} {label}",
            f"{mod_b} {label}",
            label,
            pt_color="#6c5ce7",
            pt_alpha=pt_alpha,
        )
    for i in range(len(valid_specs), len(axes_sc)):
        axes_sc[i].set_visible(False)

    fig_sc.suptitle(
        f"Cohort ({level_tag}): Linear Concordance Between {mod_a} and {mod_b} SyN Registration",
        fontsize=13,
        fontweight="bold",
    )
    fig_sc.tight_layout()
    sc_path = images_dir / f"cohort_concordance_{mod_a}_vs_{mod_b}_{level_tag.lower().replace(' ', '_')}.png"
    fig_sc.savefig(sc_path)
    plt.close(fig_sc)

    return ba_path, sc_path