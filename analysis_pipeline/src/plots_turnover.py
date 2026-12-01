"""
================================================================================
7T MRI ePVS Modular Pipeline: Volume Turnover Visualization Module
================================================================================
Contains modular, individual plotting functions for longitudinal volume turnover
and bridge concordance (comparing segmented fractional volume change ΔV / V1
against exact finite continuum volumetric strain det(J) - 1).
================================================================================
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis_context import SubjectContext


def plot_turnover_fate_distribution(
    df_matched: pd.DataFrame,
    df_disapp: pd.DataFrame,
    df_app: pd.DataFrame,
    prefix: str,
    images_dir: Path,
) -> Path | None:
    """Plot 1.1: Longitudinal Vessel Fate Distribution Donut Chart."""
    counts = [
        len(df_matched[df_matched["match_type"] == "persistent_1to1"]) if len(df_matched) > 0 else 0,
        len(df_matched[df_matched["match_type"] == "split_1_to_many"]) if len(df_matched) > 0 else 0,
        len(df_matched[df_matched["match_type"] == "merge_many_to_1"]) if len(df_matched) > 0 else 0,
        len(df_matched[df_matched["match_type"] == "complex_cluster"]) if len(df_matched) > 0 else 0,
        len(df_disapp),
        len(df_app),
    ]
    labels = ["1-to-1", "Splits", "Merges", "Clusters", "Disappeared", "Appeared"]
    colors = ["#0984e3", "#e17055", "#6c5ce7", "#fdcb6e", "#d63031", "#00b894"]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    total_c = sum(counts)
    valid_idx = [i for i, c in enumerate(counts) if c > 0]
    if valid_idx and total_c > 0:
        wedges, _ = ax.pie(
            [counts[i] for i in valid_idx],
            colors=[colors[i] for i in valid_idx],
            startangle=140,
            wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.5),
        )
        legend_labels = [f"{labels[i]}: {counts[i]} ({(counts[i]/total_c*100):.1f}%)" for i in valid_idx]
        ax.legend(
            wedges,
            legend_labels,
            title="Vessel Fate Categories",
            loc="center left",
            bbox_to_anchor=(0.95, 0.5),
            frameon=True,
            fontsize=10,
            title_fontproperties={"weight": "bold"},
        )
    ax.set_title(f"Subject {prefix}: Longitudinal Vessel Fate Distribution", fontsize=12, fontweight="bold")
    out_path = images_dir / f"{prefix}_turnover_fate_distribution.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_turnover_bivariate_trajectory(
    df_matched: pd.DataFrame,
    prefix: str,
    images_dir: Path,
) -> Path | None:
    """Plot 1.2: Persistent & Interacting Trajectory Scatter."""
    if len(df_matched) == 0:
        return None
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    type_colors = {
        "persistent_1to1": ("#0984e3", "1-to-1 Persistent"),
        "split_1_to_many": ("#e17055", "Splits (1-to-many)"),
        "merge_many_to_1": ("#6c5ce7", "Merges (many-to-1)"),
        "complex_cluster": ("#fdcb6e", "Complex Clusters"),
    }
    max_v = max(df_matched["tp1_vol_mm3"].max(), df_matched["tp2_vol_mm3"].max()) * 1.15
    ax.plot([0, max_v], [0, max_v], "r--", linewidth=1.5, label="Identity Line ($y = x$)")

    for mtype, (c_hex, lbl) in type_colors.items():
        sub = df_matched[df_matched["match_type"] == mtype]
        if len(sub) > 0:
            ax.scatter(
                sub["tp1_vol_mm3"],
                sub["tp2_vol_mm3"],
                color=c_hex,
                edgecolors="black",
                linewidths=0.5,
                s=40,
                alpha=0.85,
                label=lbl,
            )

    ax.set_xlim(0, max_v)
    ax.set_ylim(0, max_v)
    ax.set_xlabel("TP1 Volume (mm³)", fontweight="bold")
    ax.set_ylabel("TP2 Volume (mm³)", fontweight="bold")
    ax.set_title(f"Subject {prefix}: Vessel Trajectory by Category", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_turnover_bivariate_trajectory.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_turnover_delta_distribution(
    df_matched: pd.DataFrame,
    df_disapp: pd.DataFrame,
    df_app: pd.DataFrame,
    prefix: str,
    images_dir: Path,
) -> Path | None:
    """Plot 1.3: Volume Delta (ΔV) Distribution by Category."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    box_data, box_labels, box_cols = [], [], []
    for mtype, lbl, col in [
        ("persistent_1to1", "1-to-1", "#0984e3"),
        ("split_1_to_many", "Splits", "#e17055"),
        ("merge_many_to_1", "Merges", "#6c5ce7"),
        ("complex_cluster", "Clusters", "#fdcb6e"),
    ]:
        if len(df_matched) > 0:
            vals = df_matched[df_matched["match_type"] == mtype]["delta_vol_mm3"].to_numpy()
            if len(vals) > 0:
                box_data.append(vals)
                box_labels.append(lbl)
                box_cols.append(col)

    if len(df_disapp) > 0:
        box_data.append((-df_disapp["volume_mm3"]).to_numpy())
        box_labels.append("Disappeared")
        box_cols.append("#d63031")
    if len(df_app) > 0:
        box_data.append(df_app["volume_mm3"].to_numpy())
        box_labels.append("Appeared")
        box_cols.append("#00b894")

    if not box_data:
        plt.close(fig)
        return None

    bp = ax.boxplot(box_data, patch_artist=True, widths=0.45, showfliers=False)
    ax.set_xticks(range(1, len(box_labels) + 1))
    ax.set_xticklabels(box_labels, fontweight="bold")
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_ylabel("Volume Delta $\\Delta V$ (mm³)", fontweight="bold")
    ax.set_title(f"Subject {prefix}: Volume Delta Distribution by Category", fontsize=12, fontweight="bold")
    out_path = images_dir / f"{prefix}_turnover_delta_distribution.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_bridge_strain_by_fate_category(
    df_matched: pd.DataFrame,
    df_disapp: pd.DataFrame,
    df_vessel_strains_tp1: pd.DataFrame,
    prefix: str,
    images_dir: Path,
) -> Path | None:
    """Plot 1.4 (Bridge): Strain Signature Across Longitudinal Fate Categories."""
    if len(df_matched) == 0 or len(df_vessel_strains_tp1) == 0:
        return None

    fate_strains, fate_labels, fate_colors = [], [], []
    for mtype, lbl, col in [
        ("persistent_1to1", "1-to-1", "#0984e3"),
        ("split_1_to_many", "Splits", "#e17055"),
        ("merge_many_to_1", "Merges", "#6c5ce7"),
        ("complex_cluster", "Clusters", "#fdcb6e"),
    ]:
        sub_m = df_matched[df_matched["match_type"] == mtype]
        if len(sub_m) > 0:
            all_cids = set()
            for s_ids in sub_m["tp1_ids"]:
                for cid in str(s_ids).split(";"):
                    if cid.strip().isdigit():
                        all_cids.add(int(cid.strip()))
            sub_strains = df_vessel_strains_tp1[df_vessel_strains_tp1["comp_id"].isin(all_cids)]
            if len(sub_strains) > 0:
                fate_strains.append(sub_strains["mean_eps_transverse"].to_numpy())
                fate_labels.append(lbl)
                fate_colors.append(col)

    if len(df_disapp) > 0:
        dis_cids = set(df_disapp["tp1_id"].astype(int).tolist())
        sub_dis_strains = df_vessel_strains_tp1[df_vessel_strains_tp1["comp_id"].isin(dis_cids)]
        if len(sub_dis_strains) > 0:
            fate_strains.append(sub_dis_strains["mean_eps_transverse"].to_numpy())
            fate_labels.append("Disappeared")
            fate_colors.append("#d63031")

    if not fate_strains:
        return None

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    bp_fate = ax.boxplot(fate_strains, patch_artist=True, widths=0.45, showfliers=False)
    ax.set_xticks(range(1, len(fate_labels) + 1))
    ax.set_xticklabels(fate_labels, fontweight="bold")
    for patch, col in zip(bp_fate["boxes"], fate_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_ylabel("Vessel Transverse Dilation ($\\epsilon_{\\text{cross}}$)", fontweight="bold")
    ax.set_title(f"Subject {prefix}: Strain Signature by Longitudinal Fate", fontsize=12, fontweight="bold")
    out_path = images_dir / f"{prefix}_bridge_strain_by_fate_category.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_bridge_segmentation_vs_continuum_concordance(
    df_matched: pd.DataFrame,
    df_vessel_strains_tp1: pd.DataFrame,
    prefix: str,
    images_dir: Path,
) -> Path | None:
    """Plot 1.5 (Bridge): Exact Finite Continuum Volumetric Strain (det(J) - 1) vs Segmented Fractional Volume Change (ΔV / V1).

    In finite continuum kinematics, dV2 / dV1 = det(J), so ΔV / V1 = det(J) - 1 (Audit Point +8).
    """
    if len(df_matched) == 0 or len(df_vessel_strains_tp1) == 0:
        return None

    df_1to1 = df_matched[df_matched["match_type"] == "persistent_1to1"].copy()
    if len(df_1to1) == 0:
        return None

    df_1to1["cid_int"] = pd.to_numeric(df_1to1["tp1_ids"], errors="coerce")
    merged_bridge = pd.merge(df_1to1, df_vessel_strains_tp1, left_on="cid_int", right_on="comp_id")
    if len(merged_bridge) < 3:
        return None

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    x_seg = (merged_bridge["pct_vol_change"] / 100.0).to_numpy(dtype=float)

    vol_col = (
        "jacobian_volumetric_strain"
        if "jacobian_volumetric_strain" in merged_bridge.columns
        else "volumetric_strain_trE"
    )
    y_cnt = merged_bridge[vol_col].to_numpy(dtype=float)

    ax.scatter(
        x_seg,
        y_cnt,
        color="#00b894",
        edgecolors="black",
        linewidths=0.5,
        s=45,
        alpha=0.85,
        label="1-to-1 Persistent Vessels",
    )

    lim_val = max(float(np.nanmax(np.abs(x_seg))), float(np.nanmax(np.abs(y_cnt))), 0.20) * 1.15
    ax.plot([-lim_val, lim_val], [-lim_val, lim_val], "r--", linewidth=1.5, label="Exact Kinematic Identity ($y = x$)")

    valid_br = np.isfinite(x_seg) & np.isfinite(y_cnt)
    if np.sum(valid_br) >= 5 and np.var(x_seg[valid_br]) > 1e-6 and np.var(y_cnt[valid_br]) > 1e-6:
        slope, intercept, r_val, p_val, _ = stats.linregress(x_seg[valid_br], y_cnt[valid_br])
        x_fit = np.linspace(-lim_val, lim_val, 100)
        p_str = "< 0.001" if p_val < 0.001 else f"= {p_val:.4f}"
        ax.plot(
            x_fit,
            slope * x_fit + intercept,
            color="#2d3436",
            linewidth=2.0,
            label=f"Trend: $y = {slope:.2f}x {intercept:+.3f}$ ($r = {r_val:.2f}, p {p_str}$)",
        )

    ax.set_xlim(-lim_val, lim_val)
    ax.set_ylim(-lim_val, lim_val)
    ax.axvline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Segmented Fractional Volume Change ($\\Delta V / V_1$)", fontweight="bold")
    ax.set_ylabel("Continuum Finite Volumetric Strain ($\\det(J) - 1$)", fontweight="bold")
    ax.set_title(
        f"Subject {prefix}: Segmented $\\Delta V / V_1$ vs. Continuum $\\det(J) - 1$ Concordance",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=9, loc="upper left")
    out_path = images_dir / f"{prefix}_bridge_segmentation_vs_continuum_concordance.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cohort_turnover_waterfall(
    df_cohort: pd.DataFrame,
    images_dir: Path,
) -> Path | None:
    """Plot 1.6 (Cohort): Subject Turnover Waterfall Chart."""
    if len(df_cohort) == 0 or "macro_vol_pct_change" not in df_cohort.columns:
        return None

    fig, ax = plt.subplots(figsize=(max(8, len(df_cohort) * 0.8), 5), dpi=300)
    df_sorted = df_cohort.sort_values(by="macro_vol_pct_change", ascending=True).reset_index(drop=True)
    y_vals = df_sorted["macro_vol_pct_change"].to_numpy()
    x_ticks = np.arange(len(df_sorted))
    colors = ["#00b894" if v >= 0 else "#d63031" for v in y_vals]

    ax.bar(x_ticks, y_vals, color=colors, edgecolor="black", linewidth=0.8, width=0.6)
    ax.axhline(0, color="black", linestyle="-", linewidth=1.0)
    ax.axhline(
        np.mean(y_vals),
        color="#0984e3",
        linestyle="--",
        linewidth=1.5,
        label=f"Cohort Mean = {np.mean(y_vals):+.2f}%",
    )

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(df_sorted["subject_id"], rotation=45, ha="right", fontweight="bold")
    ax.set_ylabel("Longitudinal Volume Change (%)", fontweight="bold")
    ax.set_title("Cohort: Subject Volumetric Response Waterfall ($\\Delta V / V_1$)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    out_path = images_dir / "cohort_turnover_volume_waterfall.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cohort_turnover_fate_breakdown(
    df_cohort: pd.DataFrame,
    images_dir: Path,
) -> Path | None:
    """Plot 1.7 (Cohort): Cohort Fate Category Proportions Stacked Bar."""
    cat_cols = [
        "persistent_1to1_count",
        "split_count",
        "merge_count",
        "complex_cluster_count",
        "disappearing_count",
        "appearing_count",
    ]
    if len(df_cohort) == 0 or not all(c in df_cohort.columns for c in cat_cols):
        return None

    fig, ax = plt.subplots(figsize=(max(8, len(df_cohort) * 0.8), 5), dpi=300)
    subjs = df_cohort["subject_id"].tolist()
    x_idx = np.arange(len(subjs))

    bottom = np.zeros(len(df_cohort))
    bar_cols = ["#0984e3", "#e17055", "#6c5ce7", "#fdcb6e", "#d63031", "#00b894"]
    bar_lbls = ["1-to-1", "Splits", "Merges", "Clusters", "Disappeared", "Appeared"]

    for c_col, c_hex, c_lbl in zip(cat_cols, bar_cols, bar_lbls):
        vals = df_cohort[c_col].to_numpy()
        ax.bar(
            x_idx,
            vals,
            bottom=bottom,
            color=c_hex,
            label=c_lbl,
            edgecolor="white",
            linewidth=0.5,
            width=0.6,
        )
        bottom += vals

    ax.set_xticks(x_idx)
    ax.set_xticklabels(subjs, rotation=45, ha="right", fontweight="bold")
    ax.set_ylabel("Tracked Object Count", fontweight="bold")
    ax.set_title("Cohort: Longitudinal Vessel Fate Breakdown by Subject", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, bbox_to_anchor=(1.02, 1.0), loc="upper left", title="Fate Category")
    out_path = images_dir / "cohort_turnover_fate_breakdown.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_turnover_plots(
    context: SubjectContext | None,
    cohort_results: list[dict] | None,
    images_dir: Path,
    is_cohort: bool,
    aggregate_strains_func=None,
) -> list[Path]:
    """Master dispatch function for Volume Turnover & Bridge plots."""
    created: list[Path] = []

    if not is_cohort and context is not None:
        df_matched = context.shared_data.get("df_matched", pd.DataFrame())
        df_disapp = context.shared_data.get("df_disapp", pd.DataFrame())
        df_app = context.shared_data.get("df_app", pd.DataFrame())
        df_strains = context.shared_data.get("df_strains", pd.DataFrame())
        prefix = context.subject_id

        # Plot 1.1: Fate Distribution Donut
        p1 = plot_turnover_fate_distribution(df_matched, df_disapp, df_app, prefix, images_dir)
        if p1:
            created.append(p1)

        # Plot 1.2: Bivariate Trajectory Scatter
        p2 = plot_turnover_bivariate_trajectory(df_matched, prefix, images_dir)
        if p2:
            created.append(p2)

        # Plot 1.3: Volume Delta Boxplot
        p3 = plot_turnover_delta_distribution(df_matched, df_disapp, df_app, prefix, images_dir)
        if p3:
            created.append(p3)

        df_strains_tp1_raw = (
            df_strains[df_strains["timepoint_source"] == "tp1"].copy() if len(df_strains) > 0 else pd.DataFrame()
        )
        if aggregate_strains_func is not None:
            df_vessel_strains_tp1 = aggregate_strains_func(df_strains_tp1_raw)
        else:
            df_vessel_strains_tp1 = df_strains_tp1_raw

        # Plot 1.4: Strain Signature Across Longitudinal Fate Categories
        p4 = plot_bridge_strain_by_fate_category(df_matched, df_disapp, df_vessel_strains_tp1, prefix, images_dir)
        if p4:
            created.append(p4)

        # Plot 1.5: Segmentation vs Continuum Concordance (ΔV / V1 vs det(J) - 1)
        p5 = plot_bridge_segmentation_vs_continuum_concordance(
            df_matched, df_vessel_strains_tp1, prefix, images_dir
        )
        if p5:
            created.append(p5)

    elif is_cohort and cohort_results:
        df_cohort = pd.DataFrame(cohort_results)

        # Plot 1.6 (Cohort): Volume Change Waterfall
        cp1 = plot_cohort_turnover_waterfall(df_cohort, images_dir)
        if cp1:
            created.append(cp1)

        # Plot 1.7 (Cohort): Fate Breakdown Stacked Bar
        cp2 = plot_cohort_turnover_fate_breakdown(df_cohort, images_dir)
        if cp2:
            created.append(cp2)

    return created