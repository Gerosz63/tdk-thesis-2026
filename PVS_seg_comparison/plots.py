#!/usr/bin/env python3
"""Visualization Pipeline for ePVS Segmentation & Parcellation Results.

Generates:
1. Bland-Altman Plots (Inter-model volume and count agreement + Limits of Agreement)
2. Violin Plots (Lesion cluster size distributions & Forbidden Zone FDR across inputs)
3. Radar Plots (STRIVE vs. Forbidden regional burden profiles)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

model_name_anonim_map = {
    "Eric": "Model A",
    "Valentin": "Model B",
}


# Configure publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
})
sns.set_theme(style="ticks", palette="muted")


# =====================================================================
# 1. Bland-Altman Agreement Plots
# =====================================================================
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _draw_bland_altman_grid(
    df_data: pd.DataFrame,
    metrics: list,
    plot_title_prefix: str,
    output_filepath: Path,
):
    """Renders and saves a Bland-Altman grid for two models across all input permutations."""
    models = df_data["model_id"].unique()
    if len(models) < 2:
        print(f"[-] Skipping Bland-Altman for {plot_title_prefix}: Needs at least 2 models.")
        return

    m1, m2 = models[0], models[1]
    input_types = df_data["input_type"].unique()

    fig, axes = plt.subplots(
        nrows=len(input_types),
        ncols=2,
        figsize=(12, 3.5 * len(input_types)),
        squeeze=False,
    )

    for row_idx, itype in enumerate(input_types):
        df_sub = df_data[df_data["input_type"] == itype]
        pivot_df = df_sub.pivot(index="session_id", columns="model_id")

        for col_idx, (col_name, label_name) in enumerate(metrics):
            ax = axes[row_idx, col_idx]

            try:
                vals_m1 = pivot_df[col_name][m1].dropna()
                vals_m2 = pivot_df[col_name][m2].dropna()
            except KeyError:
                continue

            common_idx = vals_m1.index.intersection(vals_m2.index)
            if len(common_idx) == 0:
                continue

            s1 = vals_m1.loc[common_idx].to_numpy()
            s2 = vals_m2.loc[common_idx].to_numpy()

            mean_vals = (s1 + s2) / 2.0
            diff_vals = s2 - s1  # M2 - M1

            mean_diff = float(np.mean(diff_vals))
            std_diff = float(np.std(diff_vals, ddof=1)) if len(diff_vals) > 1 else 0.0
            upper_loa = mean_diff + 1.96 * std_diff
            lower_loa = mean_diff - 1.96 * std_diff

            # Scatter observations
            ax.scatter(
                mean_vals, diff_vals, color="#2b5c8f", alpha=0.75, edgecolors="k", s=45
            )

            # Bland-Altman reference lines
            ax.axhline(
                mean_diff,
                color="#d95f02",
                linestyle="--",
                linewidth=1.5,
                label=f"Bias: {mean_diff:.1f}",
            )
            ax.axhline(
                upper_loa,
                color="#7570b3",
                linestyle=":",
                linewidth=1.3,
                label=f"+1.96 SD: {upper_loa:.1f}",
            )
            ax.axhline(
                lower_loa,
                color="#7570b3",
                linestyle=":",
                linewidth=1.3,
                label=f"-1.96 SD: {lower_loa:.1f}",
            )
            ax.axhline(0, color="gray", linestyle="-", linewidth=0.8, alpha=0.7)

            ax.set_title(f"{label_name} | {itype}")
            ax.set_xlabel(f"Mean ({model_name_anonim_map[m1]} and {model_name_anonim_map[m2]})")
            ax.set_ylabel(f"Diff ({model_name_anonim_map[m2]} - {model_name_anonim_map[m1]})")
            ax.legend(loc="upper right", frameon=True, fontsize=8)
            sns.despine(ax=ax)

    fig.suptitle(plot_title_prefix, fontsize=14, y=1.005, weight="bold")
    plt.tight_layout()
    plt.savefig(output_filepath, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Bland-Altman Plot: {output_filepath.name}")


def plot_bland_altman(df_single: pd.DataFrame, output_dir: Path):
    """Generates Bland-Altman plots separated by time point across 3 biological filters:

    1. Raw totals (unfiltered).
    2. Excluding all forbidden zones (pure parenchyma).
    3. Excluding only extra-cerebral and ventricular spaces.
    """
    df = df_single.copy()

    # 1. Extract Time Point (TP) from session_id if not an explicit column
    if "tp" not in df.columns:
        extracted = df["session_id"].astype(str).str.extract(
            r"(tp[-_]?\d+|ses[-_]?\d+)", flags=re.IGNORECASE
        )[0]
        df["tp"] = extracted.fillna("tp_all").str.lower().str.replace("-", "").str.replace("_", "")

    # 2. Derive filtered metric columns
    # Exclusion 1: All forbidden zones
    forb_vol = df["forbidden_total_vol_mm3"] if "forbidden_total_vol_mm3" in df.columns else 0.0
    forb_cnt = df["forbidden_total_count"] if "forbidden_total_count" in df.columns else 0
    df["vol_no_forbidden"] = np.maximum(0.0, df["total_epvs_vol_mm3"] - forb_vol)
    df["count_no_forbidden"] = np.maximum(0, df["epvs_cluster_count"] - forb_cnt)

    # Exclusion 2: Only extra-cerebral and ventricles
    ec_vent_vol = (
        df.get("forbidden_extra_cerebral_vol_mm3", 0.0).fillna(0.0)
        + df.get("forbidden_ventricles_vol_mm3", 0.0).fillna(0.0)
    )
    ec_vent_cnt = (
        df.get("forbidden_extra_cerebral_count", 0).fillna(0)
        + df.get("forbidden_ventricles_count", 0).fillna(0)
    )
    df["vol_no_ec_vent"] = np.maximum(0.0, df["total_epvs_vol_mm3"] - ec_vent_vol)
    df["count_no_ec_vent"] = np.maximum(0, df["epvs_cluster_count"] - ec_vent_cnt)

    # Configuration for the 3 requested variations
    filter_scenarios = [
        {
            "suffix": "total",
            "vol_col": "total_epvs_vol_mm3",
            "count_col": "epvs_cluster_count",
            "title_tag": "Total Detected ePVS (Unfiltered)",
            "file_tag": "bland_altman_total",
        },
        {
            "suffix": "no_forbidden",
            "vol_col": "vol_no_forbidden",
            "count_col": "count_no_forbidden",
            "title_tag": "Excluding All Forbidden Zones",
            "file_tag": "bland_altman_no_forbidden",
        },
        {
            "suffix": "no_ec_vent",
            "vol_col": "vol_no_ec_vent",
            "count_col": "count_no_ec_vent",
            "title_tag": "Excluding Extra-Cerebral & Ventricles",
            "file_tag": "bland_altman_no_extracerebral_ventricles",
        },
    ]

    time_points = sorted(df["tp"].unique())

    # Generate grid for each Time Point and each Filter scenario
    for tp in time_points:
        df_tp = df[df["tp"] == tp]

        for sc in filter_scenarios:
            metrics_cfg = [
                (sc["vol_col"], f"PVS Volume ($mm^3$) [{sc['title_tag']}]"),
                (sc["count_col"], f"Cluster Count [{sc['title_tag']}]"),
            ]
            title = f"Bland-Altman: {sc['title_tag']} | Timepoint: {tp.upper()}"
            out_file = output_dir / f"{sc['file_tag']}_{tp}.png"

            _draw_bland_altman_grid(
                df_data=df_tp,
                metrics=metrics_cfg,
                plot_title_prefix=title,
                output_filepath=out_file,
            )


# =====================================================================
# 2. Violin Plots (Lesion Morphometry & Biological Sanity)
# =====================================================================
def plot_violin_morphometry(df_single: pd.DataFrame, output_dir: Path):
    """Generates violin plots of cluster volume and forbidden-zone FDR across models/inputs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_single["model_name"] = df_single["model_id"].map(lambda x: model_name_anonim_map[x])
    # A. Cluster Size Distribution (Mean Cluster Volume mm3)
    sns.violinplot(
        data=df_single,
        x="input_type",
        y="mean_cluster_vol_mm3",
        hue="model_name",
        split=len(df_single["model_id"].unique()) == 2,
        inner="quartile",
        palette="Blues",
        ax=axes[0],
    )
    axes[0].set_title("Mean Cluster Volume Across Input Permutations")
    axes[0].set_xlabel("Input Permutation")
    axes[0].set_ylabel("Mean Cluster Volume ($mm^3$)")
    axes[0].legend(title="Model", frameon=True)

    # B. Forbidden Zone False Discovery Rate (%)
    if "forbidden_fdr_vol_pct" in df_single.columns:
        sns.violinplot(
            data=df_single,
            x="input_type",
            y="forbidden_fdr_vol_pct",
            hue="model_name",
            split=len(df_single["model_id"].unique()) == 2,
            inner="quartile",
            palette="Reds",
            ax=axes[1],
        )
        axes[1].set_title("Forbidden Zone Leakage Rate (Biological FDR %)")
        axes[1].set_xlabel("Input Permutation")
        axes[1].set_ylabel("False Discovery Rate (% Volume in Prohibited Regions)")
        axes[1].legend(title="Model", frameon=True)

    for ax in axes:
        sns.despine(ax=ax)

    plt.tight_layout()
    save_path = output_dir / "violin_morphometry_and_fdr.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Violin Plots: {save_path.name}")


# =====================================================================
# 3. Radar Plot (Regional Burden Profiles)
# =====================================================================
def plot_regional_radar(df_single: pd.DataFrame, output_dir: Path):
    """Generates radar charts mapping STRIVE vs. Forbidden zone distributions."""
    target_regions = {
        "strive_centrum_semiovale_vol_mm3": "CSO (STRIVE)",
        "strive_basal_ganglia_vol_mm3": "Basal Ganglia (STRIVE)",
        "strive_brainstem_vol_mm3": "Brainstem (STRIVE)",
        "forbidden_ventricles_vol_mm3": "Ventricles (Forbidden)",
        "forbidden_cortical_ribbon_vol_mm3": "Cortex (Forbidden)",
        "forbidden_corpus_callosum_vol_mm3": "Corpus Callosum (Forbidden)",
        "forbidden_extra_cerebral_vol_mm3": "Extra-Cerebral (Forbidden)",
    }

    available_cols = [c for c in target_regions.keys() if c in df_single.columns]
    if len(available_cols) < 3:
        print("[-] Skipping Radar Plot: Insufficient anatomical columns found.")
        return

    categories = [target_regions[c] for c in available_cols]
    num_vars = len(categories)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close the radar loop

    models = df_single["model_id"].unique()
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(7 * len(models), 6),
        subplot_kw=dict(polar=True),
        squeeze=False,
    )

    palette = sns.color_palette("Set2", n_colors=df_single["input_type"].nunique())
    input_types = df_single["input_type"].unique()

    for idx, model in enumerate(models):
        ax = axes[0, idx]
        df_m = df_single[df_single["model_id"] == model]

        for color, itype in zip(palette, input_types):
            df_sub = df_m[df_m["input_type"] == itype]
            if df_sub.empty:
                continue

            # Compute mean regional volumes
            mean_vals = df_sub[available_cols].mean().to_numpy().tolist()
            mean_vals += mean_vals[:1]  # Close loop

            ax.plot(angles, mean_vals, color=color, linewidth=2, label=itype)
            ax.fill(angles, mean_vals, color=color, alpha=0.15)

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, size=9)
        ax.set_title(f"Model: {model}", y=1.1, weight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), frameon=True, fontsize=9)

    plt.tight_layout()
    save_path = output_dir / "radar_regional_burden.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Radar Plot: {save_path.name}")


# =====================================================================
# 4. Pairwise Concordance Heatmap / Stripplot
# =====================================================================
def plot_pairwise_metrics(df_pairwise: pd.DataFrame, output_dir: Path):
    """Plots Voxel DSC and Lesion F1 distributions across pairwise comparisons."""
    if df_pairwise is None or df_pairwise.empty:
        return

    df_pairwise["condition"] = df_pairwise["condition"].map(lambda x: (model_name_anonim_map[x] if x in model_name_anonim_map.keys() else x))

    preferred_order = [
        "Inter-Model",
        "Skull-Stripping_Effect",
        "Orientation_Sensitivity",
        "Orientation_Sensitivity_Stripped",
        "Skull-Stripping_Effect_LPS",
        "N4_Bias_Correction_Effect",
    ]
    present = df_pairwise["comparison_type"].unique().tolist()
    comp_order = [c for c in preferred_order if c in present] + [
        c for c in present if c not in preferred_order
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # A. Voxel-wise Dice Concordance
    sns.boxplot(
        data=df_pairwise,
        x="comparison_type",
        y="voxel_dsc",
        hue="condition",
        order=comp_order,
        palette="Greens",
        ax=axes[0],
    )
    axes[0].set_title("Voxel-Wise Overlap (Dice Score)")
    axes[0].set_xlabel("Comparison Category")
    axes[0].set_ylabel("Dice Similarity Coefficient (DSC)")
    axes[0].legend(title="Condition", frameon=True)

    # B. Lesion-wise F1 Concordance (Connected Components)
    sns.boxplot(
        data=df_pairwise,
        x="comparison_type",
        y="lesion_f1",
        hue="condition",
        order=comp_order,
        palette="Purples",
        ax=axes[1],
    )
    axes[1].set_title("Instance Detection Agreement (Lesion-Wise F1)")
    axes[1].set_xlabel("Comparison Category")
    axes[1].set_ylabel("Lesion-Wise F1-Score")
    axes[1].legend(title="Condition", frameon=True)

    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        sns.despine(ax=ax)

    plt.tight_layout()
    save_path = output_dir / "pairwise_concordance_metrics.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Pairwise Metrics Plot: {save_path.name}")


# =====================================================================
# CLI Entry Point
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Visualize ePVS Model and Input Comparisons from Summary CSVs."
    )
    parser.add_argument(
        "--single-csv",
        "-s",
        type=Path,
        default="./Results/epvs_single_scan_metrics.csv",
        help="Path to epvs_single_scan_metrics.csv",
    )
    parser.add_argument(
        "--pairwise-csv",
        "-p",
        type=Path,
        default="./Results/epvs_pairwise_comparisons.csv",
        help="Optional path to epvs_pairwise_comparisons.csv",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default="./Results",
        help="Directory where output PNG plots will be saved.",
    )

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading single scan metrics from: {args.single_csv}")
    df_single = pd.read_csv(args.single_csv)

    df_pairwise = None
    if args.pairwise_csv and args.pairwise_csv.is_file():
        print(f"Reading pairwise metrics from: {args.pairwise_csv}")
        df_pairwise = pd.read_csv(args.pairwise_csv)

    # Generate Figures
    plot_bland_altman(df_single, args.output_dir)
    plot_violin_morphometry(df_single, args.output_dir)
    plot_regional_radar(df_single, args.output_dir)
    if df_pairwise is not None:
        plot_pairwise_metrics(df_pairwise, args.output_dir)

    print(f"\nAll plots successfully saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()