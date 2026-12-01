"""
================================================================================
7T MRI ePVS Modular Pipeline: DTI Microstructure & Strain Coupling Plots
================================================================================
Renders subject-level and cohort-level visualizations for:
  - Plot 3.1: MD (and ΔMD) vs. Log-Jacobian ln(det J)
  - Plot 3.2: FA vs. Log-Jacobian ln(det J) and Cross-Sectional Anisotropy
  - Plot 3.3: 32-Station Centerline Arc-Length Profile of 3D Strain-to-Diffusion
              Angle gamma (°) and Collinearity |cos(gamma)| (plus Tangent-to-V1)
  - Plot 3.4: Distribution of 3D Strain-to-Diffusion Angle gamma vs. Null Baseline
================================================================================
"""

from pathlib import Path
import gzip
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.config as config
from src.analysis_context import SubjectContext
from src.plots_strain import _fit_and_plot_trend, _marker_sizes, add_null_stats_textbox


def plot_dti_md_vs_log_jacobian(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 3.1 (Subject PVS Object-Wise): 3-Panel Correlation of Vessel-Level MD_TP1, MD_TP2, and ΔMD vs. ln(det J)."""
    req = ["mean_md_tp1", "mean_md_tp2", "delta_md", "mean_log_jacobian"]
    if len(df_1) < 3 or not all(c in df_1.columns for c in req):
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if (is_weighted and "vessel_weight" in df_1.columns) else None
    pt_sizes = _marker_sizes(df_1, is_weighted)
    c_cal = df_1["mean_caliber_mm"].to_numpy(dtype=float)
    y_lj = df_1["mean_log_jacobian"].to_numpy(dtype=float)

    panels = [
        ("mean_md_tp1", "PVS Object $\\text{MD}_{\\text{TP1}}$ ($\\text{mm}^2/\\text{s}$)", "Baseline $\\text{MD}_{\\text{TP1}}$", "viridis"),
        ("mean_md_tp2", "PVS Object $\\text{MD}_{\\text{TP2}}$ ($\\text{mm}^2/\\text{s}$)", "Follow-Up $\\text{MD}_{\\text{TP2}}$", "viridis"),
        ("delta_md", "PVS Object $\\Delta\\text{MD} = \\text{MD}_{\\text{TP2}} - \\text{MD}_{\\text{TP1}}$", "Longitudinal Shift $\\Delta\\text{MD}$", "plasma"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=300)
    for ax, (x_col, x_lbl, title_str, cmap_name) in zip(axes, panels):
        x_arr = df_1[x_col].to_numpy(dtype=float)
        sc = ax.scatter(
            x_arr, y_lj, c=c_cal, cmap=cmap_name, s=pt_sizes, alpha=0.82, edgecolors="black", linewidths=0.35
        )
        plt.colorbar(sc, ax=ax, label="Caliber (mm)")
        _fit_and_plot_trend(ax, x_arr, y_lj, w_vec, color="#d63031")
        ax.axhline(0, color="gray", linestyle="--", lw=0.9)
        if x_col == "delta_md":
            ax.axvline(0, color="gray", linestyle=":", lw=0.9)
        ax.set_xlabel(x_lbl, fontweight="bold")
        ax.set_ylabel("PVS Object $\\ln\\det(J)$", fontweight="bold")
        ax.set_title(f"{title_str} vs. $\\ln\\det(J)$ ($n={len(df_1)}$ vessels)", fontweight="bold", fontsize=10.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        f"Subject {prefix} ({mod_tag}): PVS Object-Wise Mean Diffusivity (TP1, TP2, $\\Delta\\text{{MD}}$) vs. $\\ln\\det(J)${w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = images_dir / f"{prefix}_dti_md_vs_log_jacobian{w_suf}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_dti_fa_vs_log_jacobian_objectwise(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 3.1B (Subject PVS Object-Wise): 3-Panel Correlation of Vessel-Level FA_TP1, FA_TP2, and ΔFA vs. ln(det J)."""
    req = ["mean_fa_tp1", "mean_fa_tp2", "delta_fa", "mean_log_jacobian"]
    if len(df_1) < 3 or not all(c in df_1.columns for c in req):
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if (is_weighted and "vessel_weight" in df_1.columns) else None
    pt_sizes = _marker_sizes(df_1, is_weighted)
    c_cal = df_1["mean_caliber_mm"].to_numpy(dtype=float)
    y_lj = df_1["mean_log_jacobian"].to_numpy(dtype=float)

    panels = [
        ("mean_fa_tp1", "PVS Object $\\text{FA}_{\\text{TP1}}$", "Baseline $\\text{FA}_{\\text{TP1}}$", "viridis"),
        ("mean_fa_tp2", "PVS Object $\\text{FA}_{\\text{TP2}}$", "Follow-Up $\\text{FA}_{\\text{TP2}}$", "viridis"),
        ("delta_fa", "PVS Object $\\Delta\\text{FA} = \\text{FA}_{\\text{TP2}} - \\text{FA}_{\\text{TP1}}$", "Longitudinal Shift $\\Delta\\text{FA}$", "plasma"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=300)
    for ax, (x_col, x_lbl, title_str, cmap_name) in zip(axes, panels):
        x_arr = df_1[x_col].to_numpy(dtype=float)
        sc = ax.scatter(
            x_arr, y_lj, c=c_cal, cmap=cmap_name, s=pt_sizes, alpha=0.82, edgecolors="black", linewidths=0.35
        )
        plt.colorbar(sc, ax=ax, label="Caliber (mm)")
        _fit_and_plot_trend(ax, x_arr, y_lj, w_vec, color="#2d3436")
        ax.axhline(0, color="gray", linestyle="--", lw=0.9)
        if x_col == "delta_fa":
            ax.axvline(0, color="gray", linestyle=":", lw=0.9)
        ax.set_xlabel(x_lbl, fontweight="bold")
        ax.set_ylabel("PVS Object $\\ln\\det(J)$", fontweight="bold")
        ax.set_title(f"{title_str} vs. $\\ln\\det(J)$ ($n={len(df_1)}$ vessels)", fontweight="bold", fontsize=10.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        f"Subject {prefix} ({mod_tag}): PVS Object-Wise Fractional Anisotropy (TP1, TP2, $\\Delta\\text{{FA}}$) vs. $\\ln\\det(J)${w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = images_dir / f"{prefix}_dti_fa_vs_log_jacobian{w_suf}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cohort_micro_objects_dti_vs_log_jacobian(
    df_micro_tp1: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    metric_family: str = "MD",
    is_weighted: bool = False,
) -> Path | None:
    """Plot 3.5B / 3.6B (Cohort Pooled PVS Object-Wise Micro): 3-Panel Correlation of All Pooled

    PVS Objects Across the Cohort (TP1, TP2, and Δ vs. ln(det J)) for MD or FA.
    """
    if len(df_micro_tp1) < 5 or "mean_log_jacobian" not in df_micro_tp1.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Global Cohort Weighted $w_i^{\\text{cohort}}$]" if is_weighted else ""

    w_col = "cohort_vessel_weight" if "cohort_vessel_weight" in df_micro_tp1.columns else "vessel_weight"
    w_vec = df_micro_tp1[w_col].to_numpy(dtype=float) if (is_weighted and w_col in df_micro_tp1.columns) else None
    pt_sizes = (12.0 + 36.0 * np.clip(w_vec, 0.0, 1.0)) if (is_weighted and w_vec is not None) else np.full(len(df_micro_tp1), 18.0)
    y_lj = df_micro_tp1["mean_log_jacobian"].to_numpy(dtype=float)

    if metric_family.upper() == "MD":
        panels = [
            ("mean_md_tp1", "PVS Object $\\text{MD}_{\\text{TP1}}$ ($\\text{mm}^2/\\text{s}$)", "Pooled PVS $\\text{MD}_{\\text{TP1}}$", "#0984e3"),
            ("mean_md_tp2", "PVS Object $\\text{MD}_{\\text{TP2}}$ ($\\text{mm}^2/\\text{s}$)", "Pooled PVS $\\text{MD}_{\\text{TP2}}$", "#00b894"),
            ("delta_md", "PVS Object $\\Delta\\text{MD} = \\text{MD}_{\\text{TP2}} - \\text{MD}_{\\text{TP1}}$", "Pooled PVS $\\Delta\\text{MD}$", "#e17055"),
        ]
        fname = f"cohort_dti_micro_objects_md_vs_log_jacobian{w_suf}.png"
        sup_title = f"Cohort Pooled PVS Objects ({mod_tag}, $n={len(df_micro_tp1)}$ vessels): Object-Wise MD vs. $\\ln\\det(J)${w_lbl}"
    else:
        panels = [
            ("mean_fa_tp1", "PVS Object $\\text{FA}_{\\text{TP1}}$", "Pooled PVS $\\text{FA}_{\\text{TP1}}$", "#6c5ce7"),
            ("mean_fa_tp2", "PVS Object $\\text{FA}_{\\text{TP2}}$", "Pooled PVS $\\text{FA}_{\\text{TP2}}$", "#00cec9"),
            ("delta_fa", "PVS Object $\\Delta\\text{FA} = \\text{FA}_{\\text{TP2}} - \\text{FA}_{\\text{TP1}}$", "Pooled PVS $\\Delta\\text{FA}$", "#d63031"),
        ]
        fname = f"cohort_dti_micro_objects_fa_vs_log_jacobian{w_suf}.png"
        sup_title = f"Cohort Pooled PVS Objects ({mod_tag}, $n={len(df_micro_tp1)}$ vessels): Object-Wise FA vs. $\\ln\\det(J)${w_lbl}"

    if not all(p[0] in df_micro_tp1.columns for p in panels):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=300)
    for ax, (x_col, x_lbl, title_str, col_hex) in zip(axes, panels):
        x_arr = df_micro_tp1[x_col].to_numpy(dtype=float)
        ax.scatter(
            x_arr,
            y_lj,
            color=col_hex,
            s=pt_sizes,
            alpha=0.38 if len(df_micro_tp1) > 150 else 0.75,
            edgecolors="none" if len(df_micro_tp1) > 150 else "black",
            linewidths=0.3,
            label=f"PVS Objects ($n={len(df_micro_tp1)}$)",
        )
        _fit_and_plot_trend(ax, x_arr, y_lj, w_vec, color="#2d3436")
        ax.axhline(0, color="gray", linestyle="--", lw=0.9)
        if "delta" in x_col:
            ax.axvline(0, color="gray", linestyle=":", lw=0.9)
        ax.set_xlabel(x_lbl, fontweight="bold")
        ax.set_ylabel("PVS Object $\\ln\\det(J)$", fontweight="bold")
        ax.set_title(f"{title_str} vs. $\\ln\\det(J)$", fontweight="bold", fontsize=10.5)
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(sup_title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = images_dir / fname
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

def plot_dti_fa_vs_strain_metrics(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 3.2: 3-Panel Correlation of Baseline FA_TP1 vs. ln(det J), Cross-Sectional Anisotropy, and |cos(alpha)|."""
    if len(df_1) < 3 or "mean_fa_tp1" not in df_1.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if (is_weighted and "vessel_weight" in df_1.columns) else None
    pt_sizes = _marker_sizes(df_1, is_weighted)
    x_fa = df_1["mean_fa_tp1"].to_numpy(dtype=float)

    panels = [
        ("mean_log_jacobian", "Log-Jacobian $\\ln\\det(J)$", "#0984e3"),
        ("anisotropy_index", "Cross-Sectional Strain Anisotropy $|\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}|$", "#e17055"),
        ("mean_radial_alignment_cos", "Radial Strain Collinearity $|\\cos\\alpha|$", "#6c5ce7"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    for ax, (y_col, y_lbl, col_hex) in zip(axes, panels):
        y_arr = df_1[y_col].to_numpy(dtype=float)
        ax.scatter(x_fa, y_arr, color=col_hex, s=pt_sizes, alpha=0.80, edgecolors="black", linewidths=0.4)
        _fit_and_plot_trend(ax, x_fa, y_arr, w_vec, color="#2d3436")
        ax.set_xlabel("Baseline Fractional Anisotropy $\\text{FA}_{\\text{TP1}}$", fontweight="bold")
        ax.set_ylabel(y_lbl, fontweight="bold")
        ax.set_title(f"$\\text{{FA}}_{{\\text{{TP1}}}}$ vs. {y_lbl.split('$')[0].strip()}", fontweight="bold", fontsize=10.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(f"Subject {prefix} ({mod_tag}): Microstructural Anisotropy (FA) vs. Continuum Deformation{w_lbl}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = images_dir / f"{prefix}_dti_fa_vs_strain_metrics{w_suf}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_subject_dti_cosine_profile(
    dti_arc_profiles: list,
    df_1: pd.DataFrame,
    profile_key: str,
    df_col: str,
    color_hex: str,
    label_tex: str,
    title_label: str,
    fname_tag: str,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Shared single-panel cosine-only [0, 1] arc-length plotter for Subject gamma and delta."""
    tp1_profs = [p for p in dti_arc_profiles if p.get("timepoint_source") == "tp1"]
    if not tp1_profs:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    M = config.SPLINE_EVAL_POINTS
    x_pct = np.linspace(0.0, 100.0, M)

    c_list = [p[profile_key] for p in tp1_profs if len(p.get(profile_key, [])) == M and np.any(np.isfinite(p[profile_key]))]
    w_list = [p.get("vessel_weight", 1.0) for p in tp1_profs if len(p.get(profile_key, [])) == M and np.any(np.isfinite(p[profile_key]))]
    if not c_list:
        return None

    mat, w_arr = np.array(c_list, dtype=float), np.array(w_list, dtype=float)
    m_out, ci_out = np.zeros(M), np.zeros(M)
    for m_i in range(M):
        ok = np.isfinite(mat[:, m_i])
        if np.any(ok):
            if is_weighted:
                wk = w_arr[ok]
                ws = max(1e-12, float(np.sum(wk)))
                mc = float(np.sum(mat[ok, m_i] * wk) / ws)
                ne = (ws ** 2) / max(1e-12, float(np.sum(wk ** 2)))
                sc = float(np.sqrt(np.sum(wk * ((mat[ok, m_i] - mc) ** 2)) / ws))
                m_out[m_i], ci_out[m_i] = mc, 1.96 * sc / np.sqrt(max(1.0, ne))
            else:
                m_out[m_i] = float(np.mean(mat[ok, m_i]))
                ci_out[m_i] = 1.96 * float(np.std(mat[ok, m_i])) / np.sqrt(int(np.sum(ok)))

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    ax.plot(x_pct, m_out, color=color_hex, lw=2.4, label=label_tex)
    ax.fill_between(x_pct, np.clip(m_out - ci_out, 0.0, 1.0), np.clip(m_out + ci_out, 0.0, 1.0), color=color_hex, alpha=0.24)
    ax.axhline(0.5, color="#636e72", linestyle="--", lw=1.2, label="3D Random Axis Null ($\\mu_0 = 0.500$)")
    ax.axhline(1.0, color="#00b894", linestyle=":", lw=1.0, label="Parallel ($1.0$) | Perpendicular ($0.0$)")

    if len(df_1) > 0 and df_col in df_1.columns:
        w_vec = df_1["vessel_weight"].to_numpy() if (is_weighted and "vessel_weight" in df_1.columns) else None
        add_null_stats_textbox(ax, df_1[df_col].to_numpy(), mu0=0.5, mu0_label="$0.500$", weights=w_vec, loc="upper right")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Normalized Arc-Length Position Along Vessel Spine (%)", fontweight="bold")
    ax.set_ylabel(f"{label_tex} (Mean ± 95% CI){w_lbl}", fontweight="bold")
    ax.set_title(f"Subject {prefix} ({mod_tag}): {title_label} Profile (TP1){w_lbl}", fontsize=10.8, fontweight="bold")
    ax.legend(frameon=True, loc="lower right", fontsize=8.5)
    out_path = images_dir / f"{prefix}_dti_{fname_tag}_arclength_profile{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_cohort_dti_cosine_profile(
    subj_dti_arc_records: list,
    df_cohort: pd.DataFrame,
    profile_key: str,
    cohort_col: str,
    color_hex: str,
    label_tex: str,
    title_label: str,
    fname_tag: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Shared single-panel cosine-only [0, 1] arc-length plotter for Cohort gamma and delta."""
    if not subj_dti_arc_records:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    M = config.SPLINE_EVAL_POINTS
    x_pct = np.linspace(0.0, 100.0, M)

    subj_curves, subj_ids = [], []
    for sid, profs in subj_dti_arc_records:
        cm = np.array([p[profile_key] for p in profs if len(p.get(profile_key, [])) == M and np.any(np.isfinite(p[profile_key]))], dtype=float)
        wp = np.array([p.get("vessel_weight", 1.0) for p in profs if len(p.get(profile_key, [])) == M and np.any(np.isfinite(p[profile_key]))], dtype=float)
        if len(cm) == 0:
            continue
        sc = np.zeros(M)
        for m_i in range(M):
            ok = np.isfinite(cm[:, m_i])
            if np.any(ok):
                sc[m_i] = (
                    np.sum(cm[ok, m_i] * wp[ok]) / max(1e-12, float(np.sum(wp[ok])))
                    if is_weighted else float(np.mean(cm[ok, m_i]))
                )
        subj_curves.append(sc)
        subj_ids.append(sid)

    if not subj_curves:
        return None

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=300)
    cmap_sub = plt.get_cmap("tab20", max(1, len(subj_curves)))
    for idx_s, (sid, curve) in enumerate(zip(subj_ids, subj_curves)):
        ax.plot(x_pct, curve, color=cmap_sub(idx_s), lw=1.1, alpha=0.35, label=sid)

    mat_c = np.array(subj_curves, dtype=float)
    mc_mean = np.mean(mat_c, axis=0)
    mc_ci = 1.96 * np.std(mat_c, axis=0) / np.sqrt(len(mat_c))

    ax.plot(x_pct, mc_mean, color="#2d3436", lw=3.0, label=f"Cohort Mean {label_tex}")
    ax.fill_between(x_pct, np.clip(mc_mean - mc_ci, 0.0, 1.0), np.clip(mc_mean + mc_ci, 0.0, 1.0), color=color_hex, alpha=0.28, label="Cohort 95% CI")
    ax.axhline(0.5, color="#636e72", linestyle="--", lw=1.2, label="3D Random Null ($\\mu_0 = 0.500$)")

    if cohort_col in df_cohort.columns:
        add_null_stats_textbox(ax, df_cohort[cohort_col].to_numpy(), mu0=0.5, mu0_label="$0.500$", weights=None, loc="upper right")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Normalized Arc-Length Position Along Vessel Spine (%)", fontweight="bold")
    ax.set_ylabel(f"{label_tex}{w_lbl}", fontweight="bold")
    ax.set_title(f"Cohort ({mod_tag}): {title_label} Profile (TP1){w_lbl}", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7.5, ncol=2)
    out_path = images_dir / f"cohort_dti_{fname_tag}_arclength_profile{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def plot_cohort_dti_md_vs_log_jacobian(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 3.5 (Cohort): 3-Panel Subject-Level Correlation of Mean Log-Jacobian ln(det J)

    vs. Mean MD_TP1, Mean MD_TP2, and Mean ΔMD = MD_TP2 - MD_TP1.
    """
    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    lj_col = "tp1_wmean_log_jacobian" if is_weighted else "tp1_mean_log_jacobian"
    md1_col = "tp1_dti_wmean_md_tp1" if is_weighted else "tp1_dti_mean_md_tp1"
    md2_col = "tp1_dti_wmean_md_tp2" if is_weighted else "tp1_dti_mean_md_tp2"
    dmd_col = "tp1_dti_wmean_delta_md" if is_weighted else "tp1_dti_mean_delta_md"

    req = [lj_col, md1_col, md2_col, dmd_col]
    if len(df_cohort) < 3 or not all(c in df_cohort.columns for c in req):
        return None

    y_lj = df_cohort[lj_col].to_numpy(dtype=float)
    panels = [
        (md1_col, "Mean $\\text{MD}_{\\text{TP1}}$ ($\\text{mm}^2/\\text{s}$)", "TP1 Mean Diffusivity ($\\text{MD}_{\\text{TP1}}$)", "#0984e3"),
        (md2_col, "Mean $\\text{MD}_{\\text{TP2}}$ ($\\text{mm}^2/\\text{s}$)", "TP2 Mean Diffusivity ($\\text{MD}_{\\text{TP2}}$)", "#00b894"),
        (dmd_col, "Mean $\\Delta\\text{MD} = \\text{MD}_{\\text{TP2}} - \\text{MD}_{\\text{TP1}}$", "Longitudinal Shift ($\\Delta\\text{MD}$)", "#e17055"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    for ax, (x_col, x_lbl, title_str, col_hex) in zip(axes, panels):
        x_arr = df_cohort[x_col].to_numpy(dtype=float)
        valid = np.isfinite(x_arr) & np.isfinite(y_lj)
        ax.scatter(
            x_arr[valid],
            y_lj[valid],
            color=col_hex,
            edgecolors="black",
            linewidths=0.6,
            s=55,
            alpha=0.85,
            label=f"Subjects ($N={int(np.sum(valid))}$)",
        )
        _fit_and_plot_trend(ax, x_arr[valid], y_lj[valid], None, color="#2d3436")
        ax.axhline(0, color="gray", linestyle="--", lw=0.9)
        if "delta" in x_col:
            ax.axvline(0, color="gray", linestyle=":", lw=0.9)
        ax.set_xlabel(f"{x_lbl}{w_lbl}", fontweight="bold")
        ax.set_ylabel(f"Subject Mean $\\ln\\det(J)${w_lbl}", fontweight="bold")
        ax.set_title(f"{title_str} vs. $\\ln\\det(J)$", fontweight="bold", fontsize=10.5)
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        f"Cohort ({mod_tag}): Subject-Level Mean Diffusivity (TP1, TP2, $\\Delta\\text{{MD}}$) vs. Log-Jacobian $\\ln\\det(J)${w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = images_dir / f"cohort_dti_md_vs_log_jacobian{w_suf}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cohort_dti_fa_vs_log_jacobian(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 3.6 (Cohort): 3-Panel Subject-Level Correlation of Mean Log-Jacobian ln(det J)

    vs. Mean FA_TP1, Mean FA_TP2, and Mean ΔFA = FA_TP2 - FA_TP1.
    """
    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    lj_col = "tp1_wmean_log_jacobian" if is_weighted else "tp1_mean_log_jacobian"
    fa1_col = "tp1_dti_wmean_fa_tp1" if is_weighted else "tp1_dti_mean_fa_tp1"
    fa2_col = "tp1_dti_wmean_fa_tp2" if is_weighted else "tp1_dti_mean_fa_tp2"
    dfa_col = "tp1_dti_wmean_delta_fa" if is_weighted else "tp1_dti_mean_delta_fa"

    req = [lj_col, fa1_col, fa2_col, dfa_col]
    if len(df_cohort) < 3 or not all(c in df_cohort.columns for c in req):
        return None

    y_lj = df_cohort[lj_col].to_numpy(dtype=float)
    panels = [
        (fa1_col, "Mean $\\text{FA}_{\\text{TP1}}$", "TP1 Fractional Anisotropy ($\\text{FA}_{\\text{TP1}}$)", "#6c5ce7"),
        (fa2_col, "Mean $\\text{FA}_{\\text{TP2}}$", "TP2 Fractional Anisotropy ($\\text{FA}_{\\text{TP2}}$)", "#00cec9"),
        (dfa_col, "Mean $\\Delta\\text{FA} = \\text{FA}_{\\text{TP2}} - \\text{FA}_{\\text{TP1}}$", "Longitudinal Shift ($\\Delta\\text{FA}$)", "#d63031"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    for ax, (x_col, x_lbl, title_str, col_hex) in zip(axes, panels):
        x_arr = df_cohort[x_col].to_numpy(dtype=float)
        valid = np.isfinite(x_arr) & np.isfinite(y_lj)
        ax.scatter(
            x_arr[valid],
            y_lj[valid],
            color=col_hex,
            edgecolors="black",
            linewidths=0.6,
            s=55,
            alpha=0.85,
            label=f"Subjects ($N={int(np.sum(valid))}$)",
        )
        _fit_and_plot_trend(ax, x_arr[valid], y_lj[valid], None, color="#2d3436")
        ax.axhline(0, color="gray", linestyle="--", lw=0.9)
        if "delta" in x_col:
            ax.axvline(0, color="gray", linestyle=":", lw=0.9)
        ax.set_xlabel(f"{x_lbl}{w_lbl}", fontweight="bold")
        ax.set_ylabel(f"Subject Mean $\\ln\\det(J)${w_lbl}", fontweight="bold")
        ax.set_title(f"{title_str} vs. $\\ln\\det(J)$", fontweight="bold", fontsize=10.5)
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        f"Cohort ({mod_tag}): Subject-Level Fractional Anisotropy (TP1, TP2, $\\Delta\\text{{FA}}$) vs. Log-Jacobian $\\ln\\det(J)${w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = images_dir / f"cohort_dti_fa_vs_log_jacobian{w_suf}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

def _load_reaction_time_lookup(csv_path: Path | str | None = None) -> dict[str, dict]:
    """Loads behavioral reaction time CSV (vp_id, MRI_id, mean_inv_rt, num_data_points)

    and returns a lookup dictionary keyed by normalized MRI_id (matching subject_id).
    """
    path = Path(csv_path) if csv_path is not None else getattr(config, "REACTION_TIME_CSV_PATH", None)
    if path is None or not Path(path).is_file():
        if path is not None:
            print(f"[!] Notice: Reaction time CSV not found at '{path}'. Ordering subjects alphabetically.")
        return {}

    try:
        df_rt = pd.read_csv(path)
        lookup: dict[str, dict] = {}
        for _, row in df_rt.iterrows():
            mri_id = str(row.get("MRI_id", "")).strip()
            if not mri_id:
                continue
            inv_rt = float(row["mean_inv_rt"]) if pd.notna(row.get("mean_inv_rt")) else float("nan")
            vp_id = str(row.get("vp_id", "")).strip()
            n_pts = int(row["num_data_points"]) if pd.notna(row.get("num_data_points")) else 0
            lookup[mri_id] = {
                "vp_id": vp_id,
                "mean_inv_rt": inv_rt,
                "num_data_points": n_pts,
            }
            lookup[mri_id.lower()] = lookup[mri_id]
        return lookup
    except Exception as exc:
        print(f"[!] Warning: Could not parse reaction time CSV '{path}': {exc}")
        return {}


def plot_cohort_multisubject_pvs_delta_md_vs_log_jacobian(
    df_micro_tp1: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
    x_col: str = "delta_md",
) -> Path | None:
    """Plot 3.7 (Cohort Small-Multiples Grid): Faceted grid of per-subject PVS object-wise

    MD (or ΔMD) vs. ln(det J) scatter plots with fitted trend lines, r, and p-values,
    ordered by each subject's behavioral Mean Inverse Reaction Time (mean_inv_rt).
    """
    req = ["subject_id", x_col, "mean_log_jacobian"]
    if len(df_micro_tp1) < 5 or not all(c in df_micro_tp1.columns for c in req):
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_col = "vessel_weight"

    raw_subjects = df_micro_tp1["subject_id"].dropna().astype(str).unique().tolist()
    if not raw_subjects:
        return None

    # 1. Load reaction time metadata and sort subjects by ascending mean_inv_rt
    rt_lookup = _load_reaction_time_lookup()

    def _sort_key(sid: str):
        info = rt_lookup.get(sid) or rt_lookup.get(sid.lower())
        if info and np.isfinite(info["mean_inv_rt"]):
            return (0, info["mean_inv_rt"], sid)
        return (1, float("inf"), sid)

    subjects_sorted = sorted(raw_subjects, key=_sort_key)
    n_subj = len(subjects_sorted)

    # 2. Configure grid dimensions (e.g. 4 columns x 6 rows for N=24)
    ncols = min(4, n_subj)
    nrows = int(np.ceil(n_subj / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.4 * ncols, 3.8 * nrows),
        dpi=300,
        squeeze=False,
    )
    axes_flat = axes.ravel()

    is_delta = "delta" in x_col
    x_axis_lbl = (
        "PVS $\\Delta\\text{MD}$ ($\\text{mm}^2/\\text{s}$)"
        if is_delta
        else "PVS Mean $\\text{MD}_{\\text{TP1}}$ ($\\text{mm}^2/\\text{s}$)"
    )
    pt_color = "#e17055" if is_delta else "#0984e3"

    for idx, sid in enumerate(subjects_sorted):
        ax = axes_flat[idx]
        sub_df = df_micro_tp1[df_micro_tp1["subject_id"].astype(str) == sid]

        x_s = sub_df[x_col].to_numpy(dtype=float)
        y_s = sub_df["mean_log_jacobian"].to_numpy(dtype=float)
        w_s = sub_df[w_col].to_numpy(dtype=float) if (is_weighted and w_col in sub_df.columns) else None
        ok = np.isfinite(x_s) & np.isfinite(y_s)
        n_v = int(np.sum(ok))

        if n_v > 0:
            sz = (14.0 + 38.0 * np.clip(w_s[ok], 0.0, 1.0)) if (is_weighted and w_s is not None) else 24.0
            ax.scatter(
                x_s[ok],
                y_s[ok],
                color=pt_color,
                s=sz,
                alpha=0.72,
                edgecolors="black",
                linewidths=0.3,
            )
            _fit_and_plot_trend(ax, x_s[ok], y_s[ok], w_s[ok] if (is_weighted and w_s is not None) else None, color="#2d3436")

        ax.axhline(0, color="gray", linestyle="--", lw=0.8)
        if is_delta:
            ax.axvline(0, color="gray", linestyle=":", lw=0.8)

        # Build subplot title with Subject ID, VP ID, and Mean Inverse Reaction Time
        rt_info = rt_lookup.get(sid) or rt_lookup.get(sid.lower())
        if rt_info and np.isfinite(rt_info["mean_inv_rt"]):
            vp_tag = f" ({rt_info['vp_id']})" if rt_info.get("vp_id") else ""
            rt_str = f"InvRT: {rt_info['mean_inv_rt']:.3f} ($n_{{PVS}}={n_v}$)"
            title_str = f"#{idx + 1}: {sid}{vp_tag}\n{rt_str}"
        else:
            title_str = f"{sid} ($n_{{PVS}}={n_v}$)\nInvRT: N/A"

        ax.set_title(title_str, fontsize=9.5, fontweight="bold")
        ax.set_xlabel(x_axis_lbl, fontsize=8.5, fontweight="bold")
        ax.set_ylabel("PVS $\\ln\\det(J)$", fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=True, fontsize=7.5, loc="best")

    # Hide unused grid cells if n_subj is not a multiple of ncols
    for j in range(n_subj, len(axes_flat)):
        axes_flat[j].set_visible(False)

    tag_title = "$\\Delta\\text{MD}$" if is_delta else "$\\text{MD}_{\\text{TP1}}$"
    fname_tag = "delta_md" if is_delta else "md_tp1"
    fig.suptitle(
        f"Cohort ({mod_tag}): Subject-Wise PVS {tag_title} vs. $\\ln\\det(J)$ Ordered by Mean Inverse Reaction Time{w_lbl}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = images_dir / f"cohort_dti_all_subjects_pvs_{fname_tag}_vs_log_jacobian{w_suf}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def generate_all_dti_plots(
    context: SubjectContext | None,
    cohort_results: list[dict] | None,
    images_dir: Path,
    is_cohort: bool,
) -> list[Path]:
    """Master dispatch function for DTI Microstructure & Strain Coupling plots."""
    created: list[Path] = []

    if not is_cohort and context is not None and context.with_dti:
        df_dti = context.shared_data.get("df_dti", pd.DataFrame())
        dti_profs = context.shared_data.get("dti_arc_profiles", [])
        prefix = context.subject_id
        mod_tag = context.modality

        if len(df_dti) == 0:
            return created

        df_1 = df_dti[df_dti["timepoint_source"] == "tp1"].copy()
        for is_w in (False, True):
            # Plot 3.1: Subject PVS Object-Wise MD (TP1, TP2, ΔMD) vs. ln(det J)
            p31 = plot_dti_md_vs_log_jacobian(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p31:
                created.append(p31)

            # Plot 3.1B: Subject PVS Object-Wise FA (TP1, TP2, ΔFA) vs. ln(det J)
            p31b = plot_dti_fa_vs_log_jacobian_objectwise(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p31b:
                created.append(p31b)

            # Plot 3.2: Subject PVS Object-Wise FA vs. Strain Anisotropy & |cos(alpha)|
            p32 = plot_dti_fa_vs_strain_metrics(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p32:
                created.append(p32)

            # Plot 3.3: Subject Cosine-Only 32-Station Profile of |cos(gamma)| (3D Strain vs. DTI V1)
            p33 = _plot_subject_dti_cosine_profile(
                dti_arc_profiles=dti_profs,
                df_1=df_1,
                profile_key="strain_dti_cos_profile",
                df_col="mean_strain_dti_cos_gamma",
                color_hex="#d63031",
                label_tex="$|\\cos\\gamma|$)",
                title_label="3D Strain vs. Diffusion ($|\\cos\\gamma|$)",
                fname_tag="strain_vector_alignment",
                prefix=prefix,
                mod_tag=mod_tag,
                images_dir=images_dir,
                is_weighted=is_w,
            )
            if p33:
                created.append(p33)

            # Plot 3.3B: Subject Cosine-Only 32-Station Profile of |cos(delta)| (Axial Tangent vs. DTI V1)
            p33b = _plot_subject_dti_cosine_profile(
                dti_arc_profiles=dti_profs,
                df_1=df_1,
                profile_key="tangent_dti_cos_profile",
                df_col="mean_tangent_dti_cos",
                color_hex="#0984e3",
                label_tex="$|\\cos\\delta|$",
                title_label="Axial Tangent vs. Diffusion ($|\\cos\\delta|$)",
                fname_tag="tangent_alignment",
                prefix=prefix,
                mod_tag=mod_tag,
                images_dir=images_dir,
                is_weighted=is_w,
            )
            if p33b:
                created.append(p33b)

    elif is_cohort and cohort_results:
        df_cohort = pd.DataFrame(cohort_results)
        if len(df_cohort) == 0 or "tp1_dti_mean_cos_gamma" not in df_cohort.columns:
            return created

        mod_tag = str(df_cohort["modality"].iloc[0]) if "modality" in df_cohort.columns else config.DEFAULT_MODALITY
        run_root = Path(images_dir).parent

        subj_dti_arc_records = []
        pooled_dti_dfs = []
        for r in cohort_results:
            sid = r.get("subject_id")
            if not sid:
                continue
            s_dir = run_root / sid
            dti_csv = s_dir / "pvs_dti_metrics_summary.csv"
            if dti_csv.is_file() and dti_csv.stat().st_size > 0:
                pooled_dti_dfs.append(pd.read_csv(dti_csv))

            cache_p = s_dir / "pvs_dti_cache.pkl.gz"
            if cache_p.is_file():
                try:
                    with gzip.open(cache_p, "rb") as f_in:
                        payload = pickle.load(f_in)
                    profs = [p for p in payload.get("dti_arc_profiles", []) if p.get("timepoint_source") == "tp1"]
                    if profs:
                        subj_dti_arc_records.append((sid, profs))
                except Exception:
                    pass

        df_micro_tp1 = pd.DataFrame()
        if pooled_dti_dfs:
            df_all = pd.concat(pooled_dti_dfs, ignore_index=True)
            df_micro_tp1 = df_all[df_all["timepoint_source"] == "tp1"].copy()
            if len(df_micro_tp1) > 0:
                from src.strain_analysis import compute_reliability_weights
                _, _, w_coh = compute_reliability_weights(
                    df_micro_tp1["volume_mm3"].to_numpy(),
                    df_micro_tp1["total_vessel_len_mm"].to_numpy(),
                    eps_min=config.WEIGHT_MIN_EPSILON,
                )
                df_micro_tp1["cohort_vessel_weight"] = w_coh

        for is_w in (False, True):
            gamma_col = "tp1_dti_wmean_cos_gamma" if is_w else "tp1_dti_mean_cos_gamma"
            delta_col = "tp1_dti_wmean_tangent_cos" if is_w else "tp1_dti_mean_tangent_cos"

            # Plot 3.4: Cohort Cosine-Only 32-Station Profile of |cos(gamma)| + Null Test
            cp34 = _plot_cohort_dti_cosine_profile(
                subj_dti_arc_records=subj_dti_arc_records,
                df_cohort=df_cohort,
                profile_key="strain_dti_cos_profile",
                cohort_col=gamma_col,
                color_hex="#d63031",
                label_tex="$|\\cos\\gamma|$",
                title_label="3D Strain vs. Diffusion ($|\\cos\\gamma|$)",
                fname_tag="strain_vector_alignment",
                mod_tag=mod_tag,
                images_dir=images_dir,
                is_weighted=is_w,
            )
            if cp34:
                created.append(cp34)

            # Plot 3.4B: Cohort Cosine-Only 32-Station Profile of |cos(delta)| + Null Test
            cp34b = _plot_cohort_dti_cosine_profile(
                subj_dti_arc_records=subj_dti_arc_records,
                df_cohort=df_cohort,
                profile_key="tangent_dti_cos_profile",
                cohort_col=delta_col,
                color_hex="#0984e3",
                label_tex="$|\\cos\\delta|$",
                title_label="Axial Tangent vs. Diffusion ($|\\cos\\delta|$)",
                fname_tag="tangent_alignment",
                mod_tag=mod_tag,
                images_dir=images_dir,
                is_weighted=is_w,
            )
            if cp34b:
                created.append(cp34b)

            # Plot 3.5 (Macro): Subject-Mean MD vs. Subject-Mean ln(det J)
            cp35 = plot_cohort_dti_md_vs_log_jacobian(df_cohort, mod_tag, images_dir, is_weighted=is_w)
            if cp35:
                created.append(cp35)

            # Plot 3.6 (Macro): Subject-Mean FA vs. Subject-Mean ln(det J)
            cp36 = plot_cohort_dti_fa_vs_log_jacobian(df_cohort, mod_tag, images_dir, is_weighted=is_w)
            if cp36:
                created.append(cp36)

            # Plot 3.5B (Micro Pooled PVS Objects): Object-Wise MD (TP1, TP2, ΔMD) vs. ln(det J)
            if len(df_micro_tp1) > 0:
                cp35b = plot_cohort_micro_objects_dti_vs_log_jacobian(
                    df_micro_tp1, mod_tag, images_dir, metric_family="MD", is_weighted=is_w
                )
                if cp35b:
                    created.append(cp35b)

                # Plot 3.6B (Micro Pooled PVS Objects): Object-Wise FA (TP1, TP2, ΔFA) vs. ln(det J)
                cp36b = plot_cohort_micro_objects_dti_vs_log_jacobian(
                    df_micro_tp1, mod_tag, images_dir, metric_family="FA", is_weighted=is_w
                )
                if cp36b:
                    created.append(cp36b)

                # Plot 3.7A & 3.7B: Small-Multiples Grids Ordered by Mean Inverse Reaction Time
                cp37a = plot_cohort_multisubject_pvs_delta_md_vs_log_jacobian(
                    df_micro_tp1, mod_tag, images_dir, is_weighted=is_w, x_col="delta_md"
                )
                if cp37a:
                    created.append(cp37a)

                cp37b = plot_cohort_multisubject_pvs_delta_md_vs_log_jacobian(
                    df_micro_tp1, mod_tag, images_dir, is_weighted=is_w, x_col="mean_md_tp1"
                )
                if cp37b:
                    created.append(cp37b)

    return created