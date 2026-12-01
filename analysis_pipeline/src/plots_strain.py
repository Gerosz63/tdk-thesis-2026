"""
================================================================================
7T MRI ePVS Modular Pipeline: Biomechanical Strain Visualization Module
================================================================================
Contains modular, individual plotting functions for continuum strain modes,
morphometrics, arc-length profiles, and tr(E) vs. ln(det J) kinematic validation.
Weighted plots preserve exact physical strain values on axes while applying
reliability weights w_i in [eps_min, 1.0] to marker sizes, Weighted Least
Squares (WLS) regression lines, and weighted boxplot quantiles.
================================================================================
"""

from pathlib import Path
import gzip
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import src.config as config
from src.analysis_context import SubjectContext


def add_null_stats_textbox(
    ax,
    values: np.ndarray,
    mu0: float,
    mu0_label: str,
    weights: np.ndarray | None = None,
    loc: str = "upper right",
):
    """Computes overall Mean ± SD and one-sample null test vs. mu0 and draws a compact stats box."""
    from src.strain_analysis import calc_null_hypothesis_stats

    res = calc_null_hypothesis_stats(values, mu0=mu0, weights=weights)
    if not np.isfinite(res["mean"]):
        return

    pt_s = "< 0.001" if res["p_t"] < 0.001 else f"= {res['p_t']:.4f}"
    if np.isfinite(res["p_w"]):
        pw_s = "< 0.001" if res["p_w"] < 0.001 else f"= {res['p_w']:.4f}"
        line2 = f"vs. {mu0_label}: $t={res['t_stat']:+.2f}$, $p_t {pt_s}$, $p_W {pw_s}$, $d={res['cohens_d']:+.2f}$"
    else:
        line2 = f"vs. {mu0_label}: $t={res['t_stat']:+.2f}$, $p_t {pt_s}$, $d={res['cohens_d']:+.2f}$ ($n_{{\\mathrm{{eff}}}}={res['n_eff']:.1f}$)"

    txt = f"Overall Mean: {res['mean']:.4f} ± {res['sd']:.4f} ($N={res['n']}$)\n{line2}"

    pos_map = {
        "upper right": (0.98, 0.97, "right", "top"),
        "upper left": (0.02, 0.97, "left", "top"),
        "lower left": (0.02, 0.03, "left", "bottom"),
        "lower right": (0.98, 0.03, "right", "bottom"),
    }
    x_pos, y_pos, ha, va = pos_map.get(loc, (0.98, 0.97, "right", "top"))
    ax.text(
        x_pos, y_pos, txt,
        transform=ax.transAxes,
        ha=ha, va=va,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#b2bec3", alpha=0.90),
    )

def _weighted_quantiles_1d(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
    """Computes weighted quantiles for 1D arrays."""
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.zeros(len(quantiles))
    v = values[valid]
    w = weights[valid]
    sorter = np.argsort(v)
    v_s = v[sorter]
    w_s = w[sorter]
    cum_w = np.cumsum(w_s) - 0.5 * w_s
    tot_w = np.sum(w_s)
    if tot_w <= 0:
        return np.percentile(v_s, [q * 100.0 for q in quantiles])
    return np.interp(quantiles, cum_w / tot_w, v_s)


def _build_box_stats(data_list: list[np.ndarray], weights_list: list[np.ndarray] | None = None) -> list[dict]:
    """Builds Matplotlib bxp-compatible box statistics (using weighted quantiles if weights_list is provided)."""
    bxp_stats = []
    for idx, arr in enumerate(data_list):
        v = np.asarray(arr, dtype=float)
        if weights_list is not None and idx < len(weights_list):
            w = np.asarray(weights_list[idx], dtype=float)
            ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
            v = v[ok]
            w = w[ok]
            if len(v) == 0:
                bxp_stats.append({"med": 0, "q1": 0, "q3": 0, "whislo": 0, "whishi": 0, "fliers": []})
                continue
            q1, med, q3 = _weighted_quantiles_1d(v, w, [0.25, 0.50, 0.75])
        else:
            v = v[np.isfinite(v)]
            if len(v) == 0:
                bxp_stats.append({"med": 0, "q1": 0, "q3": 0, "whislo": 0, "whishi": 0, "fliers": []})
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])

        iqr = q3 - q1
        lo_cand = v[v >= (q1 - 1.5 * iqr)]
        hi_cand = v[v <= (q3 + 1.5 * iqr)]
        whislo = float(np.min(lo_cand)) if len(lo_cand) > 0 else float(q1)
        whishi = float(np.max(hi_cand)) if len(hi_cand) > 0 else float(q3)
        bxp_stats.append({
            "med": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "whislo": whislo,
            "whishi": whishi,
            "fliers": [],
        })
    return bxp_stats


def _fit_and_plot_trend(ax, x_arr, y_arr, w_arr=None, color="#2d3436"):
    """Fits and overlays an OLS or Weighted Least Squares (WLS) regression trend line

    with true weighted correlation coefficient r_w and Kish's effective-N p-value.
    """
    x_arr = np.asarray(x_arr, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if w_arr is not None:
        w_arr = np.asarray(w_arr, dtype=float)
        valid = valid & np.isfinite(w_arr) & (w_arr > 0)
    if np.sum(valid) < 5:
        return

    xv, yv = x_arr[valid], y_arr[valid]
    if np.var(xv) <= 1e-9 or np.var(yv) <= 1e-9:
        return

    if w_arr is not None:
        wv = w_arr[valid]
        w_sum = float(np.sum(wv))
        mx = float(np.sum(wv * xv) / w_sum)
        my = float(np.sum(wv * yv) / w_sum)
        cov_xy = float(np.sum(wv * (xv - mx) * (yv - my)) / w_sum)
        var_x = float(np.sum(wv * ((xv - mx) ** 2)) / w_sum)
        var_y = float(np.sum(wv * ((yv - my) ** 2)) / w_sum)
        if var_x <= 1e-12 or var_y <= 1e-12:
            return
        slope = cov_xy / var_x
        intercept = my - slope * mx
        r_val = float(np.clip(cov_xy / np.sqrt(var_x * var_y), -1.0, 1.0))

        # Kish's effective sample size for two-tailed t-test on weighted correlation
        n_eff = float((w_sum ** 2) / max(1e-12, float(np.sum(wv ** 2))))
        df_eff = max(1.0, n_eff - 2.0)
        t_stat = abs(r_val) * np.sqrt(df_eff / max(1e-12, 1.0 - r_val ** 2))
        p_val = float(2.0 * (1.0 - stats.t.cdf(t_stat, df=df_eff)))
        fit_tag = "WLS Fit"
    else:
        slope, intercept, r_val, p_val, _ = stats.linregress(xv, yv)
        fit_tag = "OLS Fit"

    rho_val, _ = stats.spearmanr(xv, yv)
    x_line = np.linspace(float(np.min(xv)), float(np.max(xv)), 100)
    p_str = "< 0.001" if p_val < 0.001 else f"= {p_val:.4f}"
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color=color,
        linewidth=2.0,
        label=f"{fit_tag}: $y={slope:.4f}x{intercept:+.4f}$ ($r={r_val:.2f}, \\rho={rho_val:.2f}, P {p_str}$)",
    )


def _marker_sizes(df: pd.DataFrame, is_weighted: bool) -> np.ndarray:
    """Scales scatter point areas proportionally to vessel_weight in [eps_min, 1.0] when weighted."""
    if not is_weighted or "vessel_weight" not in df.columns:
        return np.full(len(df), 36.0)
    w = df["vessel_weight"].to_numpy(dtype=float)
    return 18.0 + 54.0 * np.clip(w, 0.0, 1.0)


# ==============================================================================
# SUBJECT-LEVEL INDIVIDUAL PLOTTING FUNCTIONS
# ==============================================================================

def plot_strain_modes_tp1_vs_tp2(
    df_1: pd.DataFrame,
    df_2: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.1: Directional Strain Modes TP1 (Green-Lagrange E) vs TP2 (Eulerian-Almansi e)."""
    if len(df_1) == 0 or len(df_2) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    mode_cols = [
        "mean_eps_axial",
        "mean_eps_perp1",
        "mean_eps_perp2",
        "mean_eps_transverse",
        "volumetric_strain_trE",
        "jacobian_volumetric_strain",
    ]
    mode_cols = [c for c in mode_cols if c in df_1.columns and c in df_2.columns]
    label_map = {
        "mean_eps_axial": "Axial ($\\epsilon_{\\text{axial}}$)",
        "mean_eps_perp1": "Max Trans ($\\epsilon_{\\perp,1}$)",
        "mean_eps_perp2": "Min Trans ($\\epsilon_{\\perp,2}$)",
        "mean_eps_transverse": "Cross ($\\epsilon_{\\text{cross}}$)",
        "volumetric_strain_trE": "Trace ($\\text{tr}(E)$/$\\text{tr}(e)$)",
        "jacobian_volumetric_strain": "Jacobian ($\\det J - 1$)",
    }
    mode_names = [label_map[c] for c in mode_cols]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    positions = np.arange(len(mode_cols))
    width = 0.35

    data_1 = [df_1[c].to_numpy(dtype=float) for c in mode_cols]
    data_2 = [df_2[c].to_numpy(dtype=float) for c in mode_cols]
    w_1 = [df_1["vessel_weight"].to_numpy(dtype=float) for _ in mode_cols] if is_weighted and "vessel_weight" in df_1.columns else None
    w_2 = [df_2["vessel_weight"].to_numpy(dtype=float) for _ in mode_cols] if is_weighted and "vessel_weight" in df_2.columns else None

    stats_1 = _build_box_stats(data_1, w_1)
    stats_2 = _build_box_stats(data_2, w_2)

    bp1 = ax.bxp(stats_1, positions=positions - width / 2, widths=0.28, patch_artist=True, showfliers=False)
    bp2 = ax.bxp(stats_2, positions=positions + width / 2, widths=0.28, patch_artist=True, showfliers=False)
    for patch in bp1["boxes"]:
        patch.set_facecolor("#0984e3")
        patch.set_alpha(0.75)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#00b894")
        patch.set_alpha(0.75)

    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(positions)
    ax.set_xticklabels(mode_names, fontweight="bold")
    ax.set_ylabel(f"Continuum Strain{w_lbl}", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Strain Modes (TP1 Green–Lagrange $E$ vs. TP2 Eulerian–Almansi $e$){w_lbl}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.plot([], [], color="#0984e3", lw=6, label="TP1 Mask (Green–Lagrange $E$)")
    ax.plot([], [], color="#00b894", lw=6, label="TP2 Mask (Eulerian–Almansi $e$)")
    ax.legend(frameon=True)
    out_path = images_dir / f"{prefix}_strain_modes_tp1_vs_tp2{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_axial_vs_transverse_phase(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.2: Axial vs Transverse Phase Space (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    x_ax = df_1["mean_eps_axial"].to_numpy(dtype=float)
    y_tr = df_1["mean_eps_transverse"].to_numpy(dtype=float)
    c_cal = df_1["mean_caliber_mm"].to_numpy(dtype=float)
    sc = ax.scatter(
        x_ax, y_tr, c=c_cal, cmap="viridis", s=pt_sizes, alpha=0.85, edgecolors="black", linewidths=0.4
    )
    plt.colorbar(sc, ax=ax, label="Mean Vessel Caliber (mm)")
    _fit_and_plot_trend(ax, x_ax, y_tr, w_vec if is_weighted else None)
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.9)
    ax.axvline(0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Axial Strain $\\epsilon_{\\text{axial}}$", fontweight="bold")
    ax.set_ylabel("Transverse Dilation $\\epsilon_{\\text{cross}}$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Axial vs. Transverse Strain Phase Space (TP1){w_lbl}",
        fontsize=10.5,
        fontweight="bold",
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_strain_axial_vs_transverse_phase{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_caliber_scaling(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.3: Caliber Scaling vs Transverse Dilation (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    x_cal = df_1["mean_caliber_mm"].to_numpy(dtype=float)
    y_tr = df_1["mean_eps_transverse"].to_numpy(dtype=float)
    ax.scatter(
        x_cal, y_tr, color="#0984e3", s=pt_sizes, alpha=0.8, edgecolors="black", linewidths=0.4, label="PVS Vessels"
    )
    _fit_and_plot_trend(ax, x_cal, y_tr, w_vec if is_weighted else None, color="#d63031")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Mean Vessel Caliber (mm, Sub-Voxel EDT)", fontweight="bold")
    ax.set_ylabel("Transverse Dilation $\\epsilon_{\\text{cross}}$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Caliber vs. Transverse Dilation (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_strain_caliber_scaling{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_length_scaling(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.3B: Total Vessel Length vs Transverse Dilation (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    x_len = df_1["total_vessel_len_mm"].to_numpy(dtype=float)
    y_tr = df_1["mean_eps_transverse"].to_numpy(dtype=float)
    ax.scatter(
        x_len, y_tr, color="#00b894", s=pt_sizes, alpha=0.8, edgecolors="black", linewidths=0.4, label="PVS Vessels"
    )
    _fit_and_plot_trend(ax, x_len, y_tr, w_vec if is_weighted else None, color="#6c5ce7")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Total Vessel Centerline Length (mm)", fontweight="bold")
    ax.set_ylabel("Transverse Dilation $\\epsilon_{\\text{cross}}$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Total Length vs. Transverse Dilation (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_strain_length_scaling{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_volume_vs_anisotropy(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.4: Vessel Volume vs Cross-Sectional Anisotropy (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    x_vol = df_1["volume_mm3"].to_numpy(dtype=float)
    y_an = df_1["anisotropy_index"].to_numpy(dtype=float)
    ax.scatter(
        x_vol, y_an, color="#e17055", s=pt_sizes, alpha=0.8, edgecolors="black", linewidths=0.4, label="PVS Vessels"
    )
    _fit_and_plot_trend(ax, x_vol, y_an, w_vec if is_weighted else None, color="#2d3436")
    ax.set_xlabel("Vessel Physical Volume (mm³)", fontweight="bold")
    ax.set_ylabel("Cross-Sectional Anisotropy $|\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}|$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Vessel Volume vs. Anisotropy (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_strain_volume_vs_anisotropy{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_branched_vs_unbranched(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.5: Branched vs Unbranched Strain Comparison (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=300)
    unbr = df_1[df_1["is_branched"] == 0]
    br = df_1[df_1["is_branched"] == 1]
    b_data, b_weights, b_lbls, b_cols = [], [], [], []

    for sub_g, g_name, g_col in [(unbr, "Unbranched", "#0984e3"), (br, "Branched", "#e84393")]:
        if len(sub_g) > 0:
            b_data.append(sub_g["mean_eps_transverse"].to_numpy(dtype=float))
            if is_weighted and "vessel_weight" in sub_g.columns:
                b_weights.append(sub_g["vessel_weight"].to_numpy(dtype=float))
            b_lbls.append(f"{g_name} ($n={len(sub_g)}$)")
            b_cols.append(g_col)

    if not b_data:
        plt.close(fig)
        return None

    bxp_stats = _build_box_stats(b_data, b_weights if is_weighted else None)
    bp = ax.bxp(bxp_stats, patch_artist=True, widths=0.4, showfliers=False)
    ax.set_xticks(range(1, len(b_lbls) + 1))
    ax.set_xticklabels(b_lbls, fontweight="bold")
    for patch, col in zip(bp["boxes"], b_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_ylabel(f"Transverse Dilation $\\epsilon_{{\\text{{cross}}}}${w_lbl}", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Branched vs. Unbranched Strain (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    out_path = images_dir / f"{prefix}_strain_branched_vs_unbranched{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_morphometric_envelope(
    objs_1: list,
    objs_2: list,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
) -> Path | None:
    """Plot 2.6: Morphometric Population Envelope Shift (TP1 vs TP2)."""
    if not objs_1 or not objs_2:
        return None

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    l1 = [o.total_length_mm for o in objs_1]
    c1 = [o.mean_radius_mm * 2.0 for o in objs_1]
    l2 = [o.total_length_mm for o in objs_2]
    c2 = [o.mean_radius_mm * 2.0 for o in objs_2]

    ax.scatter(l1, c1, color="#0984e3", alpha=0.65, s=30, label=f"TP1 Vessels ($n={len(objs_1)}$)")
    ax.scatter(l2, c2, color="#00b894", alpha=0.65, s=30, marker="^", label=f"TP2 Vessels ($n={len(objs_2)}$)")
    ax.set_xlabel("Total Vessel Centerline Length (mm)", fontweight="bold")
    ax.set_ylabel("Mean Vessel Caliber (mm, Sub-Voxel EDT)", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Morphometric Population Envelope (TP1 vs. TP2)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True)
    out_path = images_dir / f"{prefix}_strain_morphometric_envelope_shift.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_orientation_dependence(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.7: Anatomical Z-Inclination Orientation Dependence (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    x_inc = df_1["inclination_angle_deg"].to_numpy(dtype=float)
    y_tr = df_1["mean_eps_transverse"].to_numpy(dtype=float)
    ax.scatter(
        x_inc, y_tr, color="#6c5ce7", s=pt_sizes, alpha=0.8, edgecolors="black", linewidths=0.4, label="PVS Vessels"
    )
    _fit_and_plot_trend(ax, x_inc, y_tr, w_vec if is_weighted else None, color="#d63031")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlim(0, 90)
    ax.set_xlabel("Inclination Angle to Superior-Inferior Z-Axis (°)", fontweight="bold")
    ax.set_ylabel("Transverse Dilation $\\epsilon_{\\text{cross}}$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Strain Orientation Dependence (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_strain_orientation_dependence{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_arclength_ribbon_profile(
    arc_profiles: list,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.8 (Subject): Single-Panel Dual-Y-Axis Arc-Length Profile.

    Left Y-axis: Signed axial & cross-sectional strain (solid lines + 95% CI ribbons).
    Right Y-axis (0-100%): L2 deformation energy share P_axial & P_cross (matching-color dashed lines, no ribbons).
    """
    tp1_profs = [p for p in arc_profiles if p.get("timepoint_source") == "tp1"]
    if not tp1_profs:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    M = config.SPLINE_EVAL_POINTS
    x_pct = np.linspace(0.0, 100.0, M)

    valid_profs = [p for p in tp1_profs if len(p.get("e_ax", [])) == M]
    if not valid_profs:
        return None

    ax_mat = np.array([p["e_ax"] for p in valid_profs], dtype=float)
    tr_mat = np.array([p["e_tr"] for p in valid_profs], dtype=float)
    w_prof = np.array([p.get("vessel_weight", 1.0) for p in valid_profs], dtype=float)

    has_pct = all(len(p.get("pct_ax", [])) == M for p in valid_profs)
    pax_mat = np.array([p["pct_ax"] for p in valid_profs], dtype=float) if has_pct else None
    pcr_mat = np.array([p["pct_cr"] for p in valid_profs], dtype=float) if has_pct else None

    def _agg_curve(mat, w_arr):
        m_out, ci_out = np.zeros(M), np.zeros(M)
        for m_i in range(M):
            col = mat[:, m_i]
            ok = np.isfinite(col)
            if not np.any(ok):
                continue
            if is_weighted:
                wk = w_arr[ok]
                ws = max(1e-12, float(np.sum(wk)))
                mc = float(np.sum(col[ok] * wk) / ws)
                ne = (ws ** 2) / max(1e-12, float(np.sum(wk ** 2)))
                sc = float(np.sqrt(np.sum(wk * ((col[ok] - mc) ** 2)) / ws))
                m_out[m_i], ci_out[m_i] = mc, 1.96 * sc / np.sqrt(max(1.0, ne))
            else:
                m_out[m_i] = float(np.mean(col[ok]))
                ci_out[m_i] = 1.96 * float(np.std(col[ok])) / np.sqrt(len(col[ok]))
        return m_out, ci_out

    mean_ax, ci_ax = _agg_curve(ax_mat, w_prof)
    mean_tr, ci_tr = _agg_curve(tr_mat, w_prof)

    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=300)
    col_ax, col_tr = "#0984e3", "#d63031"

    l1, = ax.plot(x_pct, mean_ax, color=col_ax, lw=2.3, label="Axial Strain $\\epsilon_{\\mathrm{axial}}$ (Left)")
    ax.fill_between(x_pct, mean_ax - ci_ax, mean_ax + ci_ax, color=col_ax, alpha=0.22)
    l2, = ax.plot(x_pct, mean_tr, color=col_tr, lw=2.3, label="Cross-Sectional $\\epsilon_{\\mathrm{cross}}$ (Left)")
    ax.fill_between(x_pct, mean_tr - ci_tr, mean_tr + ci_tr, color=col_tr, alpha=0.22)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1.0)

    ax.set_xlim(0, 100)
    ax.set_xlabel("Normalized Arc-Length Position Along Vessel Spine (%)", fontweight="bold")
    ax.set_ylabel(f"Directional Biot Strain $\\epsilon$ (Mean ± 95% CI){w_lbl}", fontweight="bold")

    handles = [l1, l2]
    summary_parts = [f"Mean $\\epsilon_{{\\mathrm{{axial}}}}={np.mean(mean_ax):+.4f}$, $\\epsilon_{{\\mathrm{{cross}}}}={np.mean(mean_tr):+.4f}$"]

    if pax_mat is not None and pcr_mat is not None:
        mean_pax, _ = _agg_curve(pax_mat, w_prof)
        mean_pcr, _ = _agg_curve(pcr_mat, w_prof)
        ax2 = ax.twinx()
        l3, = ax2.plot(x_pct, mean_pax, color=col_ax, lw=2.0, linestyle="--", label="Axial Share $P_{\\mathrm{axial}}$ % (Right)")
        l4, = ax2.plot(x_pct, mean_pcr, color=col_tr, lw=2.0, linestyle="--", label="Cross Share $P_{\\mathrm{cross}}$ % (Right)")
        ax2.axhline(100.0 / 3.0, color=col_ax, linestyle=":", lw=0.9, alpha=0.55)
        ax2.axhline(200.0 / 3.0, color=col_tr, linestyle=":", lw=0.9, alpha=0.55)
        ax2.set_ylim(0.0, 100.0)
        ax2.set_ylabel("L2 Deformation Energy Share (%)", fontweight="bold")
        ax2.grid(False)
        handles.extend([l3, l4])
        summary_parts.append(f"Energy Share: Axial {np.mean(mean_pax):.1f}% | Cross {np.mean(mean_pcr):.1f}% (Iso: 33.3% / 66.7%)")

    ax.text(
        0.50, 0.97, "\n".join(summary_parts),
        transform=ax.transAxes, ha="center", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#b2bec3", alpha=0.90),
    )
    ax.legend(handles=handles, frameon=True, loc="lower center", ncol=2, fontsize=8.3)
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Arc-Length Strain & L2 Directional Energy Share (TP1){w_lbl}",
        fontsize=10.8, fontweight="bold",
    )
    out_path = images_dir / f"{prefix}_strain_arclength_ribbon_profile{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

def _plot_subject_angle_with_shear(
    arc_profiles: list,
    df_1: pd.DataFrame | None,
    angle_key: str,
    shear_key: str,
    df_col: str,
    mu0: float,
    mu0_label: str,
    angle_color: str,
    angle_tex: str,
    shear_tex: str,
    title_label: str,
    fname_tag: str,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Shared subject-level arc-length plotter for |cos(alpha)| or cos(beta) + right-axis shear."""
    tp1_profs = [p for p in arc_profiles if p.get("timepoint_source") == "tp1"]
    if not tp1_profs:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    M = config.SPLINE_EVAL_POINTS
    x_pct = np.linspace(0.0, 100.0, M)

    ang_list = [p[angle_key] for p in tp1_profs if len(p.get(angle_key, [])) == M and np.any(np.isfinite(p[angle_key]))]
    w_ang_list = [p.get("vessel_weight", 1.0) for p in tp1_profs if len(p.get(angle_key, [])) == M and np.any(np.isfinite(p[angle_key]))]
    if not ang_list:
        return None

    def _agg_stations(mat_list, w_list):
        mat = np.array(mat_list, dtype=float)
        w_arr = np.array(w_list, dtype=float)
        m_out, ci_out = np.zeros(M), np.zeros(M)
        for m_i in range(M):
            col_v = mat[:, m_i]
            ok = np.isfinite(col_v)
            if np.any(ok):
                if is_weighted:
                    w_ok = w_arr[ok]
                    ws = max(1e-12, float(np.sum(w_ok)))
                    mc = float(np.sum(col_v[ok] * w_ok) / ws)
                    ne = (ws ** 2) / max(1e-12, float(np.sum(w_ok ** 2)))
                    sc = float(np.sqrt(np.sum(w_ok * ((col_v[ok] - mc) ** 2)) / ws))
                    m_out[m_i], ci_out[m_i] = mc, 1.96 * sc / np.sqrt(max(1.0, ne))
                else:
                    m_out[m_i] = float(np.mean(col_v[ok]))
                    ci_out[m_i] = 1.96 * float(np.std(col_v[ok])) / np.sqrt(len(col_v[ok]))
        return m_out, ci_out

    mean_ang, ci_ang = _agg_stations(ang_list, w_ang_list)

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    ax.plot(x_pct, mean_ang, color=angle_color, lw=2.4, label=f"{angle_tex} (Left)")
    ax.fill_between(
        x_pct,
        np.clip(mean_ang - ci_ang, 0.0, 1.0),
        np.clip(mean_ang + ci_ang, 0.0, 1.0),
        color=angle_color,
        alpha=0.24,
    )
    ax.axhline(mu0, color="#636e72", linestyle="--", lw=1.2, label=f"Null Baseline ({mu0_label} $\\approx$ {mu0:.3f})")

    if df_1 is not None and len(df_1) > 0 and df_col in df_1.columns:
        w_vec = df_1["vessel_weight"].to_numpy() if (is_weighted and "vessel_weight" in df_1.columns) else None
        add_null_stats_textbox(ax, df_1[df_col].to_numpy(), mu0=mu0, mu0_label=mu0_label, weights=w_vec, loc="upper right")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Normalized Arc-Length Position Along Vessel Spine (%)", fontweight="bold")
    ax.set_ylabel(f"{angle_tex}{w_lbl}", fontweight="bold")

    # Right Y-axis: dashed matching shear magnitude (no ribbon)
    sh_list = [p[shear_key] for p in tp1_profs if len(p.get(shear_key, [])) == M and np.any(np.isfinite(p[shear_key]))]
    w_sh_list = [p.get("vessel_weight", 1.0) for p in tp1_profs if len(p.get(shear_key, [])) == M and np.any(np.isfinite(p[shear_key]))]
    if sh_list:
        mean_sh, _ = _agg_stations(sh_list, w_sh_list)
        ax2 = ax.twinx()
        ax2.plot(
            x_pct, mean_sh, color="#e17055", lw=2.0, linestyle="--",
            label=f"{shear_tex} (Right, Mean={np.mean(mean_sh):.4f})",
        )
        ax2.set_ylim(bottom=0.0, top=max(0.05, float(np.nanmax(mean_sh)) * 1.45))
        ax2.set_ylabel(shear_tex, fontweight="bold", color="#e17055")
        ax2.tick_params(axis="y", colors="#e17055")
        ax2.grid(False)
        h1, lab1 = ax.get_legend_handles_labels()
        h2, lab2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, lab1 + lab2, frameon=True, loc="lower right", fontsize=8.2)
    else:
        ax.legend(frameon=True, loc="lower right", fontsize=8.5)

    ax.set_title(f"Subject {prefix} ({mod_tag}): {title_label} Profile (TP1){w_lbl}", fontsize=10.5, fontweight="bold")
    out_path = images_dir / f"{prefix}_{fname_tag}_arclength_profile{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_cohort_angle_with_shear(
    subj_arc_records: list,
    df_cohort: pd.DataFrame | None,
    angle_key: str,
    shear_key: str,
    cohort_col: str,
    mu0: float,
    mu0_label: str,
    angle_color: str,
    angle_tex: str,
    shear_tex: str,
    title_label: str,
    fname_tag: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Shared cohort-level arc-length plotter for |cos(alpha)| or cos(beta) + right-axis shear."""
    if not subj_arc_records:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    M = config.SPLINE_EVAL_POINTS
    x_pct = np.linspace(0.0, 100.0, M)

    subj_ang_curves, subj_sh_curves, subj_ids_valid = [], [], []

    for sid, profs in subj_arc_records:
        ang_m = np.array([p[angle_key] for p in profs if len(p.get(angle_key, [])) == M and np.any(np.isfinite(p[angle_key]))], dtype=float)
        w_a = np.array([p.get("vessel_weight", 1.0) for p in profs if len(p.get(angle_key, [])) == M and np.any(np.isfinite(p[angle_key]))], dtype=float)
        if len(ang_m) == 0:
            continue

        s_ang = np.zeros(M, dtype=float)
        for m_i in range(M):
            cv = ang_m[:, m_i]
            ok = np.isfinite(cv)
            if np.any(ok):
                s_ang[m_i] = np.sum(cv[ok] * w_a[ok]) / max(1e-12, float(np.sum(w_a[ok]))) if is_weighted else float(np.mean(cv[ok]))
        subj_ang_curves.append(s_ang)
        subj_ids_valid.append(sid)

        # Collect matching shear curve for this subject if available in cache
        sh_m = np.array([p[shear_key] for p in profs if len(p.get(shear_key, [])) == M and np.any(np.isfinite(p[shear_key]))], dtype=float)
        w_s = np.array([p.get("vessel_weight", 1.0) for p in profs if len(p.get(shear_key, [])) == M and np.any(np.isfinite(p[shear_key]))], dtype=float)
        if len(sh_m) > 0:
            s_sh = np.zeros(M, dtype=float)
            for m_i in range(M):
                sv = sh_m[:, m_i]
                ok = np.isfinite(sv)
                if np.any(ok):
                    s_sh[m_i] = np.sum(sv[ok] * w_s[ok]) / max(1e-12, float(np.sum(w_s[ok]))) if is_weighted else float(np.mean(sv[ok]))
            subj_sh_curves.append(s_sh)

    if not subj_ang_curves:
        return None

    fig, ax = plt.subplots(figsize=(9.2, 5.5), dpi=300)
    cmap_sub = plt.get_cmap("tab20", max(1, len(subj_ang_curves)))
    for idx_s, (sid, s_curve) in enumerate(zip(subj_ids_valid, subj_ang_curves)):
        ax.plot(x_pct, s_curve, color=cmap_sub(idx_s), lw=1.1, alpha=0.35, label=f"{sid}")

    mat_ang = np.array(subj_ang_curves, dtype=float)
    c_mean = np.mean(mat_ang, axis=0)
    c_ci = 1.96 * np.std(mat_ang, axis=0) / np.sqrt(max(1, len(mat_ang)))

    ax.plot(x_pct, c_mean, color="#2d3436", lw=3.0, label=f"Cohort Mean {angle_tex}")
    ax.fill_between(
        x_pct,
        np.clip(c_mean - c_ci, 0.0, 1.0),
        np.clip(c_mean + c_ci, 0.0, 1.0),
        color=angle_color,
        alpha=0.28,
        label="Cohort 95% CI",
    )
    ax.axhline(mu0, color="#636e72", linestyle="--", lw=1.2, label=f"Null ({mu0_label} $\\approx$ {mu0:.3f})")

    if df_cohort is not None and cohort_col in df_cohort.columns:
        add_null_stats_textbox(ax, df_cohort[cohort_col].to_numpy(), mu0=mu0, mu0_label=mu0_label, weights=None, loc="upper right")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Normalized Arc-Length Position Along Vessel Spine (%)", fontweight="bold")
    ax.set_ylabel(f"{angle_tex}{w_lbl}", fontweight="bold")

    # Right Y-axis: cohort mean dashed shear curve (no ribbon)
    if subj_sh_curves:
        m_sh = np.mean(np.array(subj_sh_curves, dtype=float), axis=0)
        ax2 = ax.twinx()
        ax2.plot(
            x_pct, m_sh, color="#e17055", lw=2.2, linestyle="--",
            label=f"{shear_tex} (Mean={np.mean(m_sh):.4f})",
        )
        ax2.set_ylim(bottom=0.0, top=max(0.05, float(np.nanmax(m_sh)) * 1.45))
        ax2.set_ylabel(shear_tex, fontweight="bold", color="#e17055")
        ax2.tick_params(axis="y", colors="#e17055")
        ax2.grid(False)
        h1, lab1 = ax.get_legend_handles_labels()
        h2, lab2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, lab1 + lab2, frameon=True, bbox_to_anchor=(1.14, 1.0), loc="upper left", fontsize=7.5, ncol=2)
    else:
        ax.legend(frameon=True, bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7.5, ncol=2)

    ax.set_title(f"Cohort ({mod_tag}): {title_label} Profile (TP1){w_lbl}", fontsize=10.8, fontweight="bold")
    out_path = images_dir / f"cohort_{fname_tag}_arclength_profile{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --- The 4 Public Plot Functions (same signatures already called by generate_all_strain_plots) ---

def plot_strain_radial_alignment_arclength_profile(
    arc_profiles: list, prefix: str, mod_tag: str, images_dir: Path, is_weighted: bool = False, df_1: pd.DataFrame | None = None
) -> Path | None:
    """Plot 2.11 (Subject): |cos(alpha)| + Right-Axis In-Plane Shear |e_rtheta|."""
    return _plot_subject_angle_with_shear(
        arc_profiles=arc_profiles, df_1=df_1, angle_key="rad_cos", shear_key="shear_rtheta",
        df_col="mean_radial_alignment_cos", mu0=2.0 / np.pi, mu0_label="$2/\\pi$",
        angle_color="#6c5ce7", angle_tex="$|\\cos\\alpha|$", shear_tex="In-Plane Shear $|\\epsilon_{r\\theta}|$",
        title_label="Radial Alignment ($|\\cos\\alpha|$) & In-Plane Shear", fname_tag="strain_radial_alignment",
        prefix=prefix, mod_tag=mod_tag, images_dir=images_dir, is_weighted=is_weighted,
    )


def plot_strain_plane_alignment_arclength_profile(
    arc_profiles: list, prefix: str, mod_tag: str, images_dir: Path, is_weighted: bool = False, df_1: pd.DataFrame | None = None
) -> Path | None:
    """Plot 2.11B (Subject): cos(beta) + Right-Axis Out-of-Plane Shear |e_rt|."""
    return _plot_subject_angle_with_shear(
        arc_profiles=arc_profiles, df_1=df_1, angle_key="plane_cos", shear_key="shear_rt",
        df_col="mean_plane_alignment_cos", mu0=np.pi / 4.0, mu0_label="$\\pi/4$",
        angle_color="#00b894", angle_tex="$\\cos\\beta$", shear_tex="Out-of-Plane Shear $|\\epsilon_{rt}|$",
        title_label="3D Plane Alignment ($\\cos\\beta$) & Out-of-Plane Shear", fname_tag="strain_plane_alignment",
        prefix=prefix, mod_tag=mod_tag, images_dir=images_dir, is_weighted=is_weighted,
    )


def plot_cohort_strain_radial_alignment_arclength_profile(
    subj_arc_records: list, mod_tag: str, images_dir: Path, is_weighted: bool = False, df_cohort: pd.DataFrame | None = None
) -> Path | None:
    """Plot 2.12 (Cohort): |cos(alpha)| + Right-Axis In-Plane Shear |e_rtheta|."""
    col = "tp1_wmean_radial_alignment_cos" if is_weighted else "tp1_mean_radial_alignment_cos"
    return _plot_cohort_angle_with_shear(
        subj_arc_records=subj_arc_records, df_cohort=df_cohort, angle_key="rad_cos", shear_key="shear_rtheta",
        cohort_col=col, mu0=2.0 / np.pi, mu0_label="$2/\\pi$",
        angle_color="#6c5ce7", angle_tex="$|\\cos\\alpha|$", shear_tex="In-Plane Shear $|\\epsilon_{r\\theta}|$",
        title_label="Radial Alignment ($|\\cos\\alpha|$) & In-Plane Shear", fname_tag="strain_radial_alignment",
        mod_tag=mod_tag, images_dir=images_dir, is_weighted=is_weighted,
    )


def plot_cohort_strain_plane_alignment_arclength_profile(
    subj_arc_records: list, mod_tag: str, images_dir: Path, is_weighted: bool = False, df_cohort: pd.DataFrame | None = None
) -> Path | None:
    """Plot 2.12C (Cohort): cos(beta) + Right-Axis Out-of-Plane Shear |e_rt|."""
    col = "tp1_wmean_plane_alignment_cos" if is_weighted else "tp1_mean_plane_alignment_cos"
    return _plot_cohort_angle_with_shear(
        subj_arc_records=subj_arc_records, df_cohort=df_cohort, angle_key="plane_cos", shear_key="shear_rt",
        cohort_col=col, mu0=np.pi / 4.0, mu0_label="$\\pi/4$",
        angle_color="#00b894", angle_tex="$\\cos\\beta$", shear_tex="Out-of-Plane Shear $|\\epsilon_{rt}|$",
        title_label="3D Plane Alignment ($\\cos\\beta$) & Out-of-Plane Shear", fname_tag="strain_plane_alignment",
        mod_tag=mod_tag, images_dir=images_dir, is_weighted=is_weighted,
    )


def plot_strain_radial_alignment_vs_dilation(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.13: Radial Alignment |cos alpha| vs Transverse Dilation (TP1 mask)."""
    if len(df_1) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    cos_raw = df_1["mean_radial_alignment_cos"].to_numpy(dtype=float)
    valid_c = np.isfinite(cos_raw)
    if not np.any(valid_c):
        return None

    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    x_tr_c = df_1["mean_eps_transverse"].to_numpy(dtype=float)[valid_c]
    y_cos_c = cos_raw[valid_c]
    cal_c = df_1["mean_caliber_mm"].to_numpy(dtype=float)[valid_c]

    sc_c = ax.scatter(
        x_tr_c,
        y_cos_c,
        c=cal_c,
        cmap="plasma",
        s=pt_sizes[valid_c],
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
    )
    plt.colorbar(sc_c, ax=ax, label="Mean Vessel Caliber (mm)")
    _fit_and_plot_trend(ax, x_tr_c, y_cos_c, w_vec[valid_c] if (is_weighted and w_vec is not None) else None)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.axvline(0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Transverse Dilation $\\epsilon_{\\text{cross}}$", fontweight="bold")
    ax.set_ylabel("Radial Strain Collinearity $|\\cos\\alpha| \\in [0, 1]$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): Radial Alignment vs. Dilation (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=True, fontsize=9)
    out_path = images_dir / f"{prefix}_strain_radial_alignment_vs_dilation{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_strain_trE_vs_log_jacobian(
    df_1: pd.DataFrame,
    prefix: str,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.15: Strain Tensor Trace tr(E) vs. Log-Jacobian ln(det J) Kinematic Relation (Audit Point +8)."""
    if len(df_1) == 0 or "mean_log_jacobian" not in df_1.columns or "volumetric_strain_trE" not in df_1.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    w_vec = df_1["vessel_weight"].to_numpy(dtype=float) if "vessel_weight" in df_1.columns else None
    pt_sizes = _marker_sizes(df_1, is_weighted)

    x_lj = df_1["mean_log_jacobian"].to_numpy(dtype=float)
    y_tre = df_1["volumetric_strain_trE"].to_numpy(dtype=float)
    valid = np.isfinite(x_lj) & np.isfinite(y_tre)
    if np.sum(valid) < 3:
        return None

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    c_cal = df_1["mean_caliber_mm"].to_numpy(dtype=float)
    sc = ax.scatter(
        x_lj[valid],
        y_tre[valid],
        c=c_cal[valid],
        cmap="viridis",
        s=pt_sizes[valid],
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
    )
    plt.colorbar(sc, ax=ax, label="Mean Vessel Caliber (mm)")

    lim = max(float(np.nanmax(np.abs(x_lj[valid]))), float(np.nanmax(np.abs(y_tre[valid]))), 0.15) * 1.15
    x_grid = np.linspace(-lim, lim, 120)
    ax.plot(x_grid, x_grid, "r--", lw=1.4, label="First-Order Identity ($\\text{tr}(E) = \\ln\\det J$)")
    ax.plot(
        x_grid,
        0.5 * (np.exp(2.0 * x_grid / 3.0) - 1.0) * 3.0,
        color="#00b894",
        linestyle="-.",
        lw=1.5,
        label="Isotropic Curve ($\\text{tr}(E) = \\frac{3}{2}(e^{2\\ln\\det J / 3} - 1)$)",
    )
    _fit_and_plot_trend(ax, x_lj, y_tre, w_vec if is_weighted else None, color="#2d3436")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="gray", linestyle=":", lw=0.8)
    ax.axvline(0, color="gray", linestyle=":", lw=0.8)
    ax.set_xlabel("Log-Jacobian Volumetric Change $\\ln\\det(J)$", fontweight="bold")
    ax.set_ylabel("Green–Lagrange Strain Trace $\\text{tr}(E)$", fontweight="bold")
    ax.set_title(
        f"Subject {prefix} ({mod_tag}): $\\text{{tr}}(E)$ vs. $\\ln\\det(J)$ Kinematic Relation (TP1){w_lbl}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    out_path = images_dir / f"{prefix}_strain_trE_vs_log_jacobian{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ==============================================================================
# COHORT-LEVEL INDIVIDUAL PLOTTING FUNCTIONS
# ==============================================================================

def plot_cohort_strain_transverse_waterfall(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.9 (Cohort): Subject Transverse Dilation Waterfall (TP1 mask)."""
    tr_col = "tp1_wmean_transverse_strain" if is_weighted else "tp1_mean_transverse_strain"
    if len(df_cohort) == 0 or tr_col not in df_cohort.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    fig, ax = plt.subplots(figsize=(max(8, len(df_cohort) * 0.8), 5), dpi=300)
    df_s = df_cohort.sort_values(by=tr_col, ascending=True).reset_index(drop=True)
    y_vals = df_s[tr_col].to_numpy()
    x_idx = np.arange(len(df_s))
    cols = ["#00b894" if v >= 0 else "#d63031" for v in y_vals]

    ax.bar(x_idx, y_vals, color=cols, edgecolor="black", linewidth=0.8, width=0.6)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axhline(
        np.mean(y_vals),
        color="#0984e3",
        linestyle="--",
        linewidth=1.5,
        label=f"Cohort Mean = {np.mean(y_vals):+.4f}",
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(df_s["subject_id"], rotation=45, ha="right", fontweight="bold")
    ax.set_ylabel(f"Mean Transverse Dilation $\\epsilon_{{\\text{{cross}}}}${w_lbl}", fontweight="bold")
    ax.set_title(
        f"Cohort ({mod_tag}): Subject Transverse Dilation Waterfall (TP1){w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(frameon=True)
    out_path = images_dir / f"cohort_strain_transverse_waterfall{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cohort_strain_radial_alignment_waterfall(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.14 (Cohort): Subject Radial Alignment |cos alpha| Waterfall (TP1 mask)."""
    cos_col = "tp1_wmean_radial_alignment_cos" if is_weighted else "tp1_mean_radial_alignment_cos"
    if len(df_cohort) == 0 or cos_col not in df_cohort.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    fig, ax = plt.subplots(figsize=(max(8, len(df_cohort) * 0.8), 5), dpi=300)
    df_s = df_cohort.sort_values(by=cos_col, ascending=True).reset_index(drop=True)
    y_vals = df_s[cos_col].to_numpy()
    x_idx = np.arange(len(df_s))
    cols = ["#6c5ce7" if v >= 0 else "#e17055" for v in y_vals]

    ax.bar(x_idx, y_vals, color=cols, edgecolor="black", linewidth=0.8, width=0.6)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axhline(
        np.mean(y_vals),
        color="#0984e3",
        linestyle="--",
        linewidth=1.5,
        label=f"Cohort Mean = {np.mean(y_vals):+.4f}",
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(df_s["subject_id"], rotation=45, ha="right", fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel(f"Mean Radial Collinearity $|\\cos\\alpha|${w_lbl}", fontweight="bold")
    ax.set_title(
        f"Cohort ({mod_tag}): Subject Radial Strain Collinearity Waterfall (TP1){w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(frameon=True)
    out_path = images_dir / f"cohort_strain_radial_alignment_waterfall{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cohort_strain_distribution_comparison(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.10 (Cohort): Cohort Strain Modes Distribution Comparison (TP1 mask)."""
    if len(df_cohort) == 0:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    tr_col = "tp1_wmean_transverse_strain" if is_weighted else "tp1_mean_transverse_strain"
    ax_col = "tp1_wmean_axial_strain" if is_weighted else "tp1_mean_axial_strain"
    p1_col = "tp1_wmean_perp1_strain" if is_weighted else "tp1_mean_perp1_strain"
    p2_col = "tp1_wmean_perp2_strain" if is_weighted else "tp1_mean_perp2_strain"
    tre_col = "tp1_wmean_volumetric_strain_trE" if is_weighted else "tp1_mean_volumetric_strain_trE"
    detj_col = "tp1_wmean_jacobian_vol_strain" if is_weighted else "tp1_mean_jacobian_vol_strain"
    cos_col = "tp1_wmean_radial_alignment_cos" if is_weighted else "tp1_mean_radial_alignment_cos"
    p_beta_col = "tp1_wmean_plane_alignment_cos" if is_weighted else "tp1_mean_plane_alignment_cos"

    m_cols = [ax_col, p1_col, p2_col, tr_col, tre_col, detj_col, cos_col, p_beta_col]
    m_cols = [c for c in m_cols if c in df_cohort.columns]
    if not m_cols:
        return None

    label_map = {
        ax_col: "$\\epsilon_{\\text{axial}}$",
        p1_col: "$\\epsilon_{\\perp,1}$",
        p2_col: "$\\epsilon_{\\perp,2}$",
        tr_col: "$\\epsilon_{\\text{cross}}$",
        tre_col: "$\\text{tr}(E)$",
        detj_col: "$\\det(J)-1$",
        cos_col: "$|\\cos\\alpha|$",
        p_beta_col: "$\\cos\\beta$",
    }
    color_map = {
        ax_col: "#0984e3",
        p1_col: "#00cec9",
        p2_col: "#fdcb6e",
        tr_col: "#e17055",
        tre_col: "#00b894",
        detj_col: "#2ecc71",
        cos_col: "#6c5ce7",
        p_beta_col: "#0984e3",
    }

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    b_data = [df_cohort[c].dropna().to_numpy() for c in m_cols]
    b_lbls = [label_map[c] for c in m_cols]
    b_colors = [color_map[c] for c in m_cols]
    bp = ax.boxplot(b_data, patch_artist=True, widths=0.45, showfliers=True)
    ax.set_xticks(range(1, len(b_lbls) + 1))
    ax.set_xticklabels(b_lbls, fontweight="bold")
    for patch, col in zip(bp["boxes"], b_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_ylabel(f"Subject-Level Mean Value{w_lbl}", fontweight="bold")
    ax.set_title(
        f"Cohort ({mod_tag}): Distribution of Continuum Strain Modes & Alignment (TP1){w_lbl}",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path = images_dir / f"cohort_strain_distribution_comparison{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path



def plot_cohort_strain_arclength_ribbon_profile(
    subj_arc_records: list,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.12B (Cohort): Single-Panel Dual-Y-Axis Unsigned Strain & Shear Profile.

    Left Y-axis: Cohort mean |e_axial| (blue), ||B_perp||_F L2 cross-sectional norm (red),
                 and out-of-plane shear amplitude a_shear (green) with 95% CI ribbons.
    Right Y-axis (0-100%): Exact 3-way Frobenius energy share P_axial + P_cross + P_shear = 100%
                           as matching-color dashed lines (no ribbons).
    """
    if not subj_arc_records:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""
    M = config.SPLINE_EVAL_POINTS
    x_pct = np.linspace(0.0, 100.0, M)

    subj_ax, subj_cr, subj_sh = [], [], []
    subj_pax, subj_pcr, subj_psh = [], [], []

    for _, profs in subj_arc_records:
        vp = [p for p in profs if len(p.get("abs_e_ax", [])) == M and len(p.get("l2_e_cross", [])) == M]
        if not vp:
            continue
        w_p = np.array([p.get("vessel_weight", 1.0) for p in vp], dtype=float)

        def _s_avg(key):
            mat = np.array([p[key] for p in vp], dtype=float)
            out = np.zeros(M)
            for m_i in range(M):
                ok = np.isfinite(mat[:, m_i])
                if np.any(ok):
                    out[m_i] = (
                        np.sum(mat[ok, m_i] * w_p[ok]) / max(1e-12, float(np.sum(w_p[ok])))
                        if is_weighted else float(np.mean(mat[ok, m_i]))
                    )
            return out

        subj_ax.append(_s_avg("abs_e_ax"))
        subj_cr.append(_s_avg("l2_e_cross"))
        if all(len(p.get("e_shear", [])) == M for p in vp):
            subj_sh.append(_s_avg("e_shear"))
        if all(len(p.get("pct_ax", [])) == M and len(p.get("pct_sh", [])) == M for p in vp):
            subj_pax.append(_s_avg("pct_ax"))
            subj_pcr.append(_s_avg("pct_cr"))
            subj_psh.append(_s_avg("pct_sh"))

    if not subj_ax:
        return None

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=300)
    col_ax, col_cr, col_sh = "#0984e3", "#d63031", "#00b894"

    mat_ax, mat_cr = np.array(subj_ax), np.array(subj_cr)
    m_ax, ci_ax = np.mean(mat_ax, axis=0), 1.96 * np.std(mat_ax, axis=0) / np.sqrt(len(mat_ax))
    m_cr, ci_cr = np.mean(mat_cr, axis=0), 1.96 * np.std(mat_cr, axis=0) / np.sqrt(len(mat_cr))

    l1, = ax.plot(x_pct, m_ax, color=col_ax, lw=2.6, label="Axial $|e_{\\mathrm{axial}}|$ (Left)")
    ax.fill_between(x_pct, np.maximum(0.0, m_ax - ci_ax), m_ax + ci_ax, color=col_ax, alpha=0.22)

    l2, = ax.plot(x_pct, m_cr, color=col_cr, lw=2.6, label="Cross-Sec. $\\|B_\\perp\\|_F$ (Left)")
    ax.fill_between(x_pct, np.maximum(0.0, m_cr - ci_cr), m_cr + ci_cr, color=col_cr, alpha=0.22)

    handles = [l1, l2]
    amp_txt = f"Mean ($N={len(mat_ax)}$): $|e_{{\\mathrm{{ax}}}}|={np.mean(m_ax):.4f}$, $\\|B_\\perp\\|_F={np.mean(m_cr):.4f}$"

    if subj_sh:
        mat_sh = np.array(subj_sh)
        m_sh, ci_sh = np.mean(mat_sh, axis=0), 1.96 * np.std(mat_sh, axis=0) / np.sqrt(len(mat_sh))
        l_sh, = ax.plot(x_pct, m_sh, color=col_sh, lw=2.6, label="Shear $a_{\\mathrm{shear}}$ (Left)")
        ax.fill_between(x_pct, np.maximum(0.0, m_sh - ci_sh), m_sh + ci_sh, color=col_sh, alpha=0.22)
        handles.append(l_sh)
        amp_txt += f", $a_{{\\mathrm{{sh}}}}={np.mean(m_sh):.4f}$"

    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Normalized Arc-Length Position Along Vessel Spine (%)", fontweight="bold")
    ax.set_ylabel(f"Deformation Amplitude (Mean ± 95% CI){w_lbl}", fontweight="bold")

    summary_lines = [amp_txt]
    if subj_pax and subj_pcr and subj_psh:
        m_pax = np.mean(np.array(subj_pax), axis=0)
        m_pcr = np.mean(np.array(subj_pcr), axis=0)
        m_psh = np.mean(np.array(subj_psh), axis=0)
        ax2 = ax.twinx()
        p1, = ax2.plot(x_pct, m_pax, color=col_ax, lw=2.0, linestyle="--", label="$P_{\\mathrm{axial}}$ % (Right)")
        p2, = ax2.plot(x_pct, m_pcr, color=col_cr, lw=2.0, linestyle="--", label="$P_{\\mathrm{cross}}$ % (Right)")
        p3, = ax2.plot(x_pct, m_psh, color=col_sh, lw=2.0, linestyle="--", label="$P_{\\mathrm{shear}}$ % (Right)")
        ax2.set_ylim(0.0, 100.0)
        ax2.set_ylabel("Full-Tensor Frobenius Energy Share (%)", fontweight="bold")
        ax2.grid(False)
        handles.extend([p1, p2, p3])
        summary_lines.append(
            f"Energy Split: Axial {np.mean(m_pax):.1f}% | Cross {np.mean(m_pcr):.1f}% | Shear {np.mean(m_psh):.1f}%"
        )

    ax.text(
        0.50, 0.97, "\n".join(summary_lines),
        transform=ax.transAxes, ha="center", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#b2bec3", alpha=0.92),
    )
    ax.legend(handles=handles, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.3)
    ax.set_title(
        f"Cohort ({mod_tag}): Unsigned Deformation Amplitudes & 3-Way Frobenius Energy Split (TP1){w_lbl}",
        fontsize=10.8, fontweight="bold",
    )
    out_path = images_dir / f"cohort_strain_arclength_ribbon_profile{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def plot_cohort_strain_plane_alignment_waterfall(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.14B (Cohort): Subject 3D Cross-Sectional Plane Alignment cos(beta) Waterfall (TP1)."""
    cos_col = "tp1_wmean_plane_alignment_cos" if is_weighted else "tp1_mean_plane_alignment_cos"
    if len(df_cohort) == 0 or cos_col not in df_cohort.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    fig, ax = plt.subplots(figsize=(max(8, len(df_cohort) * 0.8), 5), dpi=300)
    df_s = df_cohort.sort_values(by=cos_col, ascending=True).reset_index(drop=True)
    y_vals = df_s[cos_col].to_numpy()
    x_idx = np.arange(len(df_s))

    ax.bar(x_idx, y_vals, color="#00b894", edgecolor="black", linewidth=0.8, width=0.6)
    ax.axhline(
        np.pi / 4.0,
        color="#d63031",
        linestyle=":",
        linewidth=1.3,
        label="3D Random Null ($\\pi/4 \\approx 0.785$)",
    )
    ax.axhline(
        np.mean(y_vals),
        color="#0984e3",
        linestyle="--",
        linewidth=1.5,
        label=f"Cohort Mean = {np.mean(y_vals):+.4f}",
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(df_s["subject_id"], rotation=45, ha="right", fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel(f"Mean 3D Plane Alignment $\\cos\\beta${w_lbl}", fontweight="bold")
    ax.set_title(
        f"Cohort ({mod_tag}): Subject 3D Cross-Sectional Plane Alignment ($\\cos\\beta$) Waterfall (TP1){w_lbl}",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(frameon=True)
    out_path = images_dir / f"cohort_strain_plane_alignment_waterfall{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

def plot_cohort_strain_trE_vs_log_jacobian(
    df_cohort: pd.DataFrame,
    mod_tag: str,
    images_dir: Path,
    is_weighted: bool = False,
) -> Path | None:
    """Plot 2.15B (Cohort): Subject-Level tr(E) vs. ln(det J) Kinematic Relation (TP1 mask)."""
    lj_col = "tp1_wmean_log_jacobian" if is_weighted else "tp1_mean_log_jacobian"
    tre_col = "tp1_wmean_volumetric_strain_trE" if is_weighted else "tp1_mean_volumetric_strain_trE"
    if len(df_cohort) == 0 or lj_col not in df_cohort.columns or tre_col not in df_cohort.columns:
        return None

    w_suf = "_weighted" if is_weighted else ""
    w_lbl = " [Weighted $w_i$]" if is_weighted else ""

    x_lj = df_cohort[lj_col].to_numpy(dtype=float)
    y_tre = df_cohort[tre_col].to_numpy(dtype=float)
    valid = np.isfinite(x_lj) & np.isfinite(y_tre)
    if np.sum(valid) < 3:
        return None

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    ax.scatter(
        x_lj[valid],
        y_tre[valid],
        color="#0984e3",
        edgecolors="black",
        linewidths=0.6,
        s=55,
        alpha=0.85,
        label="Subjects ($N$)",
    )
    lim = max(float(np.nanmax(np.abs(x_lj[valid]))), float(np.nanmax(np.abs(y_tre[valid]))), 0.05) * 1.2
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="Identity ($\\text{tr}(E) = \\ln\\det J$)")
    _fit_and_plot_trend(ax, x_lj[valid], y_tre[valid], None, color="#2d3436")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="gray", linestyle=":", lw=0.8)
    ax.axvline(0, color="gray", linestyle=":", lw=0.8)
    ax.set_xlabel(f"Subject Mean Log-Jacobian $\\ln\\det(J)${w_lbl}", fontweight="bold")
    ax.set_ylabel(f"Subject Mean Strain Trace $\\text{{tr}}(E)${w_lbl}", fontweight="bold")
    ax.set_title(
        f"Cohort ({mod_tag}): $\\text{{tr}}(E)$ vs. $\\ln\\det(J)$ Concordance (TP1){w_lbl}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=9, loc="upper left")
    out_path = images_dir / f"cohort_strain_trE_vs_log_jacobian{w_suf}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ==============================================================================
# MASTER DISPATCH FUNCTION
# ==============================================================================

def generate_all_strain_plots(
    context: SubjectContext | None,
    cohort_results: list[dict] | None,
    images_dir: Path,
    is_cohort: bool,
) -> list[Path]:
    """Master dispatch function for Biomechanical Strain plots."""
    created: list[Path] = []

    if not is_cohort and context is not None:
        df_strains = context.shared_data.get("df_strains", pd.DataFrame())
        arc_profiles = context.shared_data.get("arc_profiles", [])
        objs_tp1 = context.shared_data.get("pvs_objects_tp1", [])
        objs_tp2 = context.shared_data.get("pvs_objects_tp2", [])
        prefix = context.subject_id
        mod_tag = context.modality

        if len(df_strains) == 0:
            return created

        df_1 = df_strains[df_strains["timepoint_source"] == "tp1"].copy()
        df_2 = df_strains[df_strains["timepoint_source"] == "tp2"].copy()

        for is_w in (False, True):
            p21 = plot_strain_modes_tp1_vs_tp2(df_1, df_2, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p21:
                created.append(p21)

            p22 = plot_strain_axial_vs_transverse_phase(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p22:
                created.append(p22)

            p23 = plot_strain_caliber_scaling(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p23:
                created.append(p23)

            p23b = plot_strain_length_scaling(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p23b:
                created.append(p23b)

            p24 = plot_strain_volume_vs_anisotropy(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p24:
                created.append(p24)

            p25 = plot_strain_branched_vs_unbranched(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p25:
                created.append(p25)

            p27 = plot_strain_orientation_dependence(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p27:
                created.append(p27)

            p28 = plot_strain_arclength_ribbon_profile(arc_profiles, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p28:
                created.append(p28)

            p211 = plot_strain_radial_alignment_arclength_profile(arc_profiles, prefix, mod_tag, images_dir, is_weighted=is_w, df_1=df_1)
            if p211:
                created.append(p211)

            p211b = plot_strain_plane_alignment_arclength_profile(arc_profiles, prefix, mod_tag, images_dir, is_weighted=is_w, df_1=df_1)
            if p211b:
                created.append(p211b)

            p213 = plot_strain_radial_alignment_vs_dilation(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p213:
                created.append(p213)

            p215 = plot_strain_trE_vs_log_jacobian(df_1, prefix, mod_tag, images_dir, is_weighted=is_w)
            if p215:
                created.append(p215)

        p26 = plot_strain_morphometric_envelope(objs_tp1, objs_tp2, prefix, mod_tag, images_dir)
        if p26:
            created.append(p26)

    elif is_cohort and cohort_results:
        df_cohort = pd.DataFrame(cohort_results)
        if len(df_cohort) == 0:
            return created

        mod_tag = str(df_cohort["modality"].iloc[0]) if "modality" in df_cohort.columns else config.DEFAULT_MODALITY
        run_root = Path(images_dir).parent

        subj_arc_records = []
        for r in cohort_results:
            sid = r.get("subject_id")
            if not sid:
                continue
            cache_p = run_root / sid / "pvs_dataset_cache.pkl.gz"
            if cache_p.is_file():
                try:
                    with gzip.open(cache_p, "rb") as f_in:
                        payload = pickle.load(f_in)
                    profs = [p for p in payload.get("arc_profiles", []) if p.get("timepoint_source") == "tp1"]
                    if profs:
                        subj_arc_records.append((sid, profs))
                except Exception:
                    pass

        for is_w in (False, True):
            cp29 = plot_cohort_strain_transverse_waterfall(df_cohort, mod_tag, images_dir, is_weighted=is_w)
            if cp29:
                created.append(cp29)

            cp214 = plot_cohort_strain_radial_alignment_waterfall(df_cohort, mod_tag, images_dir, is_weighted=is_w)
            if cp214:
                created.append(cp214)

            cp210 = plot_cohort_strain_distribution_comparison(df_cohort, mod_tag, images_dir, is_weighted=is_w)
            if cp210:
                created.append(cp210)

            cp212 = plot_cohort_strain_radial_alignment_arclength_profile(
                subj_arc_records, mod_tag, images_dir, is_weighted=is_w, df_cohort=df_cohort
            )
            if cp212:
                created.append(cp212)

            cp212b = plot_cohort_strain_arclength_ribbon_profile(
                subj_arc_records, mod_tag, images_dir, is_weighted=is_w
            )
            if cp212b:
                created.append(cp212b)

            cp212c = plot_cohort_strain_plane_alignment_arclength_profile(
                subj_arc_records, mod_tag, images_dir, is_weighted=is_w, df_cohort=df_cohort
            )
            if cp212c:
                created.append(cp212c)

            # Plot 2.14B (Cohort): 3D Plane Alignment cos(beta) Waterfall
            cp214b = plot_cohort_strain_plane_alignment_waterfall(
                df_cohort, mod_tag, images_dir, is_weighted=is_w
            )
            if cp214b:
                created.append(cp214b)

            cp215b = plot_cohort_strain_trE_vs_log_jacobian(df_cohort, mod_tag, images_dir, is_weighted=is_w)
            if cp215b:
                created.append(cp215b)

    return created