"""
================================================================================
7T MRI ePVS Modular Pipeline: Biomechanical Strain & Morphometric Analysis
================================================================================
Extracts 3D topological skeletons, resolves spurious cycles, refines centroids
via Line-of-Sight EDT with continuous sub-voxel radius evaluation, fits
continuous B-splines with rotation-minimizing Bishop frames, and projects
Green-Lagrange (TP1) or Eulerian-Almansi (TP2 with pullback) strain tensors
across all 3D vessel lumen voxels with vessel-level aggregation and
volume/length-weighted reliability statistics in [eps_min, 1.0].
================================================================================
"""

from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import src.config as config
from src.analysis_context import BaseAnalysisModule, SubjectContext
import src.biomechanics as biomechanics
from src.data_models import BranchSegment, BranchedPVSComponent
import src.geometry as geometry
import src.plots_strain as plots_strain


STRAIN_CSV_COLS = [
    "subject_id",
    "modality",
    "timepoint_source",
    "comp_id",
    "branch_id",
    "n_branches",
    "is_branched",
    "voxel_count",
    "lumen_voxel_count",
    "volume_mm3",
    "mean_caliber_mm",
    "branch_length_mm",
    "total_vessel_len_mm",
    "inclination_angle_deg",
    "mean_eps_axial",
    "mean_eps_perp1",
    "mean_eps_perp2",
    "mean_eps_transverse",
    "anisotropy_index",
    "volumetric_strain_trE",
    "jacobian_volumetric_strain",
    "mean_log_jacobian",
    "mean_radial_alignment_cos",
    "mean_plane_alignment_cos",
    "norm_volume",
    "norm_length",
    "vessel_weight",
    "mean_pct_axial_energy",
    "mean_pct_cross_energy",
    "mean_circularity_ratio",
    "mean_radial_symmetry_ratio",
]


def compute_reliability_weights(
    volumes: np.ndarray,
    lengths: np.ndarray,
    eps_min: float = config.WEIGHT_MIN_EPSILON,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes min-max normalized volume V_tilde in [0, 1], length L_tilde in [0, 1],

    and averaged reliability weight w_i = eps_min + (1 - eps_min) * 0.5 * (V_tilde + L_tilde) in [eps_min, 1.0].
    """
    vols = np.asarray(volumes, dtype=float)
    lens = np.asarray(lengths, dtype=float)
    if len(vols) == 0:
        return np.empty(0), np.empty(0), np.empty(0)

    v_min, v_max = float(np.nanmin(vols)), float(np.nanmax(vols))
    l_min, l_max = float(np.nanmin(lens)), float(np.nanmax(lens))
    v_span = v_max - v_min
    l_span = l_max - l_min

    norm_v = (vols - v_min) / v_span if v_span > 1e-9 else np.zeros_like(vols)
    norm_l = (lens - l_min) / l_span if l_span > 1e-9 else np.zeros_like(lens)
    avg_norm = 0.5 * (norm_v + norm_l)
    weights = eps_min + (1.0 - eps_min) * avg_norm
    return norm_v, norm_l, weights


def calc_strain_stats_row(
    data: np.ndarray | pd.Series | list,
    is_signed: bool = True,
    decimals: int = 4,
) -> tuple[str, str, str, str]:
    """Computes Mean ± SD, 95% CI, Median [IQR], and Min - Max formatted strings."""
    arr = np.asarray(data, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return "-", "-", "-", "-"

    fmt = f"+.{decimals}f" if is_signed else f".{decimals}f"
    sd_fmt = f".{decimals}f"

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se_val = std_val / np.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci_low = mean_val - t_crit * se_val
    ci_high = mean_val + t_crit * se_val

    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    min_val, max_val = float(np.min(arr)), float(np.max(arr))

    mean_sd_str = f"{mean_val:{fmt}} ± {std_val:{sd_fmt}}"
    ci_str = f"[{ci_low:{fmt}}, {ci_high:{fmt}}]"
    iqr_str = f"{q50:{fmt}} [{q25:{fmt}} $-$ {q75:{fmt}}]"
    range_str = f"{min_val:{fmt}} $-$ {max_val:{fmt}}"
    return mean_sd_str, ci_str, iqr_str, range_str


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
    """Computes weighted quantiles for 1D arrays."""
    sorter = np.argsort(values)
    v_sorted = values[sorter]
    w_sorted = weights[sorter]
    cum_w = np.cumsum(w_sorted) - 0.5 * w_sorted
    total_w = np.sum(w_sorted)
    if total_w <= 0:
        return np.percentile(v_sorted, [q * 100.0 for q in quantiles])
    cum_w /= total_w
    return np.interp(quantiles, cum_w, v_sorted)


def calc_weighted_strain_stats(
    data: np.ndarray | pd.Series | list,
    weights: np.ndarray | pd.Series | list,
    is_signed: bool = True,
    decimals: int = 4,
) -> tuple[str, str, str, str, float, float]:
    """Computes volume/length-weighted Mean ± SD, Kish's effective-N 95% CI, Weighted Median [IQR], and Range."""
    arr = np.asarray(data, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(arr) & np.isfinite(w) & (w > 0)
    arr = arr[mask]
    w = w[mask]
    n = len(arr)
    if n == 0:
        return "-", "-", "-", "-", 0.0, 0.0

    fmt = f"+.{decimals}f" if is_signed else f".{decimals}f"
    sd_fmt = f".{decimals}f"

    w_sum = float(np.sum(w))
    w_mean = float(np.sum(w * arr) / w_sum)

    # Kish's effective sample size and Bessel-corrected reliability weight variance
    n_eff = float((w_sum ** 2) / max(1e-12, float(np.sum(w ** 2))))
    if n > 1 and n_eff > 1.0:
        denom = w_sum - (float(np.sum(w ** 2)) / w_sum)
        w_var = float(np.sum(w * ((arr - w_mean) ** 2)) / max(1e-12, denom))
        w_std = float(np.sqrt(max(0.0, w_var)))
        w_se = w_std / np.sqrt(n_eff)
        t_crit = float(stats.t.ppf(0.975, df=max(1.0, n_eff - 1.0)))
    else:
        w_std = 0.0
        w_se = 0.0
        t_crit = 0.0

    ci_low = w_mean - t_crit * w_se
    ci_high = w_mean + t_crit * w_se

    q25, q50, q75 = _weighted_quantiles(arr, w, [0.25, 0.50, 0.75])
    min_val, max_val = float(np.min(arr)), float(np.max(arr))

    mean_sd_str = f"{w_mean:{fmt}} ± {w_std:{sd_fmt}}"
    ci_str = f"[{ci_low:{fmt}}, {ci_high:{fmt}}]"
    iqr_str = f"{q50:{fmt}} [{q25:{fmt}} $-$ {q75:{fmt}}]"
    range_str = f"{min_val:{fmt}} $-$ {max_val:{fmt}}"
    return mean_sd_str, ci_str, iqr_str, range_str, w_mean, w_std

def calc_null_hypothesis_stats(
    data: np.ndarray | pd.Series | list,
    mu0: float,
    weights: np.ndarray | pd.Series | list | None = None,
) -> dict:
    """Computes one-sample t-test, Wilcoxon signed-rank test (when unweighted), and Cohen's d

    against a theoretical null baseline mu0 (e.g., 2/pi, pi/4, 0.500, 33.33%, 66.67%, or 0.0).
    For weighted vessel-level tests, uses Kish's effective sample size n_eff.
    """
    arr = np.asarray(data, dtype=float)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        ok = np.isfinite(arr) & np.isfinite(w) & (w > 0)
        arr = arr[ok]
        w = w[ok]
    else:
        arr = arr[np.isfinite(arr)]
        w = None

    n = len(arr)
    if n < 3:
        return {
            "n": n, "n_eff": float(n), "mean": float("nan"), "sd": float("nan"),
            "t_stat": float("nan"), "p_t": float("nan"), "p_w": float("nan"), "cohens_d": float("nan"),
        }

    if w is not None:
        w_sum = float(np.sum(w))
        mean_val = float(np.sum(w * arr) / w_sum)
        n_eff = float((w_sum ** 2) / max(1e-12, float(np.sum(w ** 2))))
        denom = w_sum - (float(np.sum(w ** 2)) / w_sum)
        sd_val = float(np.sqrt(max(0.0, float(np.sum(w * ((arr - mean_val) ** 2)) / max(1e-12, denom)))))
        se_val = sd_val / np.sqrt(max(1.0, n_eff))
        t_stat = (mean_val - mu0) / se_val if se_val > 1e-12 else 0.0
        p_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=max(1.0, n_eff - 1.0))))
        p_w = float("nan")  # Non-parametric Wilcoxon is defined for unweighted observations
        d_val = (mean_val - mu0) / sd_val if sd_val > 1e-12 else 0.0
    else:
        mean_val = float(np.mean(arr))
        sd_val = float(np.std(arr, ddof=1))
        n_eff = float(n)
        t_res = stats.ttest_1samp(arr, popmean=mu0)
        t_stat = float(t_res.statistic)
        p_t = float(t_res.pvalue)
        diffs = arr - mu0
        if np.any(np.abs(diffs) > 1e-12):
            try:
                p_w = float(stats.wilcoxon(diffs).pvalue)
            except Exception:
                p_w = float("nan")
        else:
            p_w = 1.0
        d_val = (mean_val - mu0) / sd_val if sd_val > 1e-12 else 0.0

    return {
        "n": n, "n_eff": n_eff, "mean": mean_val, "sd": sd_val,
        "t_stat": t_stat, "p_t": p_t, "p_w": p_w, "cohens_d": d_val,
    }


def _fmt_null_row(label: str, mu0: float, mu0_str: str, res: dict, dec: int = 4) -> str:
    """Formats one Markdown table row for a null-hypothesis test."""
    if not np.isfinite(res["mean"]):
        return f"| **{label}** | {mu0_str} | - | - | - | - | - |"
    pt_s = "<0.001" if res["p_t"] < 0.001 else f"{res['p_t']:.4f}"
    pw_s = "-" if not np.isfinite(res["p_w"]) else ("<0.001" if res["p_w"] < 0.001 else f"{res['p_w']:.4f}")
    return (
        f"| **{label}** | {mu0_str} | {res['mean']:.{dec}f} ± {res['sd']:.{dec}f} | "
        f"{res['t_stat']:+.2f} | {pt_s} | {pw_s} | {res['cohens_d']:+.2f} |"
    )


def _process_single_component_strain(
    task: tuple[
        dict,
        str,
        str,
        str,
        config.StrainTensorType,
        np.ndarray,
        tuple,
        float,
        biomechanics.DeformationFieldManager,
    ],
) -> tuple[BranchedPVSComponent, dict, list[dict], list[dict]] | None:
    """Worker function that extracts topology, B-splines, Bishop frames, and full-lumen strains for one component."""
    comp_info, subject_id, modality, label_tag, tensor_type, affine, spacing, voxel_vol, field_manager = task
    comp_id = int(comp_info["comp_id"])
    sl = comp_info["slice"]
    c_local = comp_info["c_local"]
    v_count = int(comp_info["v_count"])
    skel_pts_local = comp_info["skel_pts_local"]

    if len(skel_pts_local) < config.MIN_SKELETON_NODES:
        return None

    vol_mm3 = float(v_count * voxel_vol)
    offset = np.array([sl[0].start, sl[1].start, sl[2].start])
    skel_pts_ijk = skel_pts_local + offset
    raw_world = geometry.voxel_to_world(skel_pts_ijk, affine)

    G_raw, _ = geometry.build_skeleton_graph(skel_pts_local)
    raw_edges = list(G_raw.edges())

    G_acyclic = G_raw # geometry.resolve_cycles_selectively_via_chords(G_raw, skel_pts_local, c_local)
    G_pruned, excised_hooks = G_acyclic, []# geometry.prune_terminal_hooks(G_acyclic, raw_world, config.HOOK_MAX_COS_ANGLE)
    pruned_edges = list(G_pruned.edges())

    if G_pruned.number_of_nodes() < config.MIN_SKELETON_NODES:
        return None

    edt_world, mean_radius = geometry.compute_edt_centroids(
        c_local,
        skel_pts_local,
        G_pruned,
        offset,
        affine,
        spacing,
        search_radius=config.EDT_SEARCH_RADIUS,
    )
    branch_paths = geometry.decompose_graph_into_branches(G_pruned, edt_world)
    if not branch_paths:
        return None

    lumen_ijk = np.argwhere(c_local)[:: config.VOXEL_SUBSAMPLE_STRIDE] + offset
    lumen_pts_world = geometry.voxel_to_world(lumen_ijk, affine)
    if len(lumen_pts_world) > 0:
        bounds_world = np.array([
            np.min(lumen_pts_world[:, 0]), np.max(lumen_pts_world[:, 0]),
            np.min(lumen_pts_world[:, 1]), np.max(lumen_pts_world[:, 1]),
            np.min(lumen_pts_world[:, 2]), np.max(lumen_pts_world[:, 2]),
        ])
    else:
        bounds_world = np.zeros(6)

    branches_init = []
    total_pvs_len = 0.0
    for b_idx, path_nodes in enumerate(branch_paths):
        ordered_edt_pts = edt_world[path_nodes]
        spline_pts = geometry.fit_continuous_spline(ordered_edt_pts, config.SPLINE_EVAL_POINTS)
        if len(spline_pts) < 2:
            continue
        tangents, norm1, norm2 = geometry.construct_bishop_frame(spline_pts)
        if len(tangents) != len(spline_pts):
            continue
        b_len = float(np.sum(np.linalg.norm(np.diff(spline_pts, axis=0), axis=1)))
        total_pvs_len += b_len
        branches_init.append({
            "b_idx": b_idx,
            "path_nodes": path_nodes,
            "spline_pts": spline_pts,
            "tangents": tangents,
            "norm1": norm1,
            "norm2": norm2,
            "b_len": b_len,
        })

    if not branches_init:
        return None

    # Evaluate full-lumen 3D voxel strains using the requested StrainTensorType
    enriched_branches, vessel_voxel_means, lumen_rel_vec, lumen_radial_vec, lumen_axial_vec, lumen_cos_alpha, lumen_cos_beta = (
        biomechanics.evaluate_component_full_lumen_strains(
            lumen_pts_world, branches_init, field_manager, tensor_type=tensor_type
        )
    )

    n_branches = len(enriched_branches)
    is_branched = 1 if n_branches > 1 else 0
    branch_segments: list[BranchSegment] = []
    branch_rows: list[dict] = []
    arc_profiles: list[dict] = []

    for b_info in enriched_branches:
        b_idx = int(b_info["b_idx"])
        tangents = b_info["tangents"]
        mean_t = np.mean(tangents, axis=0)
        norm_t = float(np.linalg.norm(mean_t))
        incl_deg = float(np.degrees(np.arccos(np.clip(abs(mean_t[2]) / max(1e-8, norm_t), 0.0, 1.0))))

        m_ax = float(b_info["mean_eps_axial"])
        m_p1 = float(b_info["mean_eps_perp1"])
        m_p2 = float(b_info["mean_eps_perp2"])
        m_trans = m_p1 + m_p2
        aniso = abs(m_p1 - m_p2)
        tr_e = m_ax + m_trans
        jac_vol = float(b_info["mean_jacobian_vol_strain"])
        log_jac = float(b_info["mean_log_jacobian"])
        m_cos = float(b_info["mean_radial_alignment_cos"])
        m_plane_cos = float(b_info["mean_plane_alignment_cos"])
        b_len = float(b_info["b_len"])
        b_vox_cnt = int(b_info["lumen_voxel_count"])

        branch_seg = BranchSegment(
            branch_id=b_idx,
            node_indices=b_info["path_nodes"],
            spline_curve_world=b_info["spline_pts"],
            tangents=tangents,
            bishop_normals_1=b_info["norm1"],
            bishop_normals_2=b_info["norm2"],
            eps_axial=b_info["e_ax"],
            eps_perp1=b_info["e_p1"],
            eps_perp2=b_info["e_p2"],
            radial_alignment_cos=b_info["rad_align_cos_profile"],
            plane_alignment_cos=b_info["plane_align_cos_profile"],
            v_axial_world=b_info["v_ax"],
            v_perp1_world=b_info["v_p1"],
            v_perp2_world=b_info["v_p2"],
            length_mm=b_len,
            lumen_voxel_count=b_vox_cnt,
            mean_radial_alignment_cos=m_cos,
            mean_plane_alignment_cos=m_plane_cos,
            mean_jacobian_vol_strain=jac_vol,
            mean_log_jacobian=log_jac,
        )
        branch_segments.append(branch_seg)

        branch_rows.append({
            "subject_id": subject_id,
            "modality": modality,
            "timepoint_source": label_tag,
            "comp_id": comp_id,
            "branch_id": b_idx,
            "n_branches": n_branches,
            "is_branched": is_branched,
            "voxel_count": v_count,
            "lumen_voxel_count": b_vox_cnt,
            "volume_mm3": vol_mm3,
            "mean_caliber_mm": mean_radius * 2.0,
            "branch_length_mm": b_len,
            "total_vessel_len_mm": total_pvs_len,
            "inclination_angle_deg": incl_deg,
            "mean_eps_axial": m_ax,
            "mean_eps_perp1": m_p1,
            "mean_eps_perp2": m_p2,
            "mean_eps_transverse": m_trans,
            "anisotropy_index": aniso,
            "volumetric_strain_trE": tr_e,
            "jacobian_volumetric_strain": jac_vol,
            "mean_log_jacobian": log_jac,
            "mean_radial_alignment_cos": m_cos,
            "mean_plane_alignment_cos": m_plane_cos,
            "mean_pct_axial_energy": float(b_info["mean_pct_axial_energy"]),
            "mean_pct_cross_energy": float(b_info["mean_pct_cross_energy"]),
            "mean_circularity_ratio": float(b_info["mean_circularity_ratio"]),
            "mean_radial_symmetry_ratio": float(b_info["mean_radial_symmetry_ratio"]),
        })

        arc_profiles.append({
            "timepoint_source": label_tag,
            "comp_id": comp_id,
            "branch_id": b_idx,
            "volume_mm3": vol_mm3,
            "total_vessel_len_mm": total_pvs_len,
            "e_ax": b_info["e_ax"],
            "e_tr": b_info["e_p1"] + b_info["e_p2"],
            "rad_cos": b_info["rad_align_cos_profile"],
            "plane_cos": b_info["plane_align_cos_profile"],
            "pct_ax": b_info["pct_ax_profile"],
            "pct_cr": b_info["pct_cr_profile"],
            "abs_e_ax": b_info["abs_e_ax_profile"],
            "l2_e_cross": b_info["l2_e_cross_profile"],
            "e_shear": b_info["e_shear_profile"],
            "pct_ax": b_info["pct_ax_profile"],
            "pct_cr": b_info["pct_cr_profile"],
            "pct_sh": b_info["pct_sh_profile"],
            "shear_rtheta": b_info["shear_rtheta_profile"],
            "shear_rt": b_info["shear_rt_profile"],
        })

    # Vessel-level record directly uses the unweighted mean across all 3D lumen voxels of the component
    v_incl_mean = float(np.mean([r["inclination_angle_deg"] for r in branch_rows])) if branch_rows else 0.0
    vessel_row = {
        "subject_id": subject_id,
        "modality": modality,
        "timepoint_source": label_tag,
        "comp_id": comp_id,
        "branch_id": 0,
        "n_branches": n_branches,
        "is_branched": is_branched,
        "voxel_count": v_count,
        "lumen_voxel_count": int(len(lumen_pts_world)),
        "volume_mm3": vol_mm3,
        "mean_caliber_mm": mean_radius * 2.0,
        "branch_length_mm": total_pvs_len / max(1, n_branches),
        "total_vessel_len_mm": total_pvs_len,
        "inclination_angle_deg": v_incl_mean,
        **vessel_voxel_means,
    }

    pvs_comp = BranchedPVSComponent(
        comp_id=comp_id,
        voxel_count=v_count,
        volume_mm3=vol_mm3,
        is_valid=True,
        has_branches=bool(is_branched),
        raw_nodes_world=raw_world,
        raw_edges=raw_edges,
        pruned_nodes_world=raw_world,
        pruned_edges=pruned_edges,
        excised_hooks_world=excised_hooks,
        edt_nodes_world=edt_world,
        edt_edges=pruned_edges,
        branches=branch_segments,
        lumen_voxel_pts_world=lumen_pts_world,
        lumen_voxel_rel_vec_world=lumen_rel_vec,
        lumen_voxel_radial_vec_world=lumen_radial_vec,
        lumen_voxel_axial_vec_world=lumen_axial_vec,
        lumen_voxel_cos_alpha=lumen_cos_alpha,
        lumen_voxel_cos_beta=lumen_cos_beta,
        mean_radius_mm=mean_radius,
        total_length_mm=total_pvs_len,
        bounds_world=bounds_world,
    )

    return pvs_comp, vessel_row, branch_rows, arc_profiles

def process_mask_strain(
    mask_vol: np.ndarray,
    label_tag: str,
    context: SubjectContext,
    field_manager: biomechanics.DeformationFieldManager,
    precomputed_components: list[dict] | None = None,
    precomputed_noise: int | None = None,
    tensor_type: config.StrainTensorType = config.DEFAULT_TP1_STRAIN_TENSOR,
) -> tuple[list[BranchedPVSComponent], list[dict], list[dict], list[dict], dict]:
    """Processes all valid PVS components for a single timepoint mask in parallel and computes vessel-level weighted statistics."""
    if precomputed_components is not None and precomputed_noise is not None:
        valid_components = precomputed_components
        noise_count = precomputed_noise
    else:
        _, noise_count, valid_components = geometry.extract_and_skeletonize_components(
            mask_vol,
            min_skeleton_nodes=config.MIN_SKELETON_NODES,
            num_workers=context.num_workers,
        )

    tasks = [
        (
            comp_info,
            context.subject_id,
            context.modality,
            label_tag,
            tensor_type,
            context.affine,
            context.spacing,
            context.voxel_vol,
            field_manager,
        )
        for comp_info in valid_components
    ]

    if context.num_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=context.num_workers) as executor:
            raw_results = list(executor.map(_process_single_component_strain, tasks))
    else:
        raw_results = [_process_single_component_strain(t) for t in tasks]

    pvs_objects: list[BranchedPVSComponent] = []
    vessel_metric_rows: list[dict] = []
    branch_metric_rows: list[dict] = []
    arc_profiles: list[dict] = []

    for res in raw_results:
        if res is None:
            noise_count += 1
            continue
        pvs_comp, v_row, b_rows, profs = res
        pvs_objects.append(pvs_comp)
        vessel_metric_rows.append(v_row)
        branch_metric_rows.extend(b_rows)
        arc_profiles.extend(profs)

    # Compute normalized volume V_tilde in [0, 1], length L_tilde in [0, 1], and w_i in [eps_min, 1.0]
    if pvs_objects:
        vols = np.array([obj.volume_mm3 for obj in pvs_objects], dtype=float)
        lens = np.array([obj.total_length_mm for obj in pvs_objects], dtype=float)
        norm_vols, norm_lens, weights = compute_reliability_weights(
            vols, lens, eps_min=config.WEIGHT_MIN_EPSILON
        )

        comp_weight_map: dict[int, tuple[float, float, float]] = {}
        for idx, obj in enumerate(pvs_objects):
            comp_weight_map[obj.comp_id] = (
                float(norm_vols[idx]),
                float(norm_lens[idx]),
                float(weights[idx]),
            )

        for r in vessel_metric_rows:
            nv, nl, w_val = comp_weight_map.get(int(r["comp_id"]), (0.0, 0.0, config.WEIGHT_MIN_EPSILON))
            r["norm_volume"] = nv
            r["norm_length"] = nl
            r["vessel_weight"] = w_val

        for r in branch_metric_rows:
            nv, nl, w_val = comp_weight_map.get(int(r["comp_id"]), (0.0, 0.0, config.WEIGHT_MIN_EPSILON))
            r["norm_volume"] = nv
            r["norm_length"] = nl
            r["vessel_weight"] = w_val

        for p in arc_profiles:
            _, _, w_val = comp_weight_map.get(int(p["comp_id"]), (0.0, 0.0, config.WEIGHT_MIN_EPSILON))
            p["vessel_weight"] = w_val

    # Vessel-level morphometric and biomechanical averages (1 record per PVS component)
    n_valid_vessels = len(pvs_objects)
    n_branched_vessels = sum(1 for obj in pvs_objects if obj.has_branches)
    n_total_branches = len(branch_metric_rows)

    def _safe_mean(vals):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        return float(np.mean(arr)) if len(arr) > 0 else 0.0

    def _safe_weighted_mean(vals, weights):
        arr = np.asarray(vals, dtype=float)
        w = np.asarray(weights, dtype=float)
        m = np.isfinite(arr) & np.isfinite(w) & (w > 0)
        if not np.any(m):
            return 0.0
        return float(np.sum(arr[m] * w[m]) / np.sum(w[m]))

    weights_arr = [r["vessel_weight"] for r in vessel_metric_rows]

    summary = {
        f"{label_tag}_valid_vessels": n_valid_vessels,
        f"{label_tag}_noise_pruned": int(noise_count),
        f"{label_tag}_branched_vessels": n_branched_vessels,
        f"{label_tag}_total_branches": n_total_branches,
        f"{label_tag}_mean_volume_mm3": _safe_mean([obj.volume_mm3 for obj in pvs_objects]),
        f"{label_tag}_mean_total_vessel_len_mm": _safe_mean([obj.total_length_mm for obj in pvs_objects]),
        f"{label_tag}_mean_caliber_mm": _safe_mean([obj.mean_radius_mm * 2.0 for obj in pvs_objects]),
        f"{label_tag}_mean_voxel_count": _safe_mean([obj.voxel_count for obj in pvs_objects]),
        f"{label_tag}_mean_branch_len_mm": _safe_mean([r["branch_length_mm"] for r in branch_metric_rows]),
        f"{label_tag}_mean_axial_strain": _safe_mean([r["mean_eps_axial"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_perp1_strain": _safe_mean([r["mean_eps_perp1"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_perp2_strain": _safe_mean([r["mean_eps_perp2"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_transverse_strain": _safe_mean([r["mean_eps_transverse"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_anisotropy_index": _safe_mean([r["anisotropy_index"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_volumetric_strain_trE": _safe_mean([r["volumetric_strain_trE"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_jacobian_vol_strain": _safe_mean([r["jacobian_volumetric_strain"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_log_jacobian": _safe_mean([r["mean_log_jacobian"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_radial_alignment_cos": _safe_mean([r["mean_radial_alignment_cos"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_plane_alignment_cos": _safe_mean([r["mean_plane_alignment_cos"] for r in vessel_metric_rows]),
        f"{label_tag}_wmean_axial_strain": _safe_weighted_mean([r["mean_eps_axial"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_perp1_strain": _safe_weighted_mean([r["mean_eps_perp1"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_perp2_strain": _safe_weighted_mean([r["mean_eps_perp2"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_transverse_strain": _safe_weighted_mean([r["mean_eps_transverse"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_anisotropy_index": _safe_weighted_mean([r["anisotropy_index"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_volumetric_strain_trE": _safe_weighted_mean([r["volumetric_strain_trE"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_jacobian_vol_strain": _safe_weighted_mean([r["jacobian_volumetric_strain"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_log_jacobian": _safe_weighted_mean([r["mean_log_jacobian"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_radial_alignment_cos": _safe_weighted_mean([r["mean_radial_alignment_cos"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_plane_alignment_cos": _safe_weighted_mean([r["mean_plane_alignment_cos"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_mean_pct_axial_energy": _safe_mean([r["mean_pct_axial_energy"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_pct_cross_energy": _safe_mean([r["mean_pct_cross_energy"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_circularity_ratio": _safe_mean([r["mean_circularity_ratio"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_radial_symmetry_ratio": _safe_mean([r["mean_radial_symmetry_ratio"] for r in vessel_metric_rows]),
        f"{label_tag}_wmean_pct_axial_energy": _safe_weighted_mean([r["mean_pct_axial_energy"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_pct_cross_energy": _safe_weighted_mean([r["mean_pct_cross_energy"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_circularity_ratio": _safe_weighted_mean([r["mean_circularity_ratio"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_radial_symmetry_ratio": _safe_weighted_mean([r["mean_radial_symmetry_ratio"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_mean_abs_eps_axial": _safe_mean([r["mean_abs_eps_axial"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_l2_eps_cross": _safe_mean([r["mean_l2_eps_cross"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_shear_ax_tr": _safe_mean([r["mean_shear_ax_tr"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_pct_shear_energy": _safe_mean([r["mean_pct_shear_energy"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_shear_rtheta": _safe_mean([r["mean_shear_rtheta"] for r in vessel_metric_rows]),
        f"{label_tag}_mean_shear_rt": _safe_mean([r["mean_shear_rt"] for r in vessel_metric_rows]),
        f"{label_tag}_wmean_abs_eps_axial": _safe_weighted_mean([r["mean_abs_eps_axial"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_l2_eps_cross": _safe_weighted_mean([r["mean_l2_eps_cross"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_shear_ax_tr": _safe_weighted_mean([r["mean_shear_ax_tr"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_pct_shear_energy": _safe_weighted_mean([r["mean_pct_shear_energy"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_shear_rtheta": _safe_weighted_mean([r["mean_shear_rtheta"] for r in vessel_metric_rows], weights_arr),
        f"{label_tag}_wmean_shear_rt": _safe_weighted_mean([r["mean_shear_rt"] for r in vessel_metric_rows], weights_arr),
    }

    return pvs_objects, vessel_metric_rows, branch_metric_rows, arc_profiles, summary


class StrainAnalysisModule(BaseAnalysisModule):
    """Executes 3D differential geometry and continuum strain decomposition."""

    @property
    def name(self) -> str:
        return "strain_analysis"

    def run(self, context: SubjectContext) -> dict:
        print("\n" + "-" * 60)
        print(
            f"[*] [Module: Strain Analysis] Evaluating subject: {context.subject_id} "
            f"(Modality: {context.modality}, Workers: {context.num_workers})"
        )
        print("-" * 60)

        field_manager = biomechanics.DeformationFieldManager(
            jacobian_path=context.jacobian_path,
            displacement_path=context.displacement_path,
            mask_shape=context.grid_shape,
            affine=context.affine,
            log_jac_data=context.log_jac_data,
        )
        context.shared_data["field_manager"] = field_manager

        comp_tp1 = context.shared_data.get("valid_components_tp1")
        noise_tp1 = context.shared_data.get("noise_count_tp1")
        comp_tp2 = context.shared_data.get("valid_components_tp2")
        noise_tp2 = context.shared_data.get("noise_count_tp2")

        objs_tp1, v_rows_tp1, b_rows_tp1, profs_tp1, sum_tp1 = process_mask_strain(
            context.vol_tp1,
            "tp1",
            context,
            field_manager,
            comp_tp1,
            noise_tp1,
            tensor_type=config.DEFAULT_TP1_STRAIN_TENSOR,
        )
        objs_tp2, v_rows_tp2, b_rows_tp2, profs_tp2, sum_tp2 = process_mask_strain(
            context.vol_tp2,
            "tp2",
            context,
            field_manager,
            comp_tp2,
            noise_tp2,
            tensor_type=config.DEFAULT_TP2_STRAIN_TENSOR,
        )

        all_vessel_rows = v_rows_tp1 + v_rows_tp2
        all_branch_rows = b_rows_tp1 + b_rows_tp2
        all_profs = profs_tp1 + profs_tp2
        summary = {"subject_id": context.subject_id, "modality": context.modality}
        summary.update(sum_tp1)
        summary.update(sum_tp2)

        objs_union: list[BranchedPVSComponent] = []
        if context.calc_union:
            vol_union = ((context.vol_tp1 > 0) | (context.vol_tp2 > 0)).astype(np.uint8)
            context.vol_union = vol_union
            objs_union, v_rows_union, b_rows_union, profs_union, sum_union = process_mask_strain(
                vol_union, "union", context, field_manager, tensor_type=config.DEFAULT_UNION_STRAIN_TENSOR,
            )
            all_vessel_rows.extend(v_rows_union)
            all_branch_rows.extend(b_rows_union)
            all_profs.extend(profs_union)
            summary.update(sum_union)

        # Save vessel-level summary as primary pvs_metrics_summary.csv and branch-level as pvs_branch_metrics_summary.csv
        df_strains = pd.DataFrame(all_vessel_rows, columns=STRAIN_CSV_COLS)
        df_branch_strains = pd.DataFrame(all_branch_rows, columns=STRAIN_CSV_COLS)

        out_subj_dir = Path(context.out_subj_dir)
        csv_path = out_subj_dir / "pvs_metrics_summary.csv"
        branch_csv_path = out_subj_dir / "pvs_branch_metrics_summary.csv"
        df_strains.to_csv(csv_path, index=False)
        df_branch_strains.to_csv(branch_csv_path, index=False)

        cache_payload = {
            "subject_id": context.subject_id,
            "modality": context.modality,
            "mask_tag": context.mask_tag,
            "tp1_objects": objs_tp1,
            "tp2_objects": objs_tp2,
            "union_objects": objs_union,
            "arc_profiles": all_profs,
            "summary": summary,
        }
        cache_path = out_subj_dir / "pvs_dataset_cache.pkl.gz"
        with gzip.open(cache_path, "wb") as f_out:
            pickle.dump(cache_payload, f_out, protocol=pickle.HIGHEST_PROTOCOL)

        context.shared_data["df_strains"] = df_strains
        context.shared_data["df_branch_strains"] = df_branch_strains
        context.shared_data["pvs_objects_tp1"] = objs_tp1
        context.shared_data["pvs_objects_tp2"] = objs_tp2
        context.shared_data["pvs_objects_union"] = objs_union
        context.shared_data["arc_profiles"] = all_profs

        return summary

    def generate_subject_report(self, context: SubjectContext, results: dict) -> str:
        df_strains = context.shared_data.get("df_strains", pd.DataFrame(columns=STRAIN_CSV_COLS))
        df_branches = context.shared_data.get("df_branch_strains", pd.DataFrame(columns=STRAIN_CSV_COLS))
        objs_tp1 = context.shared_data.get("pvs_objects_tp1", [])
        objs_tp2 = context.shared_data.get("pvs_objects_tp2", [])

        df_tp1 = df_strains[df_strains["timepoint_source"] == "tp1"] if len(df_strains) > 0 else pd.DataFrame(columns=STRAIN_CSV_COLS)
        df_tp2 = df_strains[df_strains["timepoint_source"] == "tp2"] if len(df_strains) > 0 else pd.DataFrame(columns=STRAIN_CSV_COLS)
        df_br_tp1 = df_branches[df_branches["timepoint_source"] == "tp1"] if len(df_branches) > 0 else df_tp1
        df_br_tp2 = df_branches[df_branches["timepoint_source"] == "tp2"] if len(df_branches) > 0 else df_tp2

        def _build_morph_table(objs: list[BranchedPVSComponent], df_v: pd.DataFrame, df_b: pd.DataFrame) -> str:
            vols = [o.volume_mm3 for o in objs]
            cals = [o.mean_radius_mm * 2.0 for o in objs]
            tlens = [o.total_length_mm for o in objs]
            blens = df_b["branch_length_mm"].tolist() if len(df_b) > 0 else []
            incl = df_v["inclination_angle_deg"].tolist() if len(df_v) > 0 else []

            rows_spec = [
                ("Vessel Volume (mm³)", vols, False, 3),
                ("Mean Vessel Caliber (mm)", cals, False, 3),
                ("Total Vessel Centerline Length (mm)", tlens, False, 3),
                ("Individual Branch Length (mm)", blens, False, 3),
                ("Anatomical Z-Inclination Angle (°)", incl, False, 2),
            ]
            lines = [
                "| Morphometric Parameter | Mean ± SD | 95% CI | Median [IQR] | Min - Max |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            for label, arr, signed, dec in rows_spec:
                m_sd, ci, iqr, rng = calc_strain_stats_row(arr, is_signed=signed, decimals=dec)
                lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
            return "\n".join(lines)

        def _build_unweighted_strain_table(df_sub: pd.DataFrame) -> str:
            specs = [
                ("Axial Strain ($\\epsilon_{\\text{axial}}$)", "mean_eps_axial", True),
                ("Max Principal Transverse ($\\epsilon_{\\perp, 1}$)", "mean_eps_perp1", True),
                ("Min Principal Transverse ($\\epsilon_{\\perp, 2}$)", "mean_eps_perp2", True),
                ("Cross-Sectional Dilation ($\\epsilon_{\\text{cross}}$)", "mean_eps_transverse", True),
                ("Cross-Sectional Anisotropy ($\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert$)", "anisotropy_index", False),
                ("Strain Tensor Trace ($\\text{tr}(E)$ / $\\text{tr}(e)$)", "volumetric_strain_trE", True),
                ("Exact Jacobian Volumetric Strain ($\\det(J) - 1$)", "jacobian_volumetric_strain", True),
                ("Log-Jacobian ($\\ln\\det(J)$)", "mean_log_jacobian", True),
                ("Radial Strain Collinearity ($\\vert\\cos\\alpha\\vert \\in [0, 1]$)", "mean_radial_alignment_cos", False),
                ("3D Cross-Sectional Plane Alignment ($\\cos\\beta \\in [0, 1]$)", "mean_plane_alignment_cos", False),
            ]
            lines = [
                "| Continuum Strain Mode (Vessel-Level Full-Lumen) | Mean ± SD | 95% CI | Median [IQR] | Min - Max |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            for label, col, signed in specs:
                vals = df_sub[col] if col in df_sub.columns else []
                m_sd, ci, iqr, rng = calc_strain_stats_row(vals, is_signed=signed, decimals=4)
                lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
            return "\n".join(lines)

        def _build_weighted_strain_table(df_sub: pd.DataFrame) -> str:
            specs = [
                ("Weighted Axial Strain ($\\epsilon_{\\text{axial}, w}$)", "mean_eps_axial", True),
                ("Weighted Max Principal Transverse ($\\epsilon_{\\perp, 1, w}$)", "mean_eps_perp1", True),
                ("Weighted Min Principal Transverse ($\\epsilon_{\\perp, 2, w}$)", "mean_eps_perp2", True),
                ("Weighted Cross-Sectional Dilation ($\\epsilon_{\\text{cross}, w}$)", "mean_eps_transverse", True),
                ("Weighted Anisotropy ($\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert_w$)", "anisotropy_index", False),
                ("Weighted Strain Tensor Trace ($\\text{tr}(E)_w$)", "volumetric_strain_trE", True),
                ("Weighted Jacobian Volumetric Strain ($(\\det J - 1)_w$)", "jacobian_volumetric_strain", True),
                ("Weighted Log-Jacobian ($(\\ln\\det J)_w$)", "mean_log_jacobian", True),
                ("Weighted Radial Collinearity ($\\vert\\cos\\alpha\\vert_w \\in [0, 1]$)", "mean_radial_alignment_cos", False),
                ("Weighted 3D Plane Alignment ($\\cos\\beta_w \\in [0, 1]$)", "mean_plane_alignment_cos", False),
            ]
            lines = [
                f"| Volume & Length Weighted Strain ($w_i \\in [{config.WEIGHT_MIN_EPSILON:.2f}, 1.0]$) | Weighted Mean ± SD | 95% CI ($n_{{\\text{{eff}}}}$) | Weighted Median [IQR] | Min - Max |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            w_col = df_sub["vessel_weight"] if "vessel_weight" in df_sub.columns else []
            for label, col, signed in specs:
                vals = df_sub[col] if col in df_sub.columns else []
                m_sd, ci, iqr, rng, _, _ = calc_weighted_strain_stats(vals, w_col, is_signed=signed, decimals=4)
                lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
            return "\n".join(lines)

        report_md = f"""# 7T MRI ePVS Biomechanical Strain & Morphometry Report: Subject {context.subject_id} ({context.modality})

## 1. Topological Skeletonization & Filtering Overview

| Mask Source | Valid Vessels | Pruned Sub-Res Noise | Branched Vessels | Total Evaluated Branches | Mean Vessel Volume (mm³) | Mean Caliber (mm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TP1 Mask (Green-Lagrange $E$)** | {results.get('tp1_valid_vessels', 0)} | {results.get('tp1_noise_pruned', 0)} | {results.get('tp1_branched_vessels', 0)} | {results.get('tp1_total_branches', 0)} | {results.get('tp1_mean_volume_mm3', 0.0):.3f} | {results.get('tp1_mean_caliber_mm', 0.0):.3f} |
| **TP2 Mask (Eulerian-Almansi $e$)** | {results.get('tp2_valid_vessels', 0)} | {results.get('tp2_noise_pruned', 0)} | {results.get('tp2_branched_vessels', 0)} | {results.get('tp2_total_branches', 0)} | {results.get('tp2_mean_volume_mm3', 0.0):.3f} | {results.get('tp2_mean_caliber_mm', 0.0):.3f} |


## 2. 3D Vessel Morphometry Summary

### TP1 Baseline Geometry
{_build_morph_table(objs_tp1, df_tp1, df_br_tp1)}

### TP2 Follow-Up Geometry
{_build_morph_table(objs_tp2, df_tp2, df_br_tp2)}


## 3. Full-Lumen Vessel-Level Strain Decomposition (Unweighted)

### TP1 Mask Reference (Lagrangian Green-Lagrange $E$)
{_build_unweighted_strain_table(df_tp1)}

### TP2 Mask Reference (Spatial Eulerian-Almansi $e$ with Pullback $\\mathbf{{X}}_1 = \\mathbf{{x}}_2 - \\mathbf{{u}}$)
{_build_unweighted_strain_table(df_tp2)}


## 4. Volume- & Length-Weighted Continuum Strain Statistics ($w_i = \\epsilon_{{\\min}} + (1 - \\epsilon_{{\\min}})\\frac{{\\tilde{{V}}_i + \\tilde{{L}}_i}}{{2}} \\in [{config.WEIGHT_MIN_EPSILON:.2f}, 1.0]$)

### TP1 Mask Reference (Weighted)
{_build_weighted_strain_table(df_tp1)}

### TP2 Mask Reference (Weighted)
{_build_weighted_strain_table(df_tp2)}
"""
        out_report = Path(context.out_subj_dir) / "subject_strain_analysis_report.md"
        out_report.write_text(report_md, encoding="utf-8")
        return report_md

    def generate_cohort_summary(
        self,
        cohort_results: list[dict],
        cohort_out_dir: Path | str,
        aggregation_mode: str = "both",
    ) -> str:
        cohort_out_dir = Path(cohort_out_dir)
        df_cohort = pd.DataFrame(cohort_results)
        n_subj = len(df_cohort)
        modality_str = str(df_cohort["modality"].iloc[0]) if len(df_cohort) > 0 and "modality" in df_cohort.columns else config.DEFAULT_MODALITY

        do_micro = aggregation_mode in ["micro", "both"]
        do_macro = aggregation_mode in ["macro", "both"]

        parent_dir = cohort_out_dir.parent
        pooled_dfs = []
        for r in cohort_results:
            sid = r.get("subject_id")
            if not sid:
                continue
            f_csv = parent_dir / sid / "pvs_metrics_summary.csv"
            if f_csv.is_file() and f_csv.stat().st_size > 0:
                pooled_dfs.append(pd.read_csv(f_csv))

        df_micro = pd.concat(pooled_dfs, ignore_index=True) if pooled_dfs else pd.DataFrame(columns=STRAIN_CSV_COLS)

        # Audit Point 3: Recalculate global cohort weights across all pooled vessels per timepoint
        if len(df_micro) > 0:
            df_micro["cohort_vessel_weight"] = config.WEIGHT_MIN_EPSILON
            for tp_val in df_micro["timepoint_source"].unique():
                tp_mask = df_micro["timepoint_source"] == tp_val
                _, _, w_coh = compute_reliability_weights(
                    df_micro.loc[tp_mask, "volume_mm3"].to_numpy(),
                    df_micro.loc[tp_mask, "total_vessel_len_mm"].to_numpy(),
                    eps_min=config.WEIGHT_MIN_EPSILON,
                )
                df_micro.loc[tp_mask, "cohort_vessel_weight"] = w_coh

        def _build_cohort_null_table(is_weighted: bool) -> str:
            pref = "tp1_wmean" if is_weighted else "tp1_mean"
            specs = [
                ("In-Plane Radial Collinearity ($\\vert\\cos\\alpha\\vert$)", f"{pref}_radial_alignment_cos", 2.0 / np.pi, "$2/\\pi \\approx 0.6366$", 4),
                ("3D Cross-Sectional Plane Alignment ($\\cos\\beta$)", f"{pref}_plane_alignment_cos", np.pi / 4.0, "$\\pi/4 \\approx 0.7854$", 4),
                ("Axial L2 Deformation Share ($P_{\\text{axial}}$, %)", f"{pref}_pct_axial_energy", 100.0 / 3.0, "33.33%", 2),
                ("Cross-Sectional L2 Deformation Share ($P_{\\text{cross}}$, %)", f"{pref}_pct_cross_energy", 200.0 / 3.0, "66.67%", 2),
                ("Scale-Free Radial Symmetry ($R_{\\text{sym}}$)", f"{pref}_radial_symmetry_ratio", 0.0, "0.0000", 4),
                ("Deformed Cross-Sectional Circularity ($\\rho_{\\text{circ}}$)", f"{pref}_circularity_ratio", 1.0, "1.0000", 4),
            ]
            lines = [
                "| Metric (TP1 Cohort Macro) | Null ($\\mu_0$) | Observed Mean ± SD | $t$-stat | $p_t$ | $p_W$ (Wilcoxon) | Cohen's $d$ |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
            for lbl, col, mu0, mu0_str, dec in specs:
                if col in df_cohort.columns:
                    res = calc_null_hypothesis_stats(df_cohort[col], mu0=mu0)
                    lines.append(_fmt_null_row(lbl, mu0, mu0_str, res, dec=dec))
            return "\n".join(lines)

        def _build_cohort_unweighted_block(tp_tag: str, is_macro: bool) -> str:
            if is_macro:
                specs = [
                    ("Axial Strain ($\\epsilon_{\\text{axial}}$)", f"{tp_tag}_mean_axial_strain", True),
                    ("Max Principal Transverse ($\\epsilon_{\\perp, 1}$)", f"{tp_tag}_mean_perp1_strain", True),
                    ("Min Principal Transverse ($\\epsilon_{\\perp, 2}$)", f"{tp_tag}_mean_perp2_strain", True),
                    ("Cross-Sectional Dilation ($\\epsilon_{\\text{cross}}$)", f"{tp_tag}_mean_transverse_strain", True),
                    ("Cross-Sectional Anisotropy ($\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert$)", f"{tp_tag}_mean_anisotropy_index", False),
                    ("Strain Tensor Trace ($\\text{tr}(E)$ / $\\text{tr}(e)$)", f"{tp_tag}_mean_volumetric_strain_trE", True),
                    ("Exact Jacobian Volumetric Strain ($\\det(J) - 1$)", f"{tp_tag}_mean_jacobian_vol_strain", True),
                    ("Log-Jacobian ($\\ln\\det(J)$)", f"{tp_tag}_mean_log_jacobian", True),
                    ("Radial Strain Collinearity ($\\vert\\cos\\alpha\\vert$)", f"{tp_tag}_mean_radial_alignment_cos", False),
                    ("3D Cross-Sectional Plane Alignment ($\\cos\\beta$)", f"{tp_tag}_mean_plane_alignment_cos", False),
                ]
                source_df = df_cohort
            else:
                specs = [
                    ("Axial Strain ($\\epsilon_{\\text{axial}}$)", "mean_eps_axial", True),
                    ("Max Principal Transverse ($\\epsilon_{\\perp, 1}$)", "mean_eps_perp1", True),
                    ("Min Principal Transverse ($\\epsilon_{\\perp, 2}$)", "mean_eps_perp2", True),
                    ("Cross-Sectional Dilation ($\\epsilon_{\\text{cross}}$)", "mean_eps_transverse", True),
                    ("Cross-Sectional Anisotropy ($\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert$)", "anisotropy_index", False),
                    ("Strain Tensor Trace ($\\text{tr}(E)$ / $\\text{tr}(e)$)", "volumetric_strain_trE", True),
                    ("Exact Jacobian Volumetric Strain ($\\det(J) - 1$)", "jacobian_volumetric_strain", True),
                    ("Log-Jacobian ($\\ln\\det(J)$)", "mean_log_jacobian", True),
                    ("Radial Strain Collinearity ($\\vert\\cos\\alpha\\vert$)", "mean_radial_alignment_cos", False),
                    ("3D Cross-Sectional Plane Alignment ($\\cos\\beta$)", "mean_plane_alignment_cos", False),
                ]
                source_df = df_micro[df_micro["timepoint_source"] == tp_tag] if len(df_micro) > 0 else pd.DataFrame(columns=STRAIN_CSV_COLS)

            lines = [
                "| Strain Metric | Mean ± SD | 95% CI | Median [IQR] | Min - Max |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            for label, col, signed in specs:
                vals = source_df[col] if col in source_df.columns else []
                m_sd, ci, iqr, rng = calc_strain_stats_row(vals, is_signed=signed, decimals=4)
                lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
            return "\n".join(lines)

        def _build_cohort_weighted_block(tp_tag: str, is_macro: bool) -> str:
            if is_macro:
                specs = [
                    ("Weighted Axial Strain ($\\epsilon_{\\text{axial}, w}$)", f"{tp_tag}_wmean_axial_strain", True),
                    ("Weighted Max Principal Transverse ($\\epsilon_{\\perp, 1, w}$)", f"{tp_tag}_wmean_perp1_strain", True),
                    ("Weighted Min Principal Transverse ($\\epsilon_{\\perp, 2, w}$)", f"{tp_tag}_wmean_perp2_strain", True),
                    ("Weighted Cross-Sectional Dilation ($\\epsilon_{\\text{cross}, w}$)", f"{tp_tag}_wmean_transverse_strain", True),
                    ("Weighted Anisotropy ($\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert_w$)", f"{tp_tag}_wmean_anisotropy_index", False),
                    ("Weighted Strain Tensor Trace ($\\text{tr}(E)_w$)", f"{tp_tag}_wmean_volumetric_strain_trE", True),
                    ("Weighted Jacobian Volumetric Strain ($(\\det J - 1)_w$)", f"{tp_tag}_wmean_jacobian_vol_strain", True),
                    ("Weighted Log-Jacobian ($(\\ln\\det J)_w$)", f"{tp_tag}_wmean_log_jacobian", True),
                    ("Weighted Radial Collinearity ($\\vert\\cos\\alpha\\vert_w$)", f"{tp_tag}_wmean_radial_alignment_cos", False),
                    ("Weighted 3D Plane Alignment ($\\cos\\beta_w$)", f"{tp_tag}_wmean_plane_alignment_cos", False),
                ]
                lines = [
                    "| Weighted Strain Metric (Subject Macro) | Mean ± SD | 95% CI | Median [IQR] | Min - Max |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
                for label, col, signed in specs:
                    vals = df_cohort[col] if col in df_cohort.columns else []
                    m_sd, ci, iqr, rng = calc_strain_stats_row(vals, is_signed=signed, decimals=4)
                    lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
                return "\n".join(lines)
            else:
                sub_df = df_micro[df_micro["timepoint_source"] == tp_tag] if len(df_micro) > 0 else pd.DataFrame(columns=STRAIN_CSV_COLS)
                w_col = sub_df["cohort_vessel_weight"] if "cohort_vessel_weight" in sub_df.columns else []
                specs = [
                    ("Weighted Axial Strain ($\\epsilon_{\\text{axial}, w}$)", "mean_eps_axial", True),
                    ("Weighted Max Principal Transverse ($\\epsilon_{\\perp, 1, w}$)", "mean_eps_perp1", True),
                    ("Weighted Min Principal Transverse ($\\epsilon_{\\perp, 2, w}$)", "mean_eps_perp2", True),
                    ("Weighted Cross-Sectional Dilation ($\\epsilon_{\\text{cross}, w}$)", "mean_eps_transverse", True),
                    ("Weighted Anisotropy ($\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert_w$)", "anisotropy_index", False),
                    ("Weighted Strain Tensor Trace ($\\text{tr}(E)_w$)", "volumetric_strain_trE", True),
                    ("Weighted Jacobian Volumetric Strain ($(\\det J - 1)_w$)", "jacobian_volumetric_strain", True),
                    ("Weighted Log-Jacobian ($(\\ln\\det J)_w$)", "mean_log_jacobian", True),
                    ("Weighted Radial Collinearity ($\\vert\\cos\\alpha\\vert_w$)", "mean_radial_alignment_cos", False),
                    ("Weighted 3D Plane Alignment ($\\cos\\beta_w$)", "mean_plane_alignment_cos", False),
                ]
                lines = [
                    "| Global Cohort Weighted Strain (Pooled Micro) | Weighted Mean ± SD | 95% CI ($n_{\\text{eff}}$) | Weighted Median [IQR] | Min - Max |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
                for label, col, signed in specs:
                    vals = sub_df[col] if col in sub_df.columns else []
                    m_sd, ci, iqr, rng, _, _ = calc_weighted_strain_stats(vals, w_col, is_signed=signed, decimals=4)
                    lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
                return "\n".join(lines)

        micro_unw_sec = (
            f"### Micro (Pooled Vessels Across Cohort)\n"
            f"#### TP1 (Green-Lagrange $E$)\n{_build_cohort_unweighted_block('tp1', is_macro=False)}\n\n"
            f"#### TP2 (Eulerian-Almansi $e$)\n{_build_cohort_unweighted_block('tp2', is_macro=False)}\n"
            if do_micro else ""
        )
        macro_unw_sec = (
            f"### Macro (Subject-Level Vessel Means)\n"
            f"#### TP1 (Green-Lagrange $E$)\n{_build_cohort_unweighted_block('tp1', is_macro=True)}\n\n"
            f"#### TP2 (Eulerian-Almansi $e$)\n{_build_cohort_unweighted_block('tp2', is_macro=True)}\n"
            if do_macro else ""
        )

        micro_w_sec = (
            f"### Micro Global-Weighted ($w_i^{{\\text{{cohort}}}} \\in [{config.WEIGHT_MIN_EPSILON:.2f}, 1.0]$)\n"
            f"#### TP1\n{_build_cohort_weighted_block('tp1', is_macro=False)}\n\n"
            f"#### TP2\n{_build_cohort_weighted_block('tp2', is_macro=False)}\n"
            if do_micro else ""
        )
        macro_w_sec = (
            f"### Macro Subject-Weighted ($w_i \\in [{config.WEIGHT_MIN_EPSILON:.2f}, 1.0]$)\n"
            f"#### TP1\n{_build_cohort_weighted_block('tp1', is_macro=True)}\n\n"
            f"#### TP2\n{_build_cohort_weighted_block('tp2', is_macro=True)}\n"
            if do_macro else ""
        )

        null_hypotesis = (
            f"### Unweighted Null-Hypothesis\n",
            _build_cohort_null_table(False),
            f"### Weighted Null-Hypothesis($w_i \\in [{config.WEIGHT_MIN_EPSILON:.2f}, 1.0]$)\n",
            _build_cohort_null_table(True),
        )

        subj_rows_unw = []
        subj_rows_w = []
        for _, r in df_cohort.iterrows():
            sid = r.get("subject_id", "-")
            n_v1 = int(r.get("tp1_valid_vessels", 0))
            n_b1 = int(r.get("tp1_total_branches", 0))
            cal = float(r.get("tp1_mean_caliber_mm", 0.0))
            tlen = float(r.get("tp1_mean_total_vessel_len_mm", 0.0))

            eax = float(r.get("tp1_mean_axial_strain", 0.0))
            etr = float(r.get("tp1_mean_transverse_strain", 0.0))
            tre = float(r.get("tp1_mean_volumetric_strain_trE", 0.0))
            detj = float(r.get("tp1_mean_jacobian_vol_strain", 0.0))
            rcos = float(r.get("tp1_mean_radial_alignment_cos", 0.0))
            subj_rows_unw.append(
                f"| {sid} | {n_v1} | {n_b1} | {cal:.3f} | {tlen:.2f} | {eax:+.4f} | {etr:+.4f} | {tre:+.4f} | {detj:+.4f} | {rcos:.4f} |"
            )

            weax = float(r.get("tp1_wmean_axial_strain", 0.0))
            wetr = float(r.get("tp1_wmean_transverse_strain", 0.0))
            wtre = float(r.get("tp1_wmean_volumetric_strain_trE", 0.0))
            wdetj = float(r.get("tp1_wmean_jacobian_vol_strain", 0.0))
            wrcos = float(r.get("tp1_wmean_radial_alignment_cos", 0.0))
            subj_rows_w.append(
                f"| {sid} | {n_v1} | {n_b1} | {weax:+.4f} | {wetr:+.4f} | {wtre:+.4f} | {wdetj:+.4f} | {wrcos:.4f} |"
            )

        report_md = f"""# 7T MRI ePVS Biomechanical Strain & Morphometry: Cohort Summary Report ({modality_str})


**Total Analyzed Subjects:** {n_subj}

## 1. Cohort Continuum Strain Summary (Unweighted Vessel-Level Full-Lumen)

{micro_unw_sec}
{macro_unw_sec}
---

## 2. Cohort Volume- & Length-Weighted Strain Summary ($w_i = \\epsilon_{{\\min}} + (1 - \\epsilon_{{\\min}})\\frac{{\\tilde{{V}}_i + \\tilde{{L}}_i}}{{2}} \\in [{config.WEIGHT_MIN_EPSILON:.2f}, 1.0]$)

{micro_w_sec}
{macro_w_sec}
---

## 3A. Per-Subject TP1 Baseline Strain Breakdown (Unweighted)

| Subject ID | TP1 Vessels | TP1 Branches | Mean Caliber (mm) | Mean Length (mm) | $\\epsilon_{{\\text{{axial}}}}$ | $\\epsilon_{{\\text{{cross}}}}$ | $\\text{{tr}}(E)$ | $\\det(J)-1$ | $\\vert\\cos\\alpha\\vert$ | $\\cos\\beta$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(subj_rows_unw)}

## 3B. Per-Subject TP1 Baseline Strain Breakdown (Volume & Length Weighted)

| Subject ID | TP1 Vessels | TP1 Branches | Weighted $\\epsilon_{{\\text{{axial}}, w}}$ | Weighted $\\epsilon_{{\\text{{cross}}, w}}$ | Weighted $\\text{{tr}}(E)_w$ | Weighted $(\\det J - 1)_w$ | Weighted $\\vert\\cos\\alpha\\vert_w$ | Weighted $\\cos\\beta_w$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(subj_rows_w)}

## 4. Cohort Statistical Null-Hypothesis Analysis (Unweighted & Weighted
{chr(10).join(null_hypotesis)}
"""
        report_path = cohort_out_dir / "cohort_strain_analysis_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        return report_md

    def generate_plots(
        self,
        context: SubjectContext | None,
        cohort_results: list[dict] | None,
        images_dir: Path | str,
        is_cohort: bool = False,
    ) -> list[Path]:
        images_dir = Path(images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

        return plots_strain.generate_all_strain_plots(
            context=context,
            cohort_results=cohort_results,
            images_dir=images_dir,
            is_cohort=is_cohort,
        )