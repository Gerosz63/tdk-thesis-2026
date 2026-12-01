"""
================================================================================
7T MRI ePVS Modular Pipeline: Longitudinal Volume Turnover Analysis
================================================================================
Performs topological filtering and bipartite matching between TP1 and TP2
masks to quantify 1-to-1 persistence, splits, merges, appearing, and
disappearing perivascular spaces with rigorous event and vessel accounting.
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

import src.config as config
from src.analysis_context import BaseAnalysisModule, SubjectContext
import src.geometry as geometry
import src.plots_turnover as plots_turnover


# Explicit DataFrame column schemas to prevent KeyError/EmptyDataError on 0-row categories (v2 Fix 1.2)
MATCHED_COLS = [
    "match_type", "tp1_ids", "tp2_ids", "n_vessels_tp1", "n_vessels_tp2",
    "tp1_voxels", "tp2_voxels", "delta_voxels", "tp1_vol_mm3", "tp2_vol_mm3",
    "delta_vol_mm3", "pct_vol_change", "overlap_voxels", "dice_similarity", "centroid_shift_mm",
]
UNMATCHED_TP1_COLS = [
    "status", "tp1_id", "voxel_count", "volume_mm3", "centroid_x", "centroid_y", "centroid_z",
]
UNMATCHED_TP2_COLS = [
    "status", "tp2_id", "voxel_count", "volume_mm3", "centroid_x", "centroid_y", "centroid_z",
]


def calc_stats_triple(data: np.ndarray | pd.Series | list, is_delta: bool = False) -> tuple[str, str, str]:
    """Calculates Mean ± SD, Median [Q1 - Q3], and Min - Max strings."""
    arr = np.asarray(data, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return "-", "-", "-"

    fmt = "+.3f" if is_delta else ".3f"
    mean_val = np.mean(arr)
    std_val = np.std(arr)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    min_val, max_val = np.min(arr), np.max(arr)

    mean_sd_str = f"{mean_val:{fmt}} ± {std_val:.3f}"
    iqr_str = f"{q50:{fmt}} [{q25:{fmt}} $-$ {q75:{fmt}}]"
    range_str = f"{min_val:{fmt}} $-$ {max_val:{fmt}}"
    return mean_sd_str, iqr_str, range_str


def calc_mean_sd_median(data: np.ndarray | pd.Series | list, is_delta: bool = False, is_int: bool = False) -> str:
    """Formats values as [MEAN] ± [SD] ([MEDIAN])."""
    arr = np.asarray(data, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return "-"
    m = np.mean(arr)
    s = np.std(arr)
    med = np.median(arr)
    fmt = "+.3f" if is_delta else (".1f" if is_int else ".3f")
    med_fmt = "+.3f" if is_delta else (".0f" if is_int else ".3f")
    return f"{m:{fmt}} ± {s:.3f} ({med:{med_fmt}})"


def aggregate_strains_to_vessel_level(df_strains_tp: pd.DataFrame) -> pd.DataFrame:
    """Returns vessel-level strain records (1 row per comp_id), preserving exact det(J) - 1 and tr(E)."""
    req_cols = [
        "comp_id",
        "mean_eps_axial",
        "mean_eps_transverse",
        "volumetric_strain_trE",
        "jacobian_volumetric_strain",
        "mean_log_jacobian",
    ]
    if len(df_strains_tp) == 0 or "comp_id" not in df_strains_tp.columns:
        return pd.DataFrame(columns=req_cols)

    # Since df_strains is now already aggregated at the vessel level (1 row per comp_id),
    # if comp_ids are unique, return directly; otherwise aggregate weighted by lumen_voxel_count.
    if df_strains_tp["comp_id"].is_unique:
        out_df = df_strains_tp.copy()
        if "jacobian_volumetric_strain" not in out_df.columns:
            out_df["jacobian_volumetric_strain"] = out_df["volumetric_strain_trE"]
        if "mean_log_jacobian" not in out_df.columns:
            out_df["mean_log_jacobian"] = out_df["volumetric_strain_trE"]
        return out_df[req_cols]

    rows = []
    for comp_id, group in df_strains_tp.groupby("comp_id", sort=False):
        w = (
            group["lumen_voxel_count"].to_numpy(dtype=float)
            if "lumen_voxel_count" in group.columns
            else np.ones(len(group))
        )
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            w = np.ones(len(group), dtype=float)
            w_sum = float(len(group))

        e_ax = float(np.sum(group["mean_eps_axial"].to_numpy(dtype=float) * w) / w_sum)
        e_tr = float(np.sum(group["mean_eps_transverse"].to_numpy(dtype=float) * w) / w_sum)
        tr_e = float(np.sum(group["volumetric_strain_trE"].to_numpy(dtype=float) * w) / w_sum)
        jac_v = (
            float(np.sum(group["jacobian_volumetric_strain"].to_numpy(dtype=float) * w) / w_sum)
            if "jacobian_volumetric_strain" in group.columns
            else tr_e
        )
        log_j = (
            float(np.sum(group["mean_log_jacobian"].to_numpy(dtype=float) * w) / w_sum)
            if "mean_log_jacobian" in group.columns
            else tr_e
        )
        rows.append({
            "comp_id": int(comp_id),
            "mean_eps_axial": e_ax,
            "mean_eps_transverse": e_tr,
            "volumetric_strain_trE": tr_e,
            "jacobian_volumetric_strain": jac_v,
            "mean_log_jacobian": log_j,
        })
    return pd.DataFrame(rows)

def warp_labeled_mask_with_syn(
    labeled_1: np.ndarray,
    tp1_mask_path: Path,
    tp2_mask_path: Path,
    displacement_path: Path,
) -> np.ndarray:
    """Warps the integer-labeled TP1 PVS component mask into TP2 space using the SyNOnly

    displacement field (fixed=TP2, moving=TP1) with nearestNeighbor interpolation so all
    unique component IDs (1..N) are preserved in <1 s without label blending.
    """
    import ants

    tp1_ref = ants.image_read(str(tp1_mask_path))
    tp2_ref = ants.image_read(str(tp2_mask_path))

    labeled_1_ants = ants.from_numpy(
        labeled_1.astype(np.float32),
        origin=tp1_ref.origin,
        spacing=tp1_ref.spacing,
        direction=tp1_ref.direction,
    )

    warped_ants = ants.apply_transforms(
        fixed=tp2_ref,
        moving=labeled_1_ants,
        transformlist=[str(displacement_path)],
        interpolator="nearestNeighbor",
        defaultvalue=0.0,
    )
    return np.rint(warped_ants.numpy()).astype(np.int32)

def compute_validated_longitudinal_turnover(
    labeled_1: np.ndarray,
    labeled_2: np.ndarray,
    affine: np.ndarray,
    voxel_vol: float,
    labeled_1_for_overlap: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Performs bipartite overlap matching on topologically validated PVS objects.

    If `labeled_1_for_overlap` is provided (e.g. SyN-warped TP1 labels), spatial overlap
    matching and Dice use `labeled_1_for_overlap`, while all TP1 physical volumes, volume
    deltas, and baseline centroids strictly use the unwarped `labeled_1`.
    """
    if labeled_1_for_overlap is None:
        labeled_1_for_overlap = labeled_1

    counts_1 = np.bincount(labeled_1.ravel())
    counts_1_ov = np.bincount(labeled_1_for_overlap.ravel())
    counts_2 = np.bincount(labeled_2.ravel())

    valid_ids_1 = set(np.where(counts_1 > 0)[0]) - {0}
    valid_ids_2 = set(np.where(counts_2 > 0)[0]) - {0}

    vox_1 = int(np.sum(labeled_1 > 0))
    vox_2 = int(np.sum(labeled_2 > 0))
    vol_1 = vox_1 * voxel_vol
    vol_2 = vox_2 * voxel_vol

    overlap_voxels = (labeled_1_for_overlap > 0) & (labeled_2 > 0)
    p1 = labeled_1_for_overlap[overlap_voxels]
    p2 = labeled_2[overlap_voxels]

    if len(p1) > 0:
        df_pairs = pd.DataFrame({"id1": p1, "id2": p2})
        df_pairs = df_pairs[df_pairs["id1"].isin(valid_ids_1)]
        overlap_counts = df_pairs.groupby(["id1", "id2"]).size().reset_index(name="overlap_voxels")
    else:
        overlap_counts = pd.DataFrame(columns=["id1", "id2", "overlap_voxels"])

    slices_1 = ndi.find_objects(labeled_1)
    slices_2 = ndi.find_objects(labeled_2)

    def get_centroid(labeled_vol, comp_id, sl_list):
        if comp_id - 1 >= len(sl_list) or sl_list[comp_id - 1] is None:
            return np.zeros(3)
        sl = sl_list[comp_id - 1]
        coords = np.argwhere(labeled_vol[sl] == comp_id) + np.array([s.start for s in sl])
        if len(coords) == 0:
            return np.zeros(3)
        mean_ijk = np.mean(coords, axis=0)
        homog = np.append(mean_ijk, 1.0)
        return (affine @ homog)[:3]

    centroids_1 = {cid: get_centroid(labeled_1, cid, slices_1) for cid in valid_ids_1}
    centroids_2 = {cid: get_centroid(labeled_2, cid, slices_2) for cid in valid_ids_2}

    B = nx.Graph()
    for _, row in overlap_counts.iterrows():
        u = f"tp1_{int(row['id1'])}"
        v = f"tp2_{int(row['id2'])}"
        B.add_edge(u, v, weight=int(row["overlap_voxels"]))

    matched_rows = []
    processed_tp1 = set()
    processed_tp2 = set()

    for comp in nx.connected_components(B):
        tp1_members = [int(node.split("_")[1]) for node in comp if node.startswith("tp1_")]
        tp2_members = [int(node.split("_")[1]) for node in comp if node.startswith("tp2_")]

        if not tp1_members or not tp2_members:
            continue

        processed_tp1.update(tp1_members)
        processed_tp2.update(tp2_members)

        n_p1 = len(tp1_members)
        n_p2 = len(tp2_members)

        if n_p1 == 1 and n_p2 == 1:
            match_type = "persistent_1to1"
        elif n_p1 == 1 and n_p2 > 1:
            match_type = "split_1_to_many"
        elif n_p1 > 1 and n_p2 == 1:
            match_type = "merge_many_to_1"
        else:
            match_type = "complex_cluster"

        v1_vox = int(sum(counts_1[cid] for cid in tp1_members))
        v2_vox = int(sum(counts_2[cid] for cid in tp2_members))
        v1_mm3 = v1_vox * voxel_vol
        v2_mm3 = v2_vox * voxel_vol
        delta_vox = v2_vox - v1_vox
        delta_vol = v2_mm3 - v1_mm3
        pct_vol = ((delta_vol) / max(1e-5, v1_mm3)) * 100.0

        sub_ov = overlap_counts[
            overlap_counts["id1"].isin(tp1_members) & overlap_counts["id2"].isin(tp2_members)
        ]
        ov_vox = int(sub_ov["overlap_voxels"].sum())
        v1_ov_vox = int(sum(counts_1_ov[cid] for cid in tp1_members if cid < len(counts_1_ov)))
        dice = (2.0 * ov_vox) / (v1_ov_vox + v2_vox) if (v1_ov_vox + v2_vox) > 0 else 0.0

        c1 = np.mean([centroids_1[cid] for cid in tp1_members], axis=0)
        c2 = np.mean([centroids_2[cid] for cid in tp2_members], axis=0)
        shift_mm = float(np.linalg.norm(c2 - c1))

        matched_rows.append({
            "match_type": match_type,
            "tp1_ids": ";".join(map(str, sorted(tp1_members))),
            "tp2_ids": ";".join(map(str, sorted(tp2_members))),
            "n_vessels_tp1": n_p1,
            "n_vessels_tp2": n_p2,
            "tp1_voxels": v1_vox,
            "tp2_voxels": v2_vox,
            "delta_voxels": delta_vox,
            "tp1_vol_mm3": v1_mm3,
            "tp2_vol_mm3": v2_mm3,
            "delta_vol_mm3": delta_vol,
            "pct_vol_change": pct_vol,
            "overlap_voxels": ov_vox,
            "dice_similarity": dice,
            "centroid_shift_mm": shift_mm,
        })

    df_matched = pd.DataFrame(matched_rows, columns=MATCHED_COLS)

    disapp_ids = sorted(list(valid_ids_1 - processed_tp1))
    disapp_rows = []
    for cid in disapp_ids:
        vox = int(counts_1[cid])
        vol = vox * voxel_vol
        c = centroids_1[cid]
        disapp_rows.append({
            "status": "disappeared_at_tp2",
            "tp1_id": cid,
            "voxel_count": vox,
            "volume_mm3": vol,
            "centroid_x": c[0],
            "centroid_y": c[1],
            "centroid_z": c[2],
        })
    df_disapp = pd.DataFrame(disapp_rows, columns=UNMATCHED_TP1_COLS)

    app_ids = sorted(list(valid_ids_2 - processed_tp2))
    app_rows = []
    for cid in app_ids:
        vox = int(counts_2[cid])
        vol = vox * voxel_vol
        c = centroids_2[cid]
        app_rows.append({
            "status": "appeared_at_tp2",
            "tp2_id": cid,
            "voxel_count": vox,
            "volume_mm3": vol,
            "centroid_x": c[0],
            "centroid_y": c[1],
            "centroid_z": c[2],
        })
    df_app = pd.DataFrame(app_rows, columns=UNMATCHED_TP2_COLS)

    def get_cat_vols_and_counts(mtype):
        if len(df_matched) == 0:
            return 0, 0, 0, 0.0, 0.0, 0
        sub = df_matched[df_matched["match_type"] == mtype]
        c_events = len(sub)
        n_v1 = int(sub["n_vessels_tp1"].sum()) if c_events > 0 else 0
        n_v2 = int(sub["n_vessels_tp2"].sum()) if c_events > 0 else 0
        v1 = float(sub["tp1_vol_mm3"].sum()) if c_events > 0 else 0.0
        v2 = float(sub["tp2_vol_mm3"].sum()) if c_events > 0 else 0.0
        dvox = int(sub["delta_voxels"].sum()) if c_events > 0 else 0
        return c_events, n_v1, n_v2, v1, v2, dvox

    n_1to1, v1_1to1_cnt, v2_1to1_cnt, v1_1to1, v2_1to1, dvox_1to1 = get_cat_vols_and_counts("persistent_1to1")
    n_split, v1_split_cnt, v2_split_cnt, v1_split, v2_split, dvox_split = get_cat_vols_and_counts("split_1_to_many")
    n_merge, v1_merge_cnt, v2_merge_cnt, v1_merge, v2_merge, dvox_merge = get_cat_vols_and_counts("merge_many_to_1")
    n_comp, v1_comp_cnt, v2_comp_cnt, v1_comp, v2_comp, dvox_comp = get_cat_vols_and_counts("complex_cluster")

    v_disapp = float(df_disapp["volume_mm3"].sum()) if len(df_disapp) > 0 else 0.0
    vox_disapp = int(df_disapp["voxel_count"].sum()) if len(df_disapp) > 0 else 0
    v_app = float(df_app["volume_mm3"].sum()) if len(df_app) > 0 else 0.0
    vox_app = int(df_app["voxel_count"].sum()) if len(df_app) > 0 else 0

    stats = {
        "n_valid_tp1": len(valid_ids_1),
        "n_valid_tp2": len(valid_ids_2),
        "vox_tp1_valid": vox_1,
        "vox_tp2_valid": vox_2,
        "vol_tp1_valid_mm3": vol_1,
        "vol_tp2_valid_mm3": vol_2,
        "n_1to1": n_1to1,
        "n_split": n_split,
        "n_merge": n_merge,
        "n_complex": n_comp,
        "n_disappearing": len(df_disapp),
        "n_appearing": len(df_app),
        "vessels_tp1_1to1": v1_1to1_cnt,
        "vessels_tp2_1to1": v2_1to1_cnt,
        "vessels_tp1_split": v1_split_cnt,
        "vessels_tp2_split": v2_split_cnt,
        "vessels_tp1_merge": v1_merge_cnt,
        "vessels_tp2_merge": v2_merge_cnt,
        "vessels_tp1_complex": v1_comp_cnt,
        "vessels_tp2_complex": v2_comp_cnt,
        "vol_1to1_tp1_mm3": v1_1to1,
        "vol_1to1_tp2_mm3": v2_1to1,
        "vox_1to1_delta": dvox_1to1,
        "vol_split_tp1_mm3": v1_split,
        "vol_split_tp2_mm3": v2_split,
        "vox_split_delta": dvox_split,
        "vol_merge_tp1_mm3": v1_merge,
        "vol_merge_tp2_mm3": v2_merge,
        "vox_merge_delta": dvox_merge,
        "vol_complex_tp1_mm3": v1_comp,
        "vol_complex_tp2_mm3": v2_comp,
        "vox_complex_delta": dvox_comp,
        "vol_disappearing_tp1_mm3": v_disapp,
        "vox_disappearing_delta": -vox_disapp,
        "vol_appearing_tp2_mm3": v_app,
        "vox_appearing_delta": vox_app,
    }

    return df_matched, df_disapp, df_app, stats


class VolumeTurnoverModule(BaseAnalysisModule):
    """Executes longitudinal mask filtering and bipartite overlap turnover analysis."""

    @property
    def name(self) -> str:
        return "volume_turnover"

    def run(self, context: SubjectContext) -> dict:
        print("\n" + "-" * 60)
        print(f"[*] [Module: Volume Turnover] Evaluating subject: {context.subject_id} (Workers: {context.num_workers})")
        print("-" * 60)

        # Unified single-pass component labeling and parallel skeletonization
        labeled_1, noise_1, comp_data_1 = geometry.extract_and_skeletonize_components(
            context.vol_tp1,
            min_skeleton_nodes=config.MIN_SKELETON_NODES,
            num_workers=context.num_workers,
        )
        labeled_2, noise_2, comp_data_2 = geometry.extract_and_skeletonize_components(
            context.vol_tp2,
            min_skeleton_nodes=config.MIN_SKELETON_NODES,
            num_workers=context.num_workers,
        )

        # Cache pre-computed skeletons and validated masks into shared context
        context.shared_data["valid_components_tp1"] = comp_data_1
        context.shared_data["valid_components_tp2"] = comp_data_2
        context.shared_data["noise_count_tp1"] = noise_1
        context.shared_data["noise_count_tp2"] = noise_2
        context.shared_data["labeled_1"] = labeled_1
        context.shared_data["labeled_2"] = labeled_2
        context.shared_data["valid_mask_1"] = (labeled_1 > 0).astype(np.uint8)
        context.shared_data["valid_mask_2"] = (labeled_2 > 0).astype(np.uint8)

        labeled_1_for_overlap = labeled_1
        if context.syn_match:
            print(f"[*] [--syn-match] Warping TP1 validated PVS labels via SyNOnly field: {context.displacement_path.name}")
            labeled_1_for_overlap = warp_labeled_mask_with_syn(
                labeled_1=labeled_1,
                tp1_mask_path=context.tp1_mask_path,
                tp2_mask_path=context.tp2_mask_path,
                displacement_path=context.displacement_path,
            )
            context.shared_data["labeled_1_warped"] = labeled_1_for_overlap

        df_matched, df_disapp, df_app, turnover_stats = compute_validated_longitudinal_turnover(
            labeled_1,
            labeled_2,
            context.affine,
            context.voxel_vol,
            labeled_1_for_overlap=labeled_1_for_overlap,
        )

        out_subj_dir = Path(context.out_subj_dir)
        csv_matched = out_subj_dir / "pvs_longitudinal_matched_objects.csv"
        csv_disapp = out_subj_dir / "pvs_disappearing_objects.csv"
        csv_app = out_subj_dir / "pvs_appearing_objects.csv"
        df_matched.to_csv(csv_matched, index=False)
        df_disapp.to_csv(csv_disapp, index=False)
        df_app.to_csv(csv_app, index=False)

        context.shared_data["df_matched"] = df_matched
        context.shared_data["df_disapp"] = df_disapp
        context.shared_data["df_app"] = df_app

        macro_delta_vol = turnover_stats["vol_tp2_valid_mm3"] - turnover_stats["vol_tp1_valid_mm3"]
        macro_pct_vol = (macro_delta_vol / max(1e-5, turnover_stats["vol_tp1_valid_mm3"])) * 100.0
        macro_delta_vox = turnover_stats["vox_tp2_valid"] - turnover_stats["vox_tp1_valid"]
        macro_pct_vox = (macro_delta_vox / max(1, turnover_stats["vox_tp1_valid"])) * 100.0

        metrics = {
            "subject_id": context.subject_id,
            "matching_mode": "syn_aligned" if context.syn_match else "rigid_midspace",
            "tp1_valid_vessels": turnover_stats["n_valid_tp1"],
            "tp2_valid_vessels": turnover_stats["n_valid_tp2"],
            "vox_tp1_valid": turnover_stats["vox_tp1_valid"],
            "vox_tp2_valid": turnover_stats["vox_tp2_valid"],
            "macro_vox_delta": macro_delta_vox,
            "macro_vox_pct_change": macro_pct_vox,
            "tp1_vol_valid_mm3": turnover_stats["vol_tp1_valid_mm3"],
            "tp2_vol_valid_mm3": turnover_stats["vol_tp2_valid_mm3"],
            "macro_vol_delta_mm3": macro_delta_vol,
            "macro_vol_pct_change": macro_pct_vol,
            "persistent_1to1_count": turnover_stats["n_1to1"],
            "split_count": turnover_stats["n_split"],
            "merge_count": turnover_stats["n_merge"],
            "complex_cluster_count": turnover_stats["n_complex"],
            "disappearing_count": turnover_stats["n_disappearing"],
            "appearing_count": turnover_stats["n_appearing"],
            "vessels_tp1_1to1": turnover_stats["vessels_tp1_1to1"],
            "vessels_tp2_1to1": turnover_stats["vessels_tp2_1to1"],
            "vessels_tp1_split": turnover_stats["vessels_tp1_split"],
            "vessels_tp2_split": turnover_stats["vessels_tp2_split"],
            "vessels_tp1_merge": turnover_stats["vessels_tp1_merge"],
            "vessels_tp2_merge": turnover_stats["vessels_tp2_merge"],
            "vessels_tp1_complex": turnover_stats["vessels_tp1_complex"],
            "vessels_tp2_complex": turnover_stats["vessels_tp2_complex"],
            "vol_1to1_tp1_mm3": turnover_stats["vol_1to1_tp1_mm3"],
            "vol_1to1_tp2_mm3": turnover_stats["vol_1to1_tp2_mm3"],
            "vol_1to1_delta_mm3": turnover_stats["vol_1to1_tp2_mm3"] - turnover_stats["vol_1to1_tp1_mm3"],
            "vox_1to1_delta": turnover_stats["vox_1to1_delta"],
            "vol_split_tp1_mm3": turnover_stats["vol_split_tp1_mm3"],
            "vol_split_tp2_mm3": turnover_stats["vol_split_tp2_mm3"],
            "vol_split_delta_mm3": turnover_stats["vol_split_tp2_mm3"] - turnover_stats["vol_split_tp1_mm3"],
            "vox_split_delta": turnover_stats["vox_split_delta"],
            "vol_merge_tp1_mm3": turnover_stats["vol_merge_tp1_mm3"],
            "vol_merge_tp2_mm3": turnover_stats["vol_merge_tp2_mm3"],
            "vol_merge_delta_mm3": turnover_stats["vol_merge_tp2_mm3"] - turnover_stats["vol_merge_tp1_mm3"],
            "vox_merge_delta": turnover_stats["vox_merge_delta"],
            "vol_complex_tp1_mm3": turnover_stats["vol_complex_tp1_mm3"],
            "vol_complex_tp2_mm3": turnover_stats["vol_complex_tp2_mm3"],
            "vol_complex_delta_mm3": turnover_stats["vol_complex_tp2_mm3"] - turnover_stats["vol_complex_tp1_mm3"],
            "vox_complex_delta": turnover_stats["vox_complex_delta"],
            "vol_disappearing_tp1_mm3": turnover_stats["vol_disappearing_tp1_mm3"],
            "vol_disappearing_tp2_mm3": 0.0,
            "vol_disappearing_delta_mm3": -turnover_stats["vol_disappearing_tp1_mm3"],
            "vox_disappearing_delta": turnover_stats["vox_disappearing_delta"],
            "vol_appearing_tp1_mm3": 0.0,
            "vol_appearing_tp2_mm3": turnover_stats["vol_appearing_tp2_mm3"],
            "vol_appearing_delta_mm3": turnover_stats["vol_appearing_tp2_mm3"],
            "vox_appearing_delta": turnover_stats["vox_appearing_delta"],
        }
        return metrics

    def generate_subject_report(self, context: SubjectContext, results: dict) -> str:
        df_matched = context.shared_data.get("df_matched", pd.DataFrame(columns=MATCHED_COLS))
        df_disapp = context.shared_data.get("df_disapp", pd.DataFrame(columns=UNMATCHED_TP1_COLS))
        df_app = context.shared_data.get("df_app", pd.DataFrame(columns=UNMATCHED_TP2_COLS))

        df_interacting = df_matched[df_matched["match_type"].isin([
            "persistent_1to1", "split_1_to_many", "merge_many_to_1", "complex_cluster"
        ])] if len(df_matched) > 0 else pd.DataFrame(columns=MATCHED_COLS)

        shift_m, shift_iqr, shift_range = calc_stats_triple(df_interacting["centroid_shift_mm"])
        dice_m, dice_iqr, dice_range = calc_stats_triple(df_interacting["dice_similarity"])

        n_tp1 = results.get("tp1_valid_vessels", 0)
        n_tp2 = results.get("tp2_valid_vessels", 0)
        vox_tp1 = results.get("vox_tp1_valid", 0)
        vox_tp2 = results.get("vox_tp2_valid", 0)
        vol_tp1 = results.get("tp1_vol_valid_mm3", 0.0)
        vol_tp2 = results.get("tp2_vol_valid_mm3", 0.0)

        delta_vox = vox_tp2 - vox_tp1
        pct_vox = (delta_vox / max(1, vox_tp1)) * 100.0
        delta_vol = vol_tp2 - vol_tp1
        pct_vol = (delta_vol / max(1e-5, vol_tp1)) * 100.0
        delta_obj = n_tp2 - n_tp1
        pct_obj = (delta_obj / max(1, n_tp1)) * 100.0

        types_meta = [
            ("Persistent (1-to-1)", "persistent_1to1", df_matched),
            ("Splits (1-to-many)", "split_1_to_many", df_matched),
            ("Merges (many-to-1)", "merge_many_to_1", df_matched),
            ("Complex Clusters", "complex_cluster", df_matched),
            ("Disappeared (TP1 only)", "disappeared", df_disapp),
            ("Appeared (TP2 only)", "appeared", df_app),
        ]

        dist_rows = []
        detail_rows = []

        for label, mtype, source_df in types_meta:
            if mtype == "disappeared":
                sub = source_df
                c_events = len(sub)
                v_tp1_cnt = c_events
                pct_tp1_str = f"{(v_tp1_cnt / max(1, n_tp1) * 100.0):.1f}%"
                v1_sum = float(sub["volume_mm3"].sum()) if c_events > 0 else 0.0
                dv_sum = -v1_sum
                dist_rows.append(
                    f"| **{label}** | {c_events} | {v_tp1_cnt} ({pct_tp1_str}) | - | {v1_sum:.3f} | 0.000 | {dv_sum:+.3f} |"
                )
                v_tp1 = calc_mean_sd_median(sub["volume_mm3"]) if c_events > 0 else "-"
                dv = calc_mean_sd_median(-sub["volume_mm3"], is_delta=True) if c_events > 0 else "-"
                dvox = calc_mean_sd_median(-sub["voxel_count"], is_delta=True, is_int=True) if c_events > 0 else "-"
                detail_rows.append(f"| **{label}** | {v_tp1} | - | {dv} | {dvox} | - | - |")

            elif mtype == "appeared":
                sub = source_df
                c_events = len(sub)
                v_tp2_cnt = c_events
                pct_tp2_str = f"{(v_tp2_cnt / max(1, n_tp2) * 100.0):.1f}%"
                v2_sum = float(sub["volume_mm3"].sum()) if c_events > 0 else 0.0
                dv_sum = v2_sum
                dist_rows.append(
                    f"| **{label}** | {c_events} | - | {v_tp2_cnt} ({pct_tp2_str}) | 0.000 | {v2_sum:.3f} | {dv_sum:+.3f} |"
                )
                v_tp2 = calc_mean_sd_median(sub["volume_mm3"]) if c_events > 0 else "-"
                dv = calc_mean_sd_median(sub["volume_mm3"], is_delta=True) if c_events > 0 else "-"
                dvox = calc_mean_sd_median(sub["voxel_count"], is_delta=True, is_int=True) if c_events > 0 else "-"
                detail_rows.append(f"| **{label}** | - | {v_tp2} | {dv} | {dvox} | - | - |")

            else:
                sub = source_df[source_df["match_type"] == mtype] if len(source_df) > 0 else pd.DataFrame(columns=MATCHED_COLS)
                c_events = len(sub)
                v_tp1_cnt = int(sub["n_vessels_tp1"].sum()) if c_events > 0 else 0
                v_tp2_cnt = int(sub["n_vessels_tp2"].sum()) if c_events > 0 else 0
                pct_tp1_str = f"{(v_tp1_cnt / max(1, n_tp1) * 100.0):.1f}%"
                pct_tp2_str = f"{(v_tp2_cnt / max(1, n_tp2) * 100.0):.1f}%"
                v1_sum = float(sub["tp1_vol_mm3"].sum()) if c_events > 0 else 0.0
                v2_sum = float(sub["tp2_vol_mm3"].sum()) if c_events > 0 else 0.0
                dv_sum = v2_sum - v1_sum

                dist_rows.append(
                    f"| **{label}** | {c_events} | {v_tp1_cnt} ({pct_tp1_str}) | {v_tp2_cnt} ({pct_tp2_str}) | {v1_sum:.3f} | {v2_sum:.3f} | {dv_sum:+.3f} |"
                )

                v1_str = calc_mean_sd_median(sub["tp1_vol_mm3"]) if c_events > 0 else "-"
                v2_str = calc_mean_sd_median(sub["tp2_vol_mm3"]) if c_events > 0 else "-"
                dv_str = calc_mean_sd_median(sub["delta_vol_mm3"], is_delta=True) if c_events > 0 else "-"
                dvox_str = calc_mean_sd_median(sub["delta_voxels"], is_delta=True, is_int=True) if c_events > 0 else "-"
                dc_str = calc_mean_sd_median(sub["dice_similarity"]) if c_events > 0 else "-"
                sh_str = calc_mean_sd_median(sub["centroid_shift_mm"]) if c_events > 0 else "-"
                detail_rows.append(f"| **{label}** | {v1_str} | {v2_str} | {dv_str} | {dvox_str} | {dc_str} | {sh_str} |")

        report_md = f"""# 7T MRI ePVS Longitudinal Volumetric Turnover Report: Subject {context.subject_id}

## 1. General Cohort Turnover Overview
| Metric | TP1 | TP2 | Delta |
| :--- | :--- | :--- | :--- |
| Voxel Counts | {vox_tp1:,} | {vox_tp2:,} | {delta_vox:+,} ({pct_vox:+.1f}%) |
| Physical Volume (mm³) | {vol_tp1:.3f} | {vol_tp2:.3f} | {delta_vol:+.3f} ({pct_vol:+.1f}%) |
| Analysed Objects | {n_tp1} | {n_tp2} | {delta_obj:+d} ({pct_obj:+.1f}%) |

| Metric | Mean ± SD | Median [IQR] | Min - Max |
| :--- | :--- | :--- | :--- |
| Vessel Centroid Shift (mm) | {shift_m} | {shift_iqr} | {shift_range} |
| Spatial Dice Similarity | {dice_m} | {dice_iqr} | {dice_range} |


## 2. Longitudinal Object Category Distribution

| Match Category | Event Count | TP1 Vessels (% TP1) | TP2 Vessels (% TP2) | TP1 Vol (mm³) | TP2 Vol (mm³) | Delta Vol (mm³) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(dist_rows)}


## 3. Match Type Detailed Morphometry & Dynamics

| Match Category | TP1 Volume (mm³) | TP2 Volume (mm³) | Volume Delta (mm³) | Voxel Delta | Dice Similarity | Centroid Shift (mm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(detail_rows)}

*Values formatted as: [MEAN] ± [SD] ([MEDIAN]).*
"""
        out_report = Path(context.out_subj_dir) / "subject_volume_turnover_report.md"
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
        do_micro = aggregation_mode in ["micro", "both"]
        do_macro = aggregation_mode in ["macro", "both"]

        parent_dir = cohort_out_dir.parent
        all_matched_dfs, all_disapp_dfs, all_app_dfs = [], [], []
        for r in cohort_results:
            sid = r.get("subject_id")
            if not sid:
                continue
            s_dir = parent_dir / sid
            f_mat = s_dir / "pvs_longitudinal_matched_objects.csv"
            f_dis = s_dir / "pvs_disappearing_objects.csv"
            f_app = s_dir / "pvs_appearing_objects.csv"
            if f_mat.is_file() and f_mat.stat().st_size > 0:
                all_matched_dfs.append(pd.read_csv(f_mat))
            if f_dis.is_file() and f_dis.stat().st_size > 0:
                all_disapp_dfs.append(pd.read_csv(f_dis))
            if f_app.is_file() and f_app.stat().st_size > 0:
                all_app_dfs.append(pd.read_csv(f_app))

        df_micro_matched = pd.concat(all_matched_dfs, ignore_index=True) if all_matched_dfs else pd.DataFrame(columns=MATCHED_COLS)
        df_micro_disapp = pd.concat(all_disapp_dfs, ignore_index=True) if all_disapp_dfs else pd.DataFrame(columns=UNMATCHED_TP1_COLS)
        df_micro_app = pd.concat(all_app_dfs, ignore_index=True) if all_app_dfs else pd.DataFrame(columns=UNMATCHED_TP2_COLS)

        # True pooled vessel denominators for Micro tables (v2 Fix 2.4)
        total_micro_tp1 = (int(df_micro_matched["n_vessels_tp1"].sum()) if len(df_micro_matched) > 0 else 0) + len(df_micro_disapp)
        total_micro_tp2 = (int(df_micro_matched["n_vessels_tp2"].sum()) if len(df_micro_matched) > 0 else 0) + len(df_micro_app)

        def build_turnover_cohort_block(is_macro: bool = False) -> str:
            if is_macro:
                v1_m, v1_iqr, v1_rng = calc_stats_triple(df_cohort["tp1_vol_valid_mm3"])
                v2_m, v2_iqr, v2_rng = calc_stats_triple(df_cohort["tp2_vol_valid_mm3"])
                dv_m, dv_iqr, dv_rng = calc_stats_triple(df_cohort["macro_vol_delta_mm3"], is_delta=True)
                pct_m, pct_iqr, pct_rng = calc_stats_triple(df_cohort["macro_vol_pct_change"], is_delta=True)
            else:
                v1_m, v1_iqr, v1_rng = calc_stats_triple(df_micro_matched["tp1_vol_mm3"].tolist() + df_micro_disapp["volume_mm3"].tolist())
                v2_m, v2_iqr, v2_rng = calc_stats_triple(df_micro_matched["tp2_vol_mm3"].tolist() + df_micro_app["volume_mm3"].tolist())
                dv_m, dv_iqr, dv_rng = calc_stats_triple(
                    df_micro_matched["delta_vol_mm3"].tolist() + (-df_micro_disapp["volume_mm3"]).tolist() + df_micro_app["volume_mm3"].tolist(), is_delta=True
                )
                pct_m, pct_iqr, pct_rng = calc_stats_triple(df_micro_matched["pct_vol_change"], is_delta=True)

            t1 = f"""| Metric | Mean ± SD | Median [IQR] | Min - Max |
| :--- | :--- | :--- | :--- |
| **TP1 Physical Volume (mm³)** | {v1_m} | {v1_iqr} | {v1_rng} |
| **TP2 Physical Volume (mm³)** | {v2_m} | {v2_iqr} | {v2_rng} |
| **Volume Delta ($\\Delta V$, mm³):** | {dv_m} | {dv_iqr} | {dv_rng} |
| **Percentage Change (%):** | {pct_m} | {pct_iqr} | {pct_rng} |
"""
            cat_specs = [
                ("Persistent (1-to-1)", "persistent_1to1", "persistent_1to1_count", "vessels_tp1_1to1", "vessels_tp2_1to1", "vol_1to1_tp1_mm3", "vol_1to1_tp2_mm3", "vol_1to1_delta_mm3", "vox_1to1_delta"),
                ("Splits (1-to-many)", "split_1_to_many", "split_count", "vessels_tp1_split", "vessels_tp2_split", "vol_split_tp1_mm3", "vol_split_tp2_mm3", "vol_split_delta_mm3", "vox_split_delta"),
                ("Merges (many-to-1)", "merge_many_to_1", "merge_count", "vessels_tp1_merge", "vessels_tp2_merge", "vol_merge_tp1_mm3", "vol_merge_tp2_mm3", "vol_merge_delta_mm3", "vox_merge_delta"),
                ("Complex Clusters", "complex_cluster", "complex_cluster_count", "vessels_tp1_complex", "vessels_tp2_complex", "vol_complex_tp1_mm3", "vol_complex_tp2_mm3", "vol_complex_delta_mm3", "vox_complex_delta"),
                ("Disappeared (TP1 only)", "disappeared", "disappearing_count", "disappearing_count", None, "vol_disappearing_tp1_mm3", None, "vol_disappearing_delta_mm3", "vox_disappearing_delta"),
                ("Appeared (TP2 only)", "appeared", "appearing_count", None, "appearing_count", None, "vol_appearing_tp2_mm3", "vol_appearing_delta_mm3", "vox_appearing_delta"),
            ]

            t2_rows = []
            t3_rows = []

            for label, mtype, cnt_col, v1_cnt_col, v2_cnt_col, v1_col, v2_col, dv_col, dvox_col in cat_specs:
                if is_macro:
                    cnt_str = calc_mean_sd_median(df_cohort[cnt_col], is_int=True)
                    p_t1 = calc_mean_sd_median((df_cohort[v1_cnt_col] / np.maximum(1, df_cohort["tp1_valid_vessels"])) * 100.0) if v1_cnt_col else "-"
                    p_t2 = calc_mean_sd_median((df_cohort[v2_cnt_col] / np.maximum(1, df_cohort["tp2_valid_vessels"])) * 100.0) if v2_cnt_col else "-"

                    v1_str = calc_mean_sd_median(df_cohort[v1_col]) if v1_col else "0.000"
                    v2_str = calc_mean_sd_median(df_cohort[v2_col]) if v2_col else "0.000"
                    dv_str = calc_mean_sd_median(df_cohort[dv_col], is_delta=True)
                    dvox_str = calc_mean_sd_median(df_cohort[dvox_col], is_delta=True, is_int=True)

                    t2_rows.append(f"| **{label}** | {cnt_str} | {p_t1}% | {p_t2}% | {v1_str} | {v2_str} | {dv_str} |")

                    if mtype in ["disappeared", "appeared"]:
                        dc_str = "-"
                        sh_str = "-"
                    else:
                        subj_dices = []
                        subj_shifts = []
                        for df_s in all_matched_dfs:
                            sub_s = df_s[df_s["match_type"] == mtype]
                            if len(sub_s) > 0:
                                subj_dices.append(float(sub_s["dice_similarity"].mean()))
                                subj_shifts.append(float(sub_s["centroid_shift_mm"].mean()))
                        dc_str = calc_mean_sd_median(subj_dices) if subj_dices else "-"
                        sh_str = calc_mean_sd_median(subj_shifts) if subj_shifts else "-"

                    t3_rows.append(f"| **{label}** | {v1_str} | {v2_str} | {dv_str} | {dvox_str} | {dc_str} | {sh_str} |")
                else:
                    if mtype == "disappeared":
                        sub = df_micro_disapp
                        c_events = len(sub)
                        p_t1 = f"{(c_events / max(1, total_micro_tp1) * 100):.1f}%"
                        v1_sum = float(sub["volume_mm3"].sum()) if c_events > 0 else 0.0
                        v1_str = calc_mean_sd_median(sub["volume_mm3"]) if c_events > 0 else "-"
                        dv_str = calc_mean_sd_median(-sub["volume_mm3"], is_delta=True) if c_events > 0 else "-"
                        dvox_str = calc_mean_sd_median(-sub["voxel_count"], is_delta=True, is_int=True) if c_events > 0 else "-"
                        t2_rows.append(f"| **{label}** | {c_events} | {c_events} ({p_t1}) | - | {v1_sum:.3f} | 0.000 | {-v1_sum:+.3f} |")
                        t3_rows.append(f"| **{label}** | {v1_str} | - | {dv_str} | {dvox_str} | - | - |")
                    elif mtype == "appeared":
                        sub = df_micro_app
                        c_events = len(sub)
                        p_t2 = f"{(c_events / max(1, total_micro_tp2) * 100):.1f}%"
                        v2_sum = float(sub["volume_mm3"].sum()) if c_events > 0 else 0.0
                        v2_str = calc_mean_sd_median(sub["volume_mm3"]) if c_events > 0 else "-"
                        dv_str = calc_mean_sd_median(sub["volume_mm3"], is_delta=True) if c_events > 0 else "-"
                        dvox_str = calc_mean_sd_median(sub["voxel_count"], is_delta=True, is_int=True) if c_events > 0 else "-"
                        t2_rows.append(f"| **{label}** | {c_events} | - | {c_events} ({p_t2}) | 0.000 | {v2_sum:.3f} | {v2_sum:+.3f} |")
                        t3_rows.append(f"| **{label}** | - | {v2_str} | {dv_str} | {dvox_str} | - | - |")
                    else:
                        sub = df_micro_matched[df_micro_matched["match_type"] == mtype] if len(df_micro_matched) > 0 else pd.DataFrame(columns=MATCHED_COLS)
                        c_events = len(sub)
                        v1_cnt = int(sub["n_vessels_tp1"].sum()) if c_events > 0 else 0
                        v2_cnt = int(sub["n_vessels_tp2"].sum()) if c_events > 0 else 0
                        tot_v1 = float(sub["tp1_vol_mm3"].sum()) if c_events > 0 else 0.0
                        tot_v2 = float(sub["tp2_vol_mm3"].sum()) if c_events > 0 else 0.0
                        tot_dv = tot_v2 - tot_v1
                        p_t1 = f"{(v1_cnt / max(1, total_micro_tp1) * 100):.1f}%"
                        p_t2 = f"{(v2_cnt / max(1, total_micro_tp2) * 100):.1f}%"

                        t2_rows.append(f"| **{label}** | {c_events} | {v1_cnt} ({p_t1}) | {v2_cnt} ({p_t2}) | {tot_v1:.3f} | {tot_v2:.3f} | {tot_dv:+.3f} |")
                        v1_str = calc_mean_sd_median(sub["tp1_vol_mm3"]) if c_events > 0 else "-"
                        v2_str = calc_mean_sd_median(sub["tp2_vol_mm3"]) if c_events > 0 else "-"
                        dv_str = calc_mean_sd_median(sub["delta_vol_mm3"], is_delta=True) if c_events > 0 else "-"
                        dvox_str = calc_mean_sd_median(sub["delta_voxels"], is_delta=True, is_int=True) if c_events > 0 else "-"
                        dc_str = calc_mean_sd_median(sub["dice_similarity"]) if c_events > 0 else "-"
                        sh_str = calc_mean_sd_median(sub["centroid_shift_mm"]) if c_events > 0 else "-"
                        t3_rows.append(f"| **{label}** | {v1_str} | {v2_str} | {dv_str} | {dvox_str} | {dc_str} | {sh_str} |")

            t2 = f"""| Match Category | Event Count | % of TP1 Vessels | % of TP2 Vessels | TP1 Vol (mm³) | TP2 Vol (mm³) | Delta Vol (mm³) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(t2_rows)}
"""
            t3 = f"""| Match Category | TP1 Volume (mm³) | TP2 Volume (mm³) | Volume Delta (mm³) | Voxel Delta | Dice Similarity | Centroid Shift (mm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(t3_rows)}
"""
            return f"{t1}\n{t2}\n{t3}"

        micro_sec = f"### Micro\n*At **MICRO** case I pooled all vessel data from all subjects to create the statistics.*\n{build_turnover_cohort_block(is_macro=False)}\n" if do_micro else ""
        macro_sec = f"### Macro\n*At **MACRO** case I use subject-wise aggregated (MEAN) values to create the cohortwise statistics.*\n{build_turnover_cohort_block(is_macro=True)}\n" if do_macro else ""

        sub_breakdown_rows = []
        for _, r in df_cohort.iterrows():
            sid = r.get("subject_id", "-")
            t1_c = r.get("tp1_valid_vessels", 0)
            t2_c = r.get("tp2_valid_vessels", 0)
            t1_v = r.get("tp1_vol_valid_mm3", 0.0)
            t2_v = r.get("tp2_vol_valid_mm3", 0.0)
            dv = r.get("macro_vol_delta_mm3", 0.0)
            dv_pct = r.get("macro_vol_pct_change", 0.0)
            p1 = r.get("persistent_1to1_count", 0)
            sp = r.get("split_count", 0)
            mg = r.get("merge_count", 0)
            cx = r.get("complex_cluster_count", 0)
            ds = r.get("disappearing_count", 0)
            ap = r.get("appearing_count", 0)
            sub_breakdown_rows.append(
                f"| {sid} | {t1_c} | {t2_c} | {t1_v:.2f} | {t2_v:.2f} | {dv:+.2f} | {dv_pct:+.1f}% | {p1} | {sp} | {mg} | {cx} | {ds} | {ap} |"
            )

        report_md = f"""# 7T MRI ePVS Longitudinal Volumetric Turnover: Cohort Summary Report

**Total Analyzed Subjects:** {n_subj}

## 1. Cohort-Wide Macro Volume & Turnover Summary

{micro_sec}
{macro_sec}
---

## 2. Per-Subject Longitudinal Turnover Breakdown

| Subject ID | TP1 Vessels | TP2 Vessels | TP1 Vol (mm³) | TP2 Vol (mm³) | $\\Delta V$ (mm³) | $\\Delta V$ (%) | Persist | Splits | Merges | Complex | Disappeared | Appeared |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(sub_breakdown_rows)}
"""
        report_path = cohort_out_dir / "cohort_volume_turnover_report.md"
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

        return plots_turnover.generate_all_turnover_plots(
            context=context,
            cohort_results=cohort_results,
            images_dir=images_dir,
            is_cohort=is_cohort,
            aggregate_strains_func=aggregate_strains_to_vessel_level,
        )