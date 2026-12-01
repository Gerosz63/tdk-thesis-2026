#!/usr/bin/env python3
"""High-Performance Parallel ePVS & Parcellation Analyzer.

Optimizations:
- Session-level parallelization via ProcessPoolExecutor (constant low RAM).
- Fast 3D connected components via cc3d (with automatic SciPy fallback).
- Single-pass anatomical mapping and pairwise concordance per session.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import os
from pathlib import Path
import re
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

# Fast 3D connected-components library check
try:
    import cc3d

    HAS_CC3D = True
except ImportError:
    HAS_CC3D = False
    from scipy.ndimage import center_of_mass, generate_binary_structure, label

warnings.filterwarnings("ignore")

# =====================================================================
# FreeSurfer Label Definitions
# =====================================================================
LABELS_FORBIDDEN = {
    "ventricles": [4, 5, 14, 15, 31, 43, 44, 63],
    "cortical_ribbon": [3, 42] + list(range(1000, 3000)),
    "corpus_callosum": [251, 252, 253, 254, 255],
    "cerebellar_cortex": [8, 47],
    "extra_cerebral": [0, 24],
}

LABELS_STRIVE = {
    "centrum_semiovale": [2, 41],
    "basal_ganglia": [10, 11, 12, 13, 49, 50, 51, 52],
    "brainstem": [16],
}


# =====================================================================
# Helper: Filename Parsing
# =====================================================================
def parse_mask_filename(filename: str):
    clean_name = re.sub(r"(_0000)?\.(nii|nii\.gz)$", "", filename)
    detected_type = "raw"
    for itype in ["LPSsks", "LPS_sks", "sks", "LPS", "N4"]:
        if clean_name.endswith(f"_{itype}"):
            detected_type = itype.replace("_", "")
            clean_name = clean_name[: -(len(itype) + 1)]
            break
    return clean_name, detected_type


# =====================================================================
# High-Speed Connected Component & Morphometry
# =====================================================================
def analyze_instances_fast(mask_data: np.ndarray, voxel_vol_mm3: float):
    """Computes 26-connectivity labeling and centroids using cc3d or SciPy."""
    bool_mask = mask_data > 0
    if not np.any(bool_mask):
        return {
            "labeled_mask": np.zeros_like(mask_data, dtype=np.int32),
            "num_clusters": 0,
            "centroids": np.empty((0, 3)),
            "volumes_mm3": np.empty(0),
            "mean_vol_mm3": 0.0,
            "clusters_ge_3mm": 0,
        }

    if HAS_CC3D:
        # C++ accelerated 3D labeling and stats extraction
        labeled_mask = cc3d.connected_components(bool_mask, connectivity=26)
        stats = cc3d.statistics(labeled_mask)
        num_clusters = len(stats["voxel_counts"]) - 1  # exclude background

        if num_clusters == 0:
            return {
                "labeled_mask": labeled_mask,
                "num_clusters": 0,
                "centroids": np.empty((0, 3)),
                "volumes_mm3": np.empty(0),
                "mean_vol_mm3": 0.0,
                "clusters_ge_3mm": 0,
            }

        counts = stats["voxel_counts"][1:]
        centroids = stats["centroids"][1:]  # (N, 3) float coordinates
        volumes_mm3 = counts * voxel_vol_mm3
    else:
        # Fallback to SciPy
        struct_26 = generate_binary_structure(3, 3)
        labeled_mask, num_clusters = label(bool_mask, structure=struct_26)
        counts = np.bincount(labeled_mask.ravel())[1:]
        volumes_mm3 = counts * voxel_vol_mm3
        cluster_indices = np.arange(1, num_clusters + 1)
        centroids = center_of_mass(bool_mask, labeled_mask, index=cluster_indices)
        centroids = np.atleast_2d(centroids)

    eq_diameters_mm = 2.0 * ((3.0 * volumes_mm3) / (4.0 * np.pi)) ** (1.0 / 3.0)
    clusters_ge_3mm = int(np.sum(eq_diameters_mm >= 3.0))

    return {
        "labeled_mask": labeled_mask,
        "num_clusters": int(num_clusters),
        "centroids": centroids,
        "volumes_mm3": volumes_mm3,
        "mean_vol_mm3": float(np.mean(volumes_mm3)) if num_clusters > 0 else 0.0,
        "clusters_ge_3mm": clusters_ge_3mm,
    }


# =====================================================================
# Anatomical Quantification
# =====================================================================
def compute_anatomical_breakdown(
    inst_info: dict,
    parc_data: np.ndarray,
    voxel_vol_mm3: float,
    total_epvs_vol: float,
):
    metrics = {}
    labeled_mask = inst_info["labeled_mask"]
    centroids = inst_info["centroids"]

    # Sample integer labels directly at cluster centroids
    centroid_labels = np.empty(0, dtype=int)
    if len(centroids) > 0:
        cx = np.clip(np.round(centroids[:, 0]).astype(int), 0, parc_data.shape[0] - 1)  # Left-Right
        cy = np.clip(np.round(centroids[:, 1]).astype(int), 0, parc_data.shape[1] - 1)  # Posterior-Anterior
        cz = np.clip(np.round(centroids[:, 2]).astype(int), 0, parc_data.shape[2] - 1)  # Inferior-Superior
        centroid_labels = parc_data[cx, cy, cz]

    # Forbidden Zones
    forbidden_vol_total = 0.0
    forbidden_count_total = 0

    for zone, labels in LABELS_FORBIDDEN.items():
        zone_mask = np.isin(parc_data, labels)
        vol_in_zone = np.sum((labeled_mask > 0) & zone_mask) * voxel_vol_mm3
        count_in_zone = int(np.sum(np.isin(centroid_labels, labels)))

        forbidden_vol_total += vol_in_zone
        forbidden_count_total += count_in_zone
        metrics[f"forbidden_{zone}_vol_mm3"] = round(vol_in_zone, 2)
        metrics[f"forbidden_{zone}_count"] = count_in_zone

    metrics["forbidden_total_vol_mm3"] = round(forbidden_vol_total, 2)
    metrics["forbidden_total_count"] = forbidden_count_total
    metrics["forbidden_fdr_vol_pct"] = (
        round((forbidden_vol_total / total_epvs_vol) * 100, 2)
        if total_epvs_vol > 0
        else 0.0
    )

    # STRIVE Regions
    for zone, labels in LABELS_STRIVE.items():
        zone_mask = np.isin(parc_data, labels)
        vol_in_zone = np.sum((labeled_mask > 0) & zone_mask) * voxel_vol_mm3
        count_in_zone = int(np.sum(np.isin(centroid_labels, labels)))
        metrics[f"strive_{zone}_vol_mm3"] = round(vol_in_zone, 2)
        metrics[f"strive_{zone}_count"] = count_in_zone

    bg_vol = metrics.get("strive_basal_ganglia_vol_mm3", 0.0)
    cso_vol = metrics.get("strive_centrum_semiovale_vol_mm3", 0.0)
    metrics["cso_to_bg_vol_ratio"] = (
        round(cso_vol / bg_vol, 3) if bg_vol > 0 else np.nan
    )

    return metrics


# =====================================================================
# Pairwise Concordance
# =====================================================================
def compare_segmentations(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    inst_a: dict,
    inst_b: dict,
):
    bool_a = mask_a > 0
    bool_b = mask_b > 0

    inter = np.sum(bool_a & bool_b)
    sum_ab = np.sum(bool_a) + np.sum(bool_b)
    union = np.sum(bool_a | bool_b)

    dsc = (2.0 * inter) / sum_ab if sum_ab > 0 else 1.0
    iou = inter / union if union > 0 else 1.0

    num_a = inst_a["num_clusters"]
    num_b = inst_b["num_clusters"]

    if num_a == 0 or num_b == 0:
        matched = (num_a == 0 and num_b == 0)
        return {
            "voxel_dsc": round(dsc, 4),
            "voxel_iou": round(iou, 4),
            "lesion_precision": 1.0 if matched else 0.0,
            "lesion_recall": 1.0 if matched else 0.0,
            "lesion_f1": 1.0 if matched else 0.0,
            "fusion_index_a_to_b": 1.0 if matched else 0.0,
        }

    lbl_a = inst_a["labeled_mask"]
    lbl_b = inst_b["labeled_mask"]

    # Fast label overlap identification using flattened intersected coordinates
    overlap_idx = bool_a & bool_b
    if np.any(overlap_idx):
        a_hits = lbl_a[overlap_idx]
        b_hits = lbl_b[overlap_idx]

        matched_a = len(np.unique(a_hits))
        matched_b = len(np.unique(b_hits))

        recall = matched_a / num_a
        precision = matched_b / num_b
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        pairs = np.unique(np.column_stack((a_hits, b_hits)), axis=0)
        fusion_idx = len(pairs) / matched_a if matched_a > 0 else 0.0
    else:
        recall, precision, f1, fusion_idx = 0.0, 0.0, 0.0, 0.0

    return {
        "voxel_dsc": round(dsc, 4),
        "voxel_iou": round(iou, 4),
        "lesion_precision": round(precision, 4),
        "lesion_recall": round(recall, 4),
        "lesion_f1": round(f1, 4),
        "fusion_index_a_to_b": round(fusion_idx, 3),
    }


# =====================================================================
# Isolated Worker Task: Process One Complete Session
# =====================================================================
def process_single_session(task_tuple):
    """Processes all masks for one session in parallel and returns summary records."""
    session_id, mask_records, parc_file = task_tuple

    # Verify spatial grid consistency across all masks in this session
    first_shape = None
    first_affine = None

    for item in mask_records:
        img = nib.load(item["path"])
        if first_shape is None:
            first_shape = img.shape
            first_affine = img.affine
        else:
            if img.shape != first_shape:
                raise ValueError(
                    f"Shape mismatch in {item['path']}: {img.shape} vs {first_shape}"
                )
            if not np.allclose(img.affine, first_affine, atol=1e-3):
                raise ValueError(
                    f"Affine mismatch in {item['path']}. Voxel grids are not aligned."
                )

    single_results = []
    pairwise_results = []
    session_cache = {}  # Keyed by (model_id, input_type)

    # 1. Load Parcellation once for this session
    parc_data = None
    if parc_file and Path(parc_file).is_file():
        tqdm.write(f"[Info] Loading parcellation for session {session_id}: {parc_file}")
        parc_img = nib.load(parc_file)
        parc_data = np.asanyarray(parc_img.dataobj).astype(np.int32)
    else:
        tqdm.write(f"[Warning] No parcellation file found for session {session_id}. Anatomical metrics will be skipped.")
    # 2. Extract Instance & Anatomical Metrics
    tqdm.write(f"[Info] Processing {len(mask_records)} masks for session {session_id}")
    for item in mask_records:
        model_id = item["model_id"]
        input_type = item["input_type"]
        path = item["path"]

        img = nib.load(path)
        mask_data = np.asanyarray(img.dataobj).astype(np.uint8)
        voxel_vol = float(np.prod(img.header.get_zooms()[:3]))

        inst_info = analyze_instances_fast(mask_data, voxel_vol)
        total_vol = float(np.sum(mask_data > 0) * voxel_vol)

        # Store in local worker session cache
        session_cache[(model_id, input_type)] = {
            "data": mask_data,
            "inst_info": inst_info,
            "voxel_vol": voxel_vol,
        }

        anat_metrics = {}
        if parc_data is not None and parc_data.shape == mask_data.shape:
            tqdm.write(f"[Info] Computing anatomical metrics for session {session_id} (model: {model_id}, input: {input_type})")
            anat_metrics = compute_anatomical_breakdown(
                inst_info, parc_data, voxel_vol, total_vol
            )
        else:
            tqdm.write(f"[Warning] Parcellation data is not available or incompatible for session {session_id} (model: {model_id}, input: {input_type}).")

        row = {
            "model_id": model_id,
            "session_id": session_id,
            "input_type": input_type,
            "total_epvs_voxels": int(np.sum(mask_data > 0)),
            "total_epvs_vol_mm3": round(total_vol, 2),
            "epvs_cluster_count": inst_info["num_clusters"],
            "mean_cluster_vol_mm3": round(inst_info["mean_vol_mm3"], 3),
            "clusters_ge_3mm_count": inst_info["clusters_ge_3mm"],
        }
        row.update(anat_metrics)
        single_results.append(row)

    # 3. Inter-Model Concordance for this Session
    models_present = sorted(list({k[0] for k in session_cache.keys()}))
    input_types_present = sorted(list({k[1] for k in session_cache.keys()}))

    if len(models_present) >= 2:
        tqdm.write(f"[Info] Performing inter-model comparisons for session {session_id}")
        for m1, m2 in itertools.combinations(models_present, 2):
            for itype in input_types_present:
                k1, k2 = (m1, itype), (m2, itype)
                if k1 in session_cache and k2 in session_cache:
                    comp = compare_segmentations(
                        session_cache[k1]["data"],
                        session_cache[k2]["data"],
                        session_cache[k1]["inst_info"],
                        session_cache[k2]["inst_info"],
                    )
                    pairwise_results.append({
                        "comparison_type": "Inter-Model",
                        "reference_target": f"{m1}_vs_{m2}",
                        "session_id": session_id,
                        "condition": itype,
                        "count_diff (M2-M1)": (
                            session_cache[k2]["inst_info"]["num_clusters"]
                            - session_cache[k1]["inst_info"]["num_clusters"]
                        ),
                        "vol_diff_mm3 (M2-M1)": round(
                            (
                                np.sum(session_cache[k2]["data"] > 0)
                                - np.sum(session_cache[k1]["data"] > 0)
                            )
                            * session_cache[k1]["voxel_vol"],
                            2,
                        ),
                        **comp,
                    })

    # 4. Input Permutation Concordance for this Session
    input_pairs = [
        ("raw", "sks", "Skull-Stripping_Effect"),
        ("raw", "LPS", "Orientation_Sensitivity"),
        ("sks", "LPSsks", "Orientation_Sensitivity_Stripped"),
        ("LPS", "LPSsks", "Skull-Stripping_Effect_LPS"),
        ("LPSsks", "N4", "N4_Bias_Correction_Effect"),
    ]

    tqdm.write(f"[Info] Performing input permutation comparisons for session {session_id}")
    for model in models_present:
        for in_a, in_b, test_label in input_pairs:
            ka = (model, in_a)
            kb = (model, in_b)
            if ka in session_cache and kb in session_cache:
                comp = compare_segmentations(
                    session_cache[ka]["data"],
                    session_cache[kb]["data"],
                    session_cache[ka]["inst_info"],
                    session_cache[kb]["inst_info"],
                )
                pairwise_results.append({
                    "comparison_type": test_label,
                    "reference_target": f"{in_a}_vs_{in_b}",
                    "session_id": session_id,
                    "condition": model,
                    "count_diff (B-A)": (
                        session_cache[kb]["inst_info"]["num_clusters"]
                        - session_cache[ka]["inst_info"]["num_clusters"]
                    ),
                    "vol_diff_mm3 (B-A)": round(
                        (
                            np.sum(session_cache[kb]["data"] > 0)
                            - np.sum(session_cache[ka]["data"] > 0)
                        )
                        * session_cache[ka]["voxel_vol"],
                        2,
                    ),
                    **comp,
                })

    # Arrays are de-allocated as this function returns
    return single_results, pairwise_results


# =====================================================================
# Main Multi-Core Orchestrator
# =====================================================================
def run_parallel_analysis(
    masks_root: Path,
    parc_root: Path,
    output_dir: Path,
    num_workers: int = 4,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    backend = "cc3d (C++ multi-threaded)" if HAS_CC3D else "SciPy ndimage"
    print(f"[Info] 3D Connected-Component Backend: {backend}")
    print(f"[Info] Allocating {num_workers} parallel worker processes.")

    # 1. Group all masks by session
    session_map = {}
    for mask_file in masks_root.glob("*/*.nii*"):
        model_id = mask_file.parent.name
        session_id, input_type = parse_mask_filename(mask_file.name)

        if session_id not in session_map:
            session_map[session_id] = []

        session_map[session_id].append({
            "model_id": model_id,
            "input_type": input_type,
            "path": str(mask_file),
        })

    # Match each session with its parcellation file
    tasks = []
    missing_parc_sessions = 0
    for session_id, records in sorted(session_map.items()):
        parc_matches = list(parc_root.glob(f"{session_id}*brain_parcellation*"))
        if not parc_matches:
            parc_matches = list(parc_root.glob(f"{session_id}*.nii*"))
        parc_file = str(parc_matches[0]) if parc_matches else None
        if not parc_file:
            missing_parc_sessions += 1
        tasks.append((session_id, records, parc_file))

    print(f"[Info] Found {len(tasks)} independent sessions to analyze.")
    if missing_parc_sessions > 0:
        print(f"[Info] {missing_parc_sessions} sessions are missing parcellation files.")

    all_single = []
    all_pairwise = []

    # 2. Dispatch tasks across the process pool
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_session, t): t[0] for t in tasks}

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Analyzing Sessions"
        ):
            sess_id = futures[future]
            try:
                single_res, pair_res = future.result()
                all_single.extend(single_res)
                all_pairwise.extend(pair_res)
            except Exception as e:
                tqdm.write(f"[Error] Failed processing session {sess_id}: {str(e)}")

    # 3. Export combined DataFrames
    pd.DataFrame(all_single).to_csv(
        output_dir / "epvs_single_scan_metrics.csv", index=False
    )
    pd.DataFrame(all_pairwise).to_csv(
        output_dir / "epvs_pairwise_comparisons.csv", index=False
    )

    print(f"\n[Done] Analysis complete. Data saved to: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Parallel High-Throughput ePVS Segmentation Analyzer"
    )
    parser.add_argument(
        "--masks-dir", "-m", required=True, type=Path, help="Path to masks_p directory."
    )
    parser.add_argument(
        "--parc-dir", "-p", required=True, type=Path, help="Path to parcellation_p."
    )
    parser.add_argument(
        "--output-dir", "-o", required=True, type=Path, help="Destination directory."
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=min(os.cpu_count() or 4, 8),
        help="Number of CPU workers (defaults to min(cores, 8)).",
    )

    args = parser.parse_args()
    run_parallel_analysis(
        args.masks_dir, args.parc_dir, args.output_dir, args.workers
    )


if __name__ == "__main__":
    main()