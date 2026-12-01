"""
================================================================================
7T MRI ePVS Deformation & DTI Coupling Pipeline: Interactive PyVista Visualizer
================================================================================
Loads pre-computed geometric and strain artifacts for a specified subject, mask,
modality, and timepoint, and launches an interactive 3D inspection suite with:
  - Connected-component PVS shells: Valid [1] and Sub-resolution Noise [2]
  - Centerline stages: Original Lee Skeleton [3], EDT-Refined [4], B-Spline [5]
  - 3D Voxel Vector Fields:
      * 3D Strain Vectors s_3D [6]
      * Raw Displacement Vectors u(x) [7]
      * 3D DTI Primary Diffusion Vectors V1 [8]
  - Single-Object Isolation Mode: Left-click any PVS to hide the rest of the
    brain and inspect ONLY that vessel across all active layers ([C] to reset).
================================================================================
"""

import argparse
import gzip
from pathlib import Path
import pickle
import sys
import nibabel as nib
import numpy as np
import pyvista as pv
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import src.config as config
import src.biomechanics as biomechanics
from src.data_models import BranchedPVSComponent
import src.geometry as geometry
import compute_pvs
import gc

# ==============================================================================
# VISUALIZER COLOR & SCALE CONSTANTS
# ==============================================================================
COLOR_DISP_VEC = "#ff007f"     # Magenta for raw displacement u(x)
COLOR_DTI_VEC = "#a55eea"      # Electric Purple for DTI primary eigenvector V1

SCALE_STRAIN_GLYPH = 3.5       # Scale factor for dimensionless 3D strain vectors
SCALE_DISP_GLYPH = 1.0         # Scale factor for physical displacement vectors (mm)
SCALE_DTI_GLYPH = 0.45         # Length (mm) for unit DTI direction vectors V1


def create_indexed_edges_polydata(nodes_world: np.ndarray, edges: list) -> pv.PolyData:
    """Builds a VTK PolyData line mesh from an (N, 3) vertex array and (u, v) index pairs."""
    if len(nodes_world) == 0 or not edges:
        return pv.PolyData()
    pts, lines = [], []
    valid_idx = 0
    for u, v in edges:
        if u < len(nodes_world) and v < len(nodes_world):
            pts.extend([nodes_world[u], nodes_world[v]])
            lines.extend([2, 2 * valid_idx, 2 * valid_idx + 1])
            valid_idx += 1
    if not pts:
        return pv.PolyData()
    poly = pv.PolyData(np.array(pts, dtype=float))
    poly.lines = np.array(lines)
    return poly


def extract_surface_mesh(
    binary_vol: np.ndarray,
    affine: np.ndarray,
    crop_slices: tuple[slice, ...] | None = None,
) -> pv.PolyData:
    """Extracts a continuous 3D surface mesh aligned with NIfTI world coordinates.

    If crop_slices is provided, extracts only within the local bounding box for <10 ms speed.
    """
    if binary_vol is None:
        return pv.PolyData()

    if crop_slices is not None:
        sub_vol = np.pad((binary_vol[crop_slices] > 0).astype(np.uint8), 1, mode="constant", constant_values=0)
        if np.sum(sub_vol) == 0:
            return pv.PolyData()
        offset = np.array([s.start - 1 for s in crop_slices], dtype=float)
    else:
        sub_vol = (binary_vol > 0).astype(np.uint8)
        if np.sum(sub_vol) == 0:
            return pv.PolyData()
        offset = np.zeros(3, dtype=float)

    grid = pv.ImageData()
    grid.dimensions = np.array(sub_vol.shape) + 1
    grid.spacing = (1.0, 1.0, 1.0)
    grid.origin = (-0.5 + offset[0], -0.5 + offset[1], -0.5 + offset[2])
    grid.cell_data["val"] = sub_vol.flatten(order="F")
    surf = grid.threshold(0.5).extract_surface(algorithm="dataset_surface")
    return surf.transform(affine, inplace=False)



def safe_add_mesh(plotter: pv.Plotter, mesh: pv.PolyData, smooth_shading: bool = False, **kwargs):
    """Safely adds a mesh to the plotter, guarding against empty geometry crashes."""
    if mesh is None or mesh.n_points == 0 or mesh.n_cells == 0:
        return plotter.add_mesh(pv.PolyData(), smooth_shading=False, show_scalar_bar=False, **kwargs)
    return plotter.add_mesh(mesh, smooth_shading=smooth_shading, show_scalar_bar=False, **kwargs)


def _sample_vector_nii_at_pvs_voxels_only(
    nii_path: Path | None,
    world_pts: np.ndarray,
    inv_affine: np.ndarray,
    grid_shape: tuple,
    trilinear: bool = True,
    normalize_unit: bool = False,
) -> np.ndarray:
    """Samples a 4D vector NIfTI (e.g. displacement or DTI V1) ONLY at the PVS lumen coordinates

    using a tight bounding-box slice on `nii.dataobj`, converts LPS+ -> RAS+, and immediately
    frees the NIfTI buffer so RAM usage stays under a few megabytes.
    """
    n_pts = len(world_pts)
    if nii_path is None or not Path(nii_path).is_file() or n_pts == 0:
        return np.zeros((n_pts, 3), dtype=np.float32)

    # Convert physical world coordinates (mm) to continuous voxel coordinates
    vox = world_pts @ inv_affine[:3, :3].T + inv_affine[:3, 3]
    x = np.clip(vox[:, 0], 0.0, grid_shape[0] - 1.0)
    y = np.clip(vox[:, 1], 0.0, grid_shape[1] - 1.0)
    z = np.clip(vox[:, 2], 0.0, grid_shape[2] - 1.0)

    # Compute tight bounding box around the PVS voxels so we only read the needed sub-volume
    xmin = max(0, int(np.floor(np.min(x))) - 1)
    xmax = min(grid_shape[0] - 1, int(np.ceil(np.max(x))) + 1)
    ymin = max(0, int(np.floor(np.min(y))) - 1)
    ymax = min(grid_shape[1] - 1, int(np.ceil(np.max(y))) + 1)
    zmin = max(0, int(np.floor(np.min(z))) - 1)
    zmax = min(grid_shape[2] - 1, int(np.ceil(np.max(z))) + 1)

    nii = nib.load(nii_path)
    # Slice ONLY the bounding box from dataobj in float32 (avoids full-brain float64 allocation)
    sub_block = np.asarray(
        nii.dataobj[xmin : xmax + 1, ymin : ymax + 1, zmin : zmax + 1],
        dtype=np.float32,
    )
    if sub_block.ndim == 5 and sub_block.shape[3] == 1 and sub_block.shape[4] == 3:
        sub_block = sub_block.squeeze(axis=3)
    elif sub_block.ndim != 4 or sub_block.shape[3] != 3:
        print(f"[!] Warning: Unexpected vector shape {sub_block.shape} in '{nii_path}'.")
        return np.zeros((n_pts, 3), dtype=np.float32)

    # Shift voxel coordinates into the local sub_block frame
    xl = x - xmin
    yl = y - ymin
    zl = z - zmin

    if trilinear:
        x0 = np.floor(xl).astype(np.intp)
        y0 = np.floor(yl).astype(np.intp)
        z0 = np.floor(zl).astype(np.intp)
        x1 = np.minimum(x0 + 1, sub_block.shape[0] - 1)
        y1 = np.minimum(y0 + 1, sub_block.shape[1] - 1)
        z1 = np.minimum(z0 + 1, sub_block.shape[2] - 1)

        xd = (xl - x0)[:, None].astype(np.float32)
        yd = (yl - y0)[:, None].astype(np.float32)
        zd = (zl - z0)[:, None].astype(np.float32)

        vecs = (
            (1.0 - xd) * (1.0 - yd) * (1.0 - zd) * sub_block[x0, y0, z0]
            + (1.0 - xd) * (1.0 - yd) * zd * sub_block[x0, y0, z1]
            + (1.0 - xd) * yd * (1.0 - zd) * sub_block[x0, y1, z0]
            + (1.0 - xd) * yd * zd * sub_block[x0, y1, z1]
            + xd * (1.0 - yd) * (1.0 - zd) * sub_block[x1, y0, z0]
            + xd * (1.0 - yd) * zd * sub_block[x1, y0, z1]
            + xd * yd * (1.0 - zd) * sub_block[x1, y1, z0]
            + xd * yd * zd * sub_block[x1, y1, z1]
        )
    else:
        xi = np.clip(np.round(xl).astype(np.intp), 0, sub_block.shape[0] - 1)
        yi = np.clip(np.round(yl).astype(np.intp), 0, sub_block.shape[1] - 1)
        zi = np.clip(np.round(zl).astype(np.intp), 0, sub_block.shape[2] - 1)
        vecs = sub_block[xi, yi, zi].copy()

    # Immediately free the NIfTI sub-block from RAM
    del sub_block, nii
    gc.collect()

    # Convert ITK/ANTs LPS+ vector components to NIfTI RAS+ world basis: v_RAS = diag(-1, -1, 1) @ v_LPS
    vecs[:, 0] *= -1.0
    vecs[:, 1] *= -1.0

    if normalize_unit:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = np.where(norms > 1e-8, vecs / np.maximum(norms, 1e-8), 0.0)

    return vecs.astype(np.float32)


def load_subject_visualization_data(
    subject_id: str,
    data_root: Path,
    results_root: Path,
    mask_tag: str,
    modality: str,
    tp: int = 1,
) -> dict:
    """Loads mask volumes, cached BranchedPVSComponent objects, and samples displacement & DTI

    vectors strictly at the PVS lumen coordinates (without loading the Jacobian or full-brain tensors).
    """
    subj_dir = Path(data_root) / subject_id / config.SUBFOLDER_NAME
    if not subj_dir.is_dir():
        raise FileNotFoundError(f"[!] Subject directory not found: '{subj_dir}'")

    run_tag = f"{mask_tag}_{modality}"
    cache_path = Path(results_root) / run_tag / subject_id / "pvs_dataset_cache.pkl.gz"

    if not cache_path.is_file():
        print(f"[*] Cache not found at '{cache_path}'. Running compute engine for '{subject_id}'...")
        parts = mask_tag.split("_", 1)
        m_type = parts[0]
        i_type = parts[1] if len(parts) > 1 else ""
        compute_pvs.process_single_subject(
            subj_id=subject_id,
            subj_dir=subj_dir,
            results_root=results_root,
            model_type=m_type,
            input_type=i_type,
            modality=modality,
            calc_union=False,
            generate_plots=False,
            num_workers=config.DEFAULT_NUM_WORKERS,
        )

    print(f"[*] Loading pre-computed cache: {cache_path}")
    with gzip.open(cache_path, "rb") as f_in:
        payload = pickle.load(f_in)

    obj_key = "tp2_objects" if tp == 2 else "tp1_objects"
    pvs_objects: list[BranchedPVSComponent] = payload.get(obj_key, [])
    print(f"[+] Loaded {len(pvs_objects)} valid TP{tp} ePVS objects from cache.")

    # Load binary NIfTI mask (uint8, ~70 MB) to separate Valid vs. Sub-Resolution Noise shells
    mask_path = subj_dir / config.MASK_TEMPLATE.format(tp=tp, mask_tag=mask_tag)
    nii_mask = nib.load(mask_path)
    affine = nii_mask.affine
    inv_affine = np.linalg.inv(affine)
    raw_mask = (np.asanyarray(nii_mask.dataobj) > 0).astype(np.uint8)
    grid_shape = raw_mask.shape

    labeled_valid, noise_count, _ = geometry.extract_and_skeletonize_components(
        raw_mask,
        min_skeleton_nodes=config.MIN_SKELETON_NODES,
        num_workers=config.DEFAULT_NUM_WORKERS,
    )
    valid_mask = (labeled_valid > 0).astype(np.uint8)
    noise_mask = ((raw_mask > 0) & (labeled_valid == 0)).astype(np.uint8)

    disp_path = subj_dir / config.DISPLACEMENT_TEMPLATE.format(modality=modality)
    v1_path = subj_dir / config.DTI_V1_TEMPLATE.format(tp=tp)
    if not v1_path.is_file():
        alt_v1 = subj_dir / f"tp{tp}_dti_V1_in_mid.nii.gz"
        v1_path = alt_v1 if alt_v1.is_file() else None

    disp_per_comp: dict[int, np.ndarray] = {}
    dti_per_comp: dict[int, np.ndarray] = {}

    all_pts_list = [pvs.lumen_voxel_pts_world for pvs in pvs_objects if len(pvs.lumen_voxel_pts_world) > 0]
    if all_pts_list:
        stacked_pts = np.vstack(all_pts_list)
        print(f"[*] Sampling Displacement u(x) at {len(stacked_pts):,} PVS lumen voxels only...")
        stacked_disp = _sample_vector_nii_at_pvs_voxels_only(
            disp_path, stacked_pts, inv_affine, grid_shape, trilinear=True, normalize_unit=False
        )

        if v1_path is not None:
            print(f"[*] Sampling DTI Diffusion V1 at {len(stacked_pts):,} PVS lumen voxels only...")
            stacked_v1 = _sample_vector_nii_at_pvs_voxels_only(
                v1_path, stacked_pts, inv_affine, grid_shape, trilinear=False, normalize_unit=True
            )
        else:
            print(f"[!] Notice: No DTI V1 file found for TP{tp}. DTI vector layer will be empty.")
            stacked_v1 = np.zeros_like(stacked_disp)

        cursor = 0
        for pvs in pvs_objects:
            n_p = len(pvs.lumen_voxel_pts_world)
            if n_p > 0:
                disp_per_comp[pvs.comp_id] = stacked_disp[cursor : cursor + n_p]
                dti_per_comp[pvs.comp_id] = stacked_v1[cursor : cursor + n_p]
                cursor += n_p

    return {
        "subject_id": subject_id,
        "mask_tag": mask_tag,
        "modality": modality,
        "tp": tp,
        "affine": affine,
        "labeled_valid": labeled_valid,
        "valid_mask": valid_mask,
        "noise_mask": noise_mask,
        "noise_count": noise_count,
        "pvs_objects": pvs_objects,
        "disp_per_comp": disp_per_comp,
        "dti_per_comp": dti_per_comp,
    }

def build_scene_geometries(
    target_objects: list[BranchedPVSComponent],
    labeled_valid: np.ndarray,
    noise_mask: np.ndarray,
    affine: np.ndarray,
    disp_per_comp: dict[int, np.ndarray],
    dti_per_comp: dict[int, np.ndarray],
    is_isolated_single: bool = False,
) -> dict[str, pv.PolyData]:
    """Constructs all 8 PyVista PolyData geometries strictly for `target_objects`."""
    if is_isolated_single and len(target_objects) == 1:
        sel_obj = target_objects[0]
        cid = int(sel_obj.comp_id)
        # Find tight voxel bounding box for instant single-vessel surface extraction
        vox_mask = labeled_valid == cid
        coords = np.argwhere(vox_mask)
        if len(coords) > 0:
            mins = np.maximum(0, coords.min(axis=0) - 1)
            maxs = np.minimum(np.array(labeled_valid.shape) - 1, coords.max(axis=0) + 1)
            crop_sl = (slice(mins[0], maxs[0] + 1), slice(mins[1], maxs[1] + 1), slice(mins[2], maxs[2] + 1))
            mesh_valid = extract_surface_mesh(vox_mask, affine, crop_slices=crop_sl)
        else:
            mesh_valid = pv.PolyData()
        mesh_noise = pv.PolyData()
    else:
        mesh_valid = extract_surface_mesh((labeled_valid > 0).astype(np.uint8), affine)
        mesh_noise = extract_surface_mesh(noise_mask, affine)

    lee_tubes, edt_tubes, spline_tubes = [], [], []
    pts_list, strain_list, disp_list, dti_list = [], [], [], []

    for pvs in target_objects:
        # [3] Original Centerline (Lee's Algorithm)
        poly_lee = create_indexed_edges_polydata(pvs.raw_nodes_world, pvs.raw_edges)
        if poly_lee.n_points > 0:
            lee_tubes.append(poly_lee.tube(radius=config.RADIUS_RAW_TUBE, n_sides=8))

        # [4] EDT-Transformed Centerline
        poly_edt = create_indexed_edges_polydata(pvs.edt_nodes_world, pvs.edt_edges)
        if poly_edt.n_points > 0:
            edt_tubes.append(poly_edt.tube(radius=config.RADIUS_EDT_TUBE, n_sides=8))

        # [5] Continuous B-Spline Centerline
        for b in pvs.branches:
            if len(b.spline_curve_world) >= 2:
                s_line = pv.lines_from_points(b.spline_curve_world)
                spline_tubes.append(s_line.tube(radius=config.RADIUS_SPLINE_TUBE, n_sides=12))

        # Collect 3D voxel vectors ONLY for the target_objects
        n_vox = len(pvs.lumen_voxel_pts_world)
        if n_vox > 0:
            pts_list.append(pvs.lumen_voxel_pts_world)
            strain_list.append(pvs.lumen_voxel_rel_vec_world)
            disp_list.append(disp_per_comp.get(pvs.comp_id, np.zeros((n_vox, 3))))
            dti_list.append(dti_per_comp.get(pvs.comp_id, np.zeros((n_vox, 3))))

    mesh_lee = pv.merge(lee_tubes) if lee_tubes else pv.PolyData()
    mesh_edt = pv.merge(edt_tubes) if edt_tubes else pv.PolyData()
    mesh_spline = pv.merge(spline_tubes) if spline_tubes else pv.PolyData()

    glyphs_strain = pv.PolyData()
    glyphs_disp = pv.PolyData()
    glyphs_dti = pv.PolyData()

    if pts_list:
        all_pts = np.vstack(pts_list)
        all_strain = np.vstack(strain_list)
        all_disp = np.vstack(disp_list)
        all_dti = np.vstack(dti_list)

        if np.any(np.linalg.norm(all_strain, axis=1) > 1e-12):
            poly_s = pv.PolyData(all_pts.copy())
            poly_s["strain_vec"] = all_strain
            glyphs_strain = poly_s.glyph(orient="strain_vec", scale="strain_vec", factor=SCALE_STRAIN_GLYPH)

        if np.any(np.linalg.norm(all_disp, axis=1) > 1e-12):
            poly_u = pv.PolyData(all_pts.copy())
            poly_u["disp_vec"] = all_disp
            glyphs_disp = poly_u.glyph(orient="disp_vec", scale="disp_vec", factor=SCALE_DISP_GLYPH)

        dti_norms = np.linalg.norm(all_dti, axis=1)
        valid_dti = dti_norms > 1e-6
        if np.any(valid_dti):
            poly_dti = pv.PolyData(all_pts[valid_dti].copy())
            poly_dti["dti_vec"] = all_dti[valid_dti]
            glyphs_dti = poly_dti.glyph(orient="dti_vec", scale=False, factor=SCALE_DTI_GLYPH)

    return {
        "valid_shells": mesh_valid,
        "noise_shells": mesh_noise,
        "lee_skel": mesh_lee,
        "edt_skel": mesh_edt,
        "bspline": mesh_spline,
        "strain_vec": glyphs_strain,
        "disp_vec": glyphs_disp,
        "dti_vec": glyphs_dti,
    }

def launch_visualizer(
    subject_id: str,
    data_root: Path,
    results_root: Path,
    mask_tag: str,
    modality: str,
    tp: int = 1,
):
    """Initializes and runs the interactive 3D PyVista visualizer with Single-Object Isolation mode."""

    data_root = Path(data_root).resolve()
    results_root = Path(results_root).resolve()

    data = load_subject_visualization_data(
        subject_id=subject_id,
        data_root=data_root,
        results_root=results_root,
        mask_tag=mask_tag,
        modality=modality,
        tp=tp,
    )

    pvs_objects: list[BranchedPVSComponent] = data["pvs_objects"]
    labeled_valid = data["labeled_valid"]
    noise_mask = data["noise_mask"]
    affine = data["affine"]
    disp_per_comp = data["disp_per_comp"]
    dti_per_comp = data["dti_per_comp"]

    plotter = pv.Plotter(
        title=f"7T MRI ePVS 3D Inspector — Subject: {subject_id} | Mask: {mask_tag} (TP{tp}) | SyN: {modality}"
    )
    plotter.set_background("#0c0e17", top="#171926")
    plotter.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)

    # Layer configuration: (key_id, label, color, opacity, smooth, initial_visibility)
    layer_specs = [
        ("valid_shells", "Valid PVS Shells", config.COLOR_VALID_SHELL, 0.35, True, True),
        ("noise_shells", "Noise PVS Shells (<2 nodes)", config.COLOR_NOISE_SHELL, 0.80, True, False),
        ("lee_skel", "Original Centerline (Lee Alg)", config.COLOR_RAW_SKEL, 0.90, False, False),
        ("edt_skel", "EDT-Refined Centerline", config.COLOR_EDT_TUBES, 0.95, False, False),
        ("bspline", "B-Spline Centerline", config.COLOR_BRANCH_SPLINES, 1.00, False, True),
        ("strain_vec", "3D Strain Vector (s_3D)", config.COLOR_LUMEN_STRAIN, 1.00, False, True),
        ("disp_vec", "Displacement Vector u(x)", COLOR_DISP_VEC, 0.95, False, False),
        ("dti_vec", "DTI Diffusion Vector (V1)", COLOR_DTI_VEC, 0.95, False, False),
    ]

    layer_visibility = {spec[0]: spec[5] for spec in layer_specs}
    scene_actors: dict[str, pv.Actor] = {}
    isolation_box_actor = {"box": None}

    # Pre-build the full-brain geometries once so resetting with [C] is instantaneous
    full_brain_geoms = build_scene_geometries(
        target_objects=pvs_objects,
        labeled_valid=labeled_valid,
        noise_mask=noise_mask,
        affine=affine,
        disp_per_comp=disp_per_comp,
        dti_per_comp=dti_per_comp,
        is_isolated_single=False,
    )

    # Initialize the 8 permanent VTK actors once at startup
    for key_id, _, col_hex, alpha, smooth, init_vis in layer_specs:
        mesh_obj = full_brain_geoms[key_id]
        if mesh_obj is None or mesh_obj.n_points == 0:
            # Dummy point so PyVista creates a valid permanent VTK mapper & actor
            mesh_obj = pv.PolyData(np.zeros((1, 3), dtype=float))
        act = plotter.add_mesh(
            mesh_obj,
            name=f"layer_{key_id}",
            color=col_hex,
            opacity=alpha,
            smooth_shading=smooth,
            show_scalar_bar=False,
        )
        act.SetVisibility(bool(init_vis) and (full_brain_geoms[key_id].n_points > 0))
        scene_actors[key_id] = act

    def update_scene_meshes(geoms_dict: dict[str, pv.PolyData]):
        """Updates the dataset inside each permanent VTK actor's mapper in-place.

        Guarantees 100% removal of all other vessels' centerlines, shells, and vectors!
        """
        for key_id, _, _, _, _, _ in layer_specs:
            act = scene_actors[key_id]
            new_mesh = geoms_dict[key_id]
            if new_mesh is not None and new_mesh.n_points > 0 and new_mesh.n_cells > 0:
                act.mapper.dataset.shallow_copy(new_mesh)
                act.mapper.Modified()
                act.SetVisibility(bool(layer_visibility[key_id]))
            else:
                # Empty geometry for this layer: hide actor completely
                act.SetVisibility(False)

    # HUD Overview Text
    v_ok = len(pvs_objects)
    f_noise = data["noise_count"]
    tot = max(1, v_ok + f_noise)
    b_cnt = sum(1 for obj in pvs_objects if obj.has_branches)

    hud_summary = (
        "========================================================\n"
        f" 7T ePVS 3D Inspector: {subject_id} ({mask_tag}, TP{tp}, {modality})\n"
        "========================================================\n"
        f" Total Detected Objects : {tot}\n"
        f"   ├─ Valid Vessels     : {v_ok} ({v_ok/tot*100:.1f}%)\n"
        f"   ├─ Pruned Noise      : {f_noise} ({f_noise/tot*100:.1f}%)\n"
        f"   └─ Branched Vessels  : {b_cnt} ({b_cnt/max(1, v_ok)*100:.1f}%)\n"
        "--------------------------------------------------------\n"
        " [Left-Click] Isolate Single PVS | [C / Esc] Full Brain\n"
        "========================================================"
    )
    hud_actor = plotter.add_text(hud_summary, position="upper_left", font_size=10, color="#d1d8e0", shadow=True)

    # Build Spatial KD-Tree across all lumen & centerline points for Left-Click Picking
    pts_index, pvs_lookup = [], []
    for pvs in pvs_objects:
        sample_pts = (
            pvs.lumen_voxel_pts_world
            if len(pvs.lumen_voxel_pts_world) > 0
            else pvs.raw_nodes_world
        )
        for pt in sample_pts:
            pts_index.append(pt)
            pvs_lookup.append(pvs)
    kd_tree = cKDTree(pts_index) if pts_index else None

    # Track whether we are currently in isolated mode so checkboxes know which geometry set is active
    active_geoms_state = {"geoms": full_brain_geoms}

    def on_click_isolate(picked_pt):
        """Isolates the clicked PVS vessel, wiping all other vessels' meshes/vectors/centerlines,

        and sets the middle of the selected PVS as the 3D world rotation center.
        """
        if picked_pt is None or kd_tree is None:
            return
        dist, idx = kd_tree.query(picked_pt)
        if dist > 4.0:
            return
        selected: BranchedPVSComponent = pvs_lookup[idx]

        # Build geometries ONLY for this single selected PVS object
        isolated_geoms = build_scene_geometries(
            target_objects=[selected],
            labeled_valid=labeled_valid,
            noise_mask=noise_mask,
            affine=affine,
            disp_per_comp=disp_per_comp,
            dti_per_comp=dti_per_comp,
            is_isolated_single=True,
        )
        active_geoms_state["geoms"] = isolated_geoms
        update_scene_meshes(isolated_geoms)

        if isolation_box_actor["box"] is not None:
            plotter.remove_actor(isolation_box_actor["box"], reset_camera=False, render=False)
            isolation_box_actor["box"] = None

        b = selected.bounds_world
        box = pv.Box(bounds=(b[0] - 0.25, b[1] + 0.25, b[2] - 0.25, b[3] + 0.25, b[4] - 0.25, b[5] + 0.25))
        isolation_box_actor["box"] = plotter.add_mesh(
            box,
            name="isolation_wireframe_box",
            style="wireframe",
            color="#ffffff",
            line_width=2.0,
            reset_camera=False,
            render=False,
        )

        # Compute exact 3D centroid of the selected PVS and set it as the world rotation & camera focus center!
        if len(selected.lumen_voxel_pts_world) > 0:
            p_center = np.mean(selected.lumen_voxel_pts_world, axis=0)
        else:
            p_center = np.array([(b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0, (b[4] + b[5]) / 2.0])

        span = max(3.5, float(np.max([b[1] - b[0], b[3] - b[2], b[5] - b[4]])) * 2.4)
        plotter.camera.position = p_center + np.array([span, -span, span * 0.75])
        plotter.set_focus(p_center)  # Locks VTK trackball rotation pivot to p_center!
        plotter.reset_camera_clipping_range()

        # Compute summary stats for the isolated HUD card
        all_ax = [val for br in selected.branches for val in br.eps_axial]
        mean_ax = float(np.mean(all_ax)) if all_ax else 0.0
        all_tr = [val1 + val2 for br in selected.branches for val1, val2 in zip(br.eps_perp1, br.eps_perp2)]
        mean_tr = float(np.mean(all_tr)) if all_tr else 0.0
        cos_a = selected.lumen_voxel_cos_alpha
        valid_ca = cos_a[np.isfinite(cos_a)] if len(cos_a) > 0 else []
        mean_ca = float(np.mean(valid_ca)) if len(valid_ca) > 0 else float("nan")
        disp_vecs = disp_per_comp.get(selected.comp_id, np.zeros((0, 3)))
        mean_disp = float(np.mean(np.linalg.norm(disp_vecs, axis=1))) if len(disp_vecs) > 0 else 0.0

        card = (
            f"=== ISOLATED ePVS OBJECT #{selected.comp_id} (TP{tp}) ===\n"
            f"Voxel Count         : {selected.voxel_count} voxels ({selected.volume_mm3:.3f} mm³)\n"
            f"Branches / Length   : {len(selected.branches)} segs | {selected.total_length_mm:.2f} mm\n"
            f"Mean Sub-Vox Caliber: {selected.mean_radius_mm * 2.0:.3f} mm\n"
            f"Mean Shift ||u(x)|| : {mean_disp:.3f} mm (bulk drift + deform)\n"
            f"Mean Axial Stretch  : {mean_ax:+.4f}\n"
            f"Mean Cross Dilation : {mean_tr:+.4f}\n"
            f"Radial Collinearity : |cos α| = {mean_ca:.3f}\n"
            "--------------------------------------------------------\n"
            "Use checkboxes [1-8] to toggle layers on this vessel.\n"
            "Press [C] or [Escape] to restore Full-Brain View."
        )
        hud_actor.SetText(2, card)
        plotter.render()

    def reset_to_full_brain():
        """Restores all PVS vessels into the scene and resets the camera pivot to the whole brain."""
        if isolation_box_actor["box"] is not None:
            plotter.remove_actor(isolation_box_actor["box"], reset_camera=False, render=False)
            isolation_box_actor["box"] = None
        active_geoms_state["geoms"] = full_brain_geoms
        update_scene_meshes(full_brain_geoms)
        plotter.reset_camera()
        plotter.reset_camera_clipping_range()
        hud_actor.SetText(2, hud_summary)
        plotter.render()

    plotter.enable_point_picking(callback=on_click_isolate, show_message=False, show_point=False, left_clicking=True)
    plotter.add_key_event("c", reset_to_full_brain)
    plotter.add_key_event("Escape", reset_to_full_brain)

    # Interactive Checkboxes & Keyboard Shortcuts [1 - 8]
    for idx, (key_id, label, col_hex, _, _, init_state) in enumerate(layer_specs):
        pos_y = 60 + idx * 36
        shortcut_key = str(idx + 1)

        def make_checkbox_cb(k_id):
            def _cb(state):
                layer_visibility[k_id] = bool(state)
                curr_mesh = active_geoms_state["geoms"][k_id]
                has_pts = curr_mesh is not None and curr_mesh.n_points > 0 and curr_mesh.n_cells > 0
                scene_actors[k_id].SetVisibility(bool(state) and has_pts)
                plotter.render()
            return _cb

        plotter.add_checkbox_button_widget(
            callback=make_checkbox_cb(key_id),
            value=init_state,
            position=(18, pos_y),
            size=22,
            border_size=2,
            color_on=col_hex,
            color_off="#3d4153",
            background_color="#1e2130",
        )
        plotter.add_text(f"[{shortcut_key}] {label}", position=(48, pos_y + 2), font_size=9, color="white", shadow=True)

        def make_key_cb(k_id):
            def _kcb():
                new_state = not layer_visibility[k_id]
                layer_visibility[k_id] = new_state
                curr_mesh = active_geoms_state["geoms"][k_id]
                has_pts = curr_mesh is not None and curr_mesh.n_points > 0 and curr_mesh.n_cells > 0
                scene_actors[k_id].SetVisibility(new_state and has_pts)
                plotter.render()
            return _kcb

        plotter.add_key_event(shortcut_key, make_key_cb(key_id))

    plotter.add_axes()
    plotter.reset_camera()
    print("[+] Interactive 3D Visualizer active! Left-click any PVS vessel to isolate it; press [C] to reset.")
    plotter.show()

    
def main():
    parser = argparse.ArgumentParser(
        description="7T MRI ePVS Interactive 3D PyVista Visualizer (Skeletons, Strain, Displacement & DTI Vectors)."
    )
    parser.add_argument(
        "--subject", default=config.DEFAULT_SUBJECT_ID,
        help=f"Subject ID to visualize (default: '{config.DEFAULT_SUBJECT_ID}')."
    )
    parser.add_argument(
        "--mask_tag", default=config.DEFAULT_MASK_TAG,
        help=f"Combined mask identifier (default: '{config.DEFAULT_MASK_TAG}')."
    )
    parser.add_argument(
        "--modality", default=config.DEFAULT_MODALITY, choices=["T1", "T2", "t1", "t2"],
        help=f"Deformation tensor modality: 'T1' or 'T2' (default: '{config.DEFAULT_MODALITY}')."
    )
    parser.add_argument(
        "--tp", type=int, default=1, choices=[1, 2],
        help="Timepoint mask to visualize: 1 (TP1 baseline) or 2 (TP2 follow-up) (default: 1)."
    )
    parser.add_argument(
        "--data_root", type=Path, default=config.BASE_DATA_DIR,
        help="Root directory containing <subject_id>/tp1_mid_tp2/."
    )
    parser.add_argument(
        "--results_root", type=Path, default=config.RESULTS_DIR,
        help="Root directory containing cached pipeline outputs."
    )
    args = parser.parse_args()

    launch_visualizer(
        subject_id=args.subject,
        data_root=args.data_root,
        results_root=args.results_root,
        mask_tag=args.mask_tag,
        modality=args.modality.upper(),
        tp=args.tp,
    )


if __name__ == "__main__":
    main()