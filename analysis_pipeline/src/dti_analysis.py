"""
================================================================================
7T MRI ePVS Modular Pipeline: DTI Microstructure & Strain Coupling Analysis
================================================================================
Evaluates Diffusion Tensor Imaging (DTI) scalar maps (MD, FA) and 3D primary
diffusion eigenvectors (V1) across all 3D vessel lumen voxels and 32-station
centerline splines in midspace. Quantifies:
  1. MD (and ΔMD = MD_TP2 - MD_TP1) vs. log-Jacobian ln(det J) & det(J) - 1.
  2. FA (and ΔFA) vs. Cross-Sectional Strain Anisotropy |e_perp1 - e_perp2|,
     Transverse Dilation e_cross, and Radial Collinearity |cos(alpha)|.
  3. 3D Angle gamma in [0°, 90°] and |cos(gamma)| in [0, 1] between the 3D
     strain vector s_3D = E @ r_hat and the diffusion eigenvector V1 (plus
     vessel tangent-to-V1 angle theta_{t,DTI}) across the full lumen and along
     the 32-station centerline arc-length profile.
================================================================================
"""

from pathlib import Path
import gzip
import pickle
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

import src.config as config
from src.analysis_context import BaseAnalysisModule, SubjectContext
import src.biomechanics as biomechanics
import src.strain_analysis as strain_analysis
import src.plots_dti as plots_dti


DTI_CSV_COLS = [
    "subject_id",
    "modality",
    "timepoint_source",
    "comp_id",
    "n_branches",
    "is_branched",
    "voxel_count",
    "lumen_voxel_count",
    "volume_mm3",
    "mean_caliber_mm",
    "total_vessel_len_mm",
    "vessel_weight",
    "mean_eps_axial",
    "mean_eps_transverse",
    "anisotropy_index",
    "volumetric_strain_trE",
    "jacobian_volumetric_strain",
    "mean_log_jacobian",
    "mean_radial_alignment_cos",
    "mean_plane_alignment_cos",
    "mean_md_tp1",
    "mean_md_tp2",
    "delta_md",
    "mean_fa_tp1",
    "mean_fa_tp2",
    "delta_fa",
    "mean_strain_dti_cos_gamma",
    "mean_strain_dti_angle_deg",
    "mean_tangent_dti_cos",
    "mean_tangent_dti_angle_deg",
]


class DTIFieldManager:
    """Manages continuous trilinear sampling of DTI scalar maps (MD, FA) and nearest-neighbor

    sampling of RAS+-aligned 3D primary diffusion eigenvectors (V1) in midspace.
    """

    def __init__(
        self,
        tp1_fa_path: Path,
        tp2_fa_path: Path,
        tp1_md_path: Path,
        tp2_md_path: Path,
        tp1_v1_path: Path,
        tp2_v1_path: Path,
        mask_shape: tuple,
        affine: np.ndarray,
    ):
        self.affine = affine
        self.inv_affine = np.linalg.inv(affine)
        self.shape = mask_shape

        self.fa_tp1 = np.array(nib.load(str(tp1_fa_path)).dataobj, dtype=np.float64, copy=True)
        self.fa_tp2 = np.array(nib.load(str(tp2_fa_path)).dataobj, dtype=np.float64, copy=True)
        self.md_tp1 = np.array(nib.load(str(tp1_md_path)).dataobj, dtype=np.float64, copy=True)
        self.md_tp2 = np.array(nib.load(str(tp2_md_path)).dataobj, dtype=np.float64, copy=True)

        self.v1_tp1 = self._load_and_align_v1_to_ras(tp1_v1_path)
        self.v1_tp2 = self._load_and_align_v1_to_ras(tp2_v1_path)

    @staticmethod
    def _load_and_align_v1_to_ras(v1_path: Path) -> np.ndarray:
        """Loads 4D V1 eigenvector map (stored in ITK LPS+ physical basis) and converts vectors to NIfTI RAS+."""
        v1_nii = nib.load(str(v1_path))
        data = np.array(v1_nii.dataobj, dtype=np.float64, copy=True)
        if data.ndim == 5 and data.shape[3] == 1 and data.shape[4] == 3:
            data = data.squeeze(axis=3)
        elif data.ndim != 4 or data.shape[3] != 3:
            raise ValueError(f"[!] Unexpected V1 eigenvector shape {data.shape} in '{v1_path}'. Expected (X, Y, Z, 3).")

        # Convert ITK/SimpleITK LPS+ vector components to NIfTI RAS+ world basis: v_RAS = diag(-1, -1, 1) @ v_LPS
        data[..., 0] *= -1.0
        data[..., 1] *= -1.0

        norms = np.linalg.norm(data, axis=-1, keepdims=True)
        data = np.where(norms > 1e-8, data / np.maximum(norms, 1e-8), 0.0)
        return data

    def sample_scalars_trilinear(self, world_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized sub-voxel trilinear interpolation of (MD_TP1, MD_TP2, FA_TP1, FA_TP2)."""
        n_pts = len(world_pts)
        if n_pts == 0:
            e = np.empty(0, dtype=float)
            return e, e, e, e

        vox = world_pts @ self.inv_affine[:3, :3].T + self.inv_affine[:3, 3]
        x = np.clip(vox[:, 0], 0.0, self.shape[0] - 1.0)
        y = np.clip(vox[:, 1], 0.0, self.shape[1] - 1.0)
        z = np.clip(vox[:, 2], 0.0, self.shape[2] - 1.0)

        x0 = np.floor(x).astype(np.intp)
        y0 = np.floor(y).astype(np.intp)
        z0 = np.floor(z).astype(np.intp)
        x1 = np.minimum(x0 + 1, self.shape[0] - 1)
        y1 = np.minimum(y0 + 1, self.shape[1] - 1)
        z1 = np.minimum(z0 + 1, self.shape[2] - 1)

        xd, yd, zd = x - x0, y - y0, z - z0
        w000 = (1.0 - xd) * (1.0 - yd) * (1.0 - zd)
        w001 = (1.0 - xd) * (1.0 - yd) * zd
        w010 = (1.0 - xd) * yd * (1.0 - zd)
        w011 = (1.0 - xd) * yd * zd
        w100 = xd * (1.0 - yd) * (1.0 - zd)
        w101 = xd * (1.0 - yd) * zd
        w110 = xd * yd * (1.0 - zd)
        w111 = xd * yd * zd

        def _interp(vol):
            return (
                w000 * vol[x0, y0, z0]
                + w001 * vol[x0, y0, z1]
                + w010 * vol[x0, y1, z0]
                + w011 * vol[x0, y1, z1]
                + w100 * vol[x1, y0, z0]
                + w101 * vol[x1, y0, z1]
                + w110 * vol[x1, y1, z0]
                + w111 * vol[x1, y1, z1]
            )

        return _interp(self.md_tp1), _interp(self.md_tp2), _interp(self.fa_tp1), _interp(self.fa_tp2)

    def sample_v1_nearest(self, world_pts: np.ndarray, tp_tag: str = "tp1") -> np.ndarray:
        """Samples unit 3D diffusion eigenvectors V1 in RAS+ world space using nearest-neighbor lookup

        to avoid antipodal +/- eigenvector sign cancellation.
        """
        if len(world_pts) == 0:
            return np.empty((0, 3), dtype=float)
        vox = world_pts @ self.inv_affine[:3, :3].T + self.inv_affine[:3, 3]
        xi = np.clip(np.round(vox[:, 0]).astype(np.intp), 0, self.shape[0] - 1)
        yi = np.clip(np.round(vox[:, 1]).astype(np.intp), 0, self.shape[1] - 1)
        zi = np.clip(np.round(vox[:, 2]).astype(np.intp), 0, self.shape[2] - 1)

        v1_vol = self.v1_tp2 if tp_tag.lower() == "tp2" else self.v1_tp1
        return v1_vol[xi, yi, zi]


def evaluate_vessels_dti_coupling(
    pvs_objects: list,
    df_vessel_strains_tp: pd.DataFrame,
    tp_tag: str,
    context: SubjectContext,
    field_manager: biomechanics.DeformationFieldManager,
    dti_manager: DTIFieldManager,
) -> tuple[list[dict], list[dict]]:
    """Evaluates DTI scalar diffusivity (MD), anisotropy (FA), and 3D strain-vs-diffusion angle gamma

    across all 3D lumen voxels and 32-station spline profiles for a list of BranchedPVSComponent objects.
    """
    tensor_type = (
        config.DEFAULT_TP2_STRAIN_TENSOR if tp_tag.lower() == "tp2" else config.DEFAULT_TP1_STRAIN_TENSOR
    )

    strain_lookup = {}
    if len(df_vessel_strains_tp) > 0:
        for _, r in df_vessel_strains_tp.iterrows():
            strain_lookup[int(r["comp_id"])] = r.to_dict()

    vessel_dti_rows: list[dict] = []
    dti_arc_profiles: list[dict] = []

    for comp in pvs_objects:
        cid = int(comp.comp_id)
        lumen_pts = comp.lumen_voxel_pts_world
        branches = comp.branches
        n_lumen = len(lumen_pts)
        if n_lumen == 0 or not branches:
            continue

        # 1. Sample MD and FA at TP1 and TP2 across all lumen voxels
        vox_md1, vox_md2, vox_fa1, vox_fa2 = dti_manager.sample_scalars_trilinear(lumen_pts)
        vox_v1 = dti_manager.sample_v1_nearest(lumen_pts, tp_tag=tp_tag)
        norm_v1_dti = np.linalg.norm(vox_v1, axis=1)

        # 2. Match lumen voxels to spline stations with Option J-A junction tie-breaking
        flat_pts, flat_tangents, flat_b_pos, flat_m_pos = [], [], [], []
        for b_pos, b_seg in enumerate(branches):
            M = len(b_seg.spline_curve_world)
            if M < 2:
                continue
            flat_pts.append(b_seg.spline_curve_world)
            flat_tangents.append(b_seg.tangents)
            flat_b_pos.append(np.full(M, b_pos, dtype=int))
            flat_m_pos.append(np.arange(M, dtype=int))

        if not flat_pts:
            continue

        all_pts = np.vstack(flat_pts)
        all_tangents = np.vstack(flat_tangents)
        all_b_pos = np.concatenate(flat_b_pos)
        all_m_pos = np.concatenate(flat_m_pos)

        kdtree = cKDTree(all_pts)
        k_query = min(max(2, len(branches) * 2), len(all_pts))
        dists, idxs = kdtree.query(lumen_pts, k=k_query)
        if k_query == 1:
            dists, idxs = dists[:, None], idxs[:, None]

        d_min = dists[:, 0:1]
        tied_mask = dists <= (d_min + 1e-3)
        r_cand = lumen_pts[:, None, :] - all_pts[idxs]
        ax_proj = np.abs(np.einsum("nki,nki->nk", r_cand, all_tangents[idxs]))
        best_k = np.argmin(np.where(tied_mask, ax_proj, np.inf), axis=1)
        best_s = idxs[np.arange(n_lumen), best_k]

        vox_b_pos = all_b_pos[best_s]
        vox_m_pos = all_m_pos[best_s]
        c_pt = all_pts[best_s]
        t_hat = all_tangents[best_s]

        # 3. Compute 3D strain vector s_3D = E @ r_hat at off-axis lumen voxels
        E_batch, _, _ = biomechanics._sample_strain_and_jacobian_tensors(
            lumen_pts, field_manager, tensor_type=tensor_type
        )
        r_vec = lumen_pts - c_pt
        v1_perp = r_vec - np.sum(r_vec * t_hat, axis=1, keepdims=True) * t_hat
        norm_r = np.linalg.norm(v1_perp, axis=1)
        off_axis = (norm_r >= 1e-4) & (norm_v1_dti > 1e-6)

        vox_cos_gamma = np.full(n_lumen, np.nan)
        vox_angle_gamma_deg = np.full(n_lumen, np.nan)

        if np.any(off_axis):
            r_hat_off = v1_perp[off_axis] / norm_r[off_axis, None]
            s_3d_off = np.einsum("nij,nj->ni", E_batch[off_axis], r_hat_off)
            norm_s3d = np.linalg.norm(s_3d_off, axis=1)
            valid_s = norm_s3d > 1e-12
            if np.any(valid_s):
                idx_valid = np.where(off_axis)[0][valid_s]
                s_unit = s_3d_off[valid_s] / norm_s3d[valid_s, None]
                v1_unit = vox_v1[idx_valid] / norm_v1_dti[idx_valid, None]
                cos_g = np.clip(np.abs(np.sum(s_unit * v1_unit, axis=1)), 0.0, 1.0)
                vox_cos_gamma[idx_valid] = cos_g
                vox_angle_gamma_deg[idx_valid] = np.degrees(np.arccos(cos_g))

        # 4. Compute centerline tangent t_hat vs. DTI V1 alignment across all valid V1 voxels
        vox_cos_t_dti = np.full(n_lumen, np.nan)
        vox_angle_t_dti_deg = np.full(n_lumen, np.nan)
        valid_v1 = norm_v1_dti > 1e-6
        if np.any(valid_v1):
            v1_u = vox_v1[valid_v1] / norm_v1_dti[valid_v1, None]
            cos_t = np.clip(np.abs(np.sum(t_hat[valid_v1] * v1_u, axis=1)), 0.0, 1.0)
            vox_cos_t_dti[valid_v1] = cos_t
            vox_angle_t_dti_deg[valid_v1] = np.degrees(np.arccos(cos_t))

        # 5. Build 32-station arc-length profiles for |cos(gamma)|, gamma (deg), and |t . V1|
        base_info = strain_lookup.get(cid, {})
        w_val = float(base_info.get("vessel_weight", 1.0))

        for b_pos, b_seg in enumerate(branches):
            M = len(b_seg.spline_curve_world)
            if M < 2:
                continue
            b_mask = vox_b_pos == b_pos
            if not np.any(b_mask):
                continue

            st_cos_g = np.full(M, np.nan, dtype=float)
            st_ang_g = np.full(M, np.nan, dtype=float)
            st_cnt_g = np.zeros(M, dtype=int)
            st_cos_t = np.full(M, np.nan, dtype=float)
            st_ang_t = np.full(M, np.nan, dtype=float)
            st_cnt_t = np.zeros(M, dtype=int)

            b_stations = vox_m_pos[b_mask]
            b_cg = vox_cos_gamma[b_mask]
            b_ag = vox_angle_gamma_deg[b_mask]
            b_ct = vox_cos_t_dti[b_mask]
            b_at = vox_angle_t_dti_deg[b_mask]

            for m in range(M):
                m_sel = b_stations == m
                if np.any(m_sel):
                    cg_ok = b_cg[m_sel][np.isfinite(b_cg[m_sel])]
                    ag_ok = b_ag[m_sel][np.isfinite(b_ag[m_sel])]
                    ct_ok = b_ct[m_sel][np.isfinite(b_ct[m_sel])]
                    at_ok = b_at[m_sel][np.isfinite(b_at[m_sel])]
                    if len(cg_ok) > 0:
                        st_cos_g[m] = float(np.mean(cg_ok))
                        st_ang_g[m] = float(np.mean(ag_ok))
                        st_cnt_g[m] = len(cg_ok)
                    if len(ct_ok) > 0:
                        st_cos_t[m] = float(np.mean(ct_ok))
                        st_ang_t[m] = float(np.mean(at_ok))
                        st_cnt_t[m] = len(ct_ok)

            if np.any(st_cnt_g > 0):
                st_cos_g = biomechanics._interp_empty_stations(st_cos_g, st_cnt_g)
                st_ang_g = biomechanics._interp_empty_stations(st_ang_g, st_cnt_g)
            if np.any(st_cnt_t > 0):
                st_cos_t = biomechanics._interp_empty_stations(st_cos_t, st_cnt_t)
                st_ang_t = biomechanics._interp_empty_stations(st_ang_t, st_cnt_t)

            dti_arc_profiles.append({
                "timepoint_source": tp_tag,
                "comp_id": cid,
                "branch_id": int(b_seg.branch_id),
                "vessel_weight": w_val,
                "strain_dti_cos_profile": st_cos_g,
                "strain_dti_angle_deg_profile": st_ang_g,
                "tangent_dti_cos_profile": st_cos_t,
                "tangent_dti_angle_deg_profile": st_ang_t,
            })

        # 6. Aggregate vessel-level DTI metrics
        m_md1 = float(np.nanmean(vox_md1)) if np.any(np.isfinite(vox_md1)) else float("nan")
        m_md2 = float(np.nanmean(vox_md2)) if np.any(np.isfinite(vox_md2)) else float("nan")
        m_fa1 = float(np.nanmean(vox_fa1)) if np.any(np.isfinite(vox_fa1)) else float("nan")
        m_fa2 = float(np.nanmean(vox_fa2)) if np.any(np.isfinite(vox_fa2)) else float("nan")

        ok_g = np.isfinite(vox_cos_gamma)
        m_cos_g = float(np.mean(vox_cos_gamma[ok_g])) if np.any(ok_g) else float("nan")
        m_ang_g = float(np.mean(vox_angle_gamma_deg[ok_g])) if np.any(ok_g) else float("nan")

        ok_t = np.isfinite(vox_cos_t_dti)
        m_cos_t = float(np.mean(vox_cos_t_dti[ok_t])) if np.any(ok_t) else float("nan")
        m_ang_t = float(np.mean(vox_angle_t_dti_deg[ok_t])) if np.any(ok_t) else float("nan")

        vessel_dti_rows.append({
            "subject_id": context.subject_id,
            "modality": context.modality,
            "timepoint_source": tp_tag,
            "comp_id": cid,
            "n_branches": len(branches),
            "is_branched": int(comp.has_branches),
            "voxel_count": int(comp.voxel_count),
            "lumen_voxel_count": n_lumen,
            "volume_mm3": float(comp.volume_mm3),
            "mean_caliber_mm": float(comp.mean_radius_mm * 2.0),
            "total_vessel_len_mm": float(comp.total_length_mm),
            "vessel_weight": w_val,
            "mean_eps_axial": float(base_info.get("mean_eps_axial", 0.0)),
            "mean_eps_transverse": float(base_info.get("mean_eps_transverse", 0.0)),
            "anisotropy_index": float(base_info.get("anisotropy_index", 0.0)),
            "volumetric_strain_trE": float(base_info.get("volumetric_strain_trE", 0.0)),
            "jacobian_volumetric_strain": float(base_info.get("jacobian_volumetric_strain", 0.0)),
            "mean_log_jacobian": float(base_info.get("mean_log_jacobian", 0.0)),
            "mean_radial_alignment_cos": float(base_info.get("mean_radial_alignment_cos", float("nan"))),
            "mean_plane_alignment_cos": float(base_info.get("mean_plane_alignment_cos", float("nan"))),
            "mean_md_tp1": m_md1,
            "mean_md_tp2": m_md2,
            "delta_md": m_md2 - m_md1,
            "mean_fa_tp1": m_fa1,
            "mean_fa_tp2": m_fa2,
            "delta_fa": m_fa2 - m_fa1,
            "mean_strain_dti_cos_gamma": m_cos_g,
            "mean_strain_dti_angle_deg": m_ang_g,
            "mean_tangent_dti_cos": m_cos_t,
            "mean_tangent_dti_angle_deg": m_ang_t,
        })

    return vessel_dti_rows, dti_arc_profiles


class DTIAnalysisModule(BaseAnalysisModule):
    """Pluggable module evaluating DTI microstructure (MD, FA) and 3D diffusion-strain vector coupling."""

    @property
    def name(self) -> str:
        return "dti_analysis"

    def run(self, context: SubjectContext) -> dict:
        if not context.with_dti:
            return {}

        print("\n" + "-" * 60)
        print(f"[*] [Module: DTI Coupling Analysis] Evaluating subject: {context.subject_id} ({context.modality})")
        print("-" * 60)

        dti_manager = DTIFieldManager(
            tp1_fa_path=context.tp1_dti_fa_path,
            tp2_fa_path=context.tp2_dti_fa_path,
            tp1_md_path=context.tp1_dti_md_path,
            tp2_md_path=context.tp2_dti_md_path,
            tp1_v1_path=context.tp1_dti_v1_path,
            tp2_v1_path=context.tp2_dti_v1_path,
            mask_shape=context.grid_shape,
            affine=context.affine,
        )

        field_manager = context.shared_data.get("field_manager")
        if field_manager is None:
            field_manager = biomechanics.DeformationFieldManager(
                jacobian_path=context.jacobian_path,
                displacement_path=context.displacement_path,
                mask_shape=context.grid_shape,
                affine=context.affine,
                log_jac_data=context.log_jac_data,
            )

        df_strains = context.shared_data.get("df_strains", pd.DataFrame())
        objs_tp1 = context.shared_data.get("pvs_objects_tp1", [])
        objs_tp2 = context.shared_data.get("pvs_objects_tp2", [])

        df_s1 = df_strains[df_strains["timepoint_source"] == "tp1"] if len(df_strains) > 0 else pd.DataFrame()
        df_s2 = df_strains[df_strains["timepoint_source"] == "tp2"] if len(df_strains) > 0 else pd.DataFrame()

        rows_tp1, profs_tp1 = evaluate_vessels_dti_coupling(
            objs_tp1, df_s1, "tp1", context, field_manager, dti_manager
        )
        rows_tp2, profs_tp2 = evaluate_vessels_dti_coupling(
            objs_tp2, df_s2, "tp2", context, field_manager, dti_manager
        )

        all_dti_rows = rows_tp1 + rows_tp2
        all_dti_profs = profs_tp1 + profs_tp2

        df_dti = pd.DataFrame(all_dti_rows, columns=DTI_CSV_COLS)
        out_csv = Path(context.out_subj_dir) / "pvs_dti_metrics_summary.csv"
        df_dti.to_csv(out_csv, index=False)

        dti_cache_path = Path(context.out_subj_dir) / "pvs_dti_cache.pkl.gz"
        with gzip.open(dti_cache_path, "wb") as f_out:
            pickle.dump({"dti_arc_profiles": all_dti_profs}, f_out, protocol=pickle.HIGHEST_PROTOCOL)

        context.shared_data["df_dti"] = df_dti
        context.shared_data["dti_arc_profiles"] = all_dti_profs

        def _smean(rows, key):
            arr = np.asarray([r[key] for r in rows], dtype=float)
            arr = arr[np.isfinite(arr)]
            return float(np.mean(arr)) if len(arr) > 0 else 0.0

        def _swmean(rows, key):
            arr = np.asarray([r[key] for r in rows], dtype=float)
            w = np.asarray([r["vessel_weight"] for r in rows], dtype=float)
            m = np.isfinite(arr) & np.isfinite(w) & (w > 0)
            return float(np.sum(arr[m] * w[m]) / np.sum(w[m])) if np.any(m) else 0.0

        summary = {}
        for tag, r_list in [("tp1", rows_tp1), ("tp2", rows_tp2)]:
            summary.update({
                f"{tag}_dti_mean_md_tp1": _smean(r_list, "mean_md_tp1"),
                f"{tag}_dti_mean_md_tp2": _smean(r_list, "mean_md_tp2"),
                f"{tag}_dti_mean_delta_md": _smean(r_list, "delta_md"),
                f"{tag}_dti_mean_fa_tp1": _smean(r_list, "mean_fa_tp1"),
                f"{tag}_dti_mean_fa_tp2": _smean(r_list, "mean_fa_tp2"),
                f"{tag}_dti_mean_delta_fa": _smean(r_list, "delta_fa"),
                f"{tag}_dti_mean_cos_gamma": _smean(r_list, "mean_strain_dti_cos_gamma"),
                f"{tag}_dti_mean_angle_gamma_deg": _smean(r_list, "mean_strain_dti_angle_deg"),
                f"{tag}_dti_mean_tangent_cos": _smean(r_list, "mean_tangent_dti_cos"),
                f"{tag}_dti_mean_tangent_angle_deg": _smean(r_list, "mean_tangent_dti_angle_deg"),
                f"{tag}_dti_wmean_md_tp1": _swmean(r_list, "mean_md_tp1"),
                f"{tag}_dti_wmean_md_tp2": _swmean(r_list, "mean_md_tp2"),
                f"{tag}_dti_wmean_delta_md": _swmean(r_list, "delta_md"),
                f"{tag}_dti_wmean_fa_tp1": _swmean(r_list, "mean_fa_tp1"),
                f"{tag}_dti_wmean_fa_tp2": _swmean(r_list, "mean_fa_tp2"),
                f"{tag}_dti_wmean_delta_fa": _swmean(r_list, "delta_fa"),
                f"{tag}_dti_wmean_cos_gamma": _swmean(r_list, "mean_strain_dti_cos_gamma"),
                f"{tag}_dti_wmean_angle_gamma_deg": _swmean(r_list, "mean_strain_dti_angle_deg"),
                f"{tag}_dti_wmean_tangent_cos": _swmean(r_list, "mean_tangent_dti_cos"),
                f"{tag}_dti_wmean_tangent_angle_deg": _swmean(r_list, "mean_tangent_dti_angle_deg"),
            })
        return summary

    def generate_subject_report(self, context: SubjectContext, results: dict) -> str:
        if not context.with_dti:
            return ""
        df_dti = context.shared_data.get("df_dti", pd.DataFrame(columns=DTI_CSV_COLS))
        df_1 = df_dti[df_dti["timepoint_source"] == "tp1"] if len(df_dti) > 0 else pd.DataFrame(columns=DTI_CSV_COLS)

        specs = [
            ("Baseline Mean Diffusivity $\\text{MD}_{\\text{TP1}}$ ($\\text{mm}^2/\\text{s}$)", "mean_md_tp1", False, 6),
            ("Follow-Up Mean Diffusivity $\\text{MD}_{\\text{TP2}}$ ($\\text{mm}^2/\\text{s}$)", "mean_md_tp2", False, 6),
            ("Longitudinal Diffusivity Shift $\\Delta\\text{MD}$ ($\\text{mm}^2/\\text{s}$)", "delta_md", True, 6),
            ("Baseline Fractional Anisotropy $\\text{FA}_{\\text{TP1}} \\in [0, 1]$", "mean_fa_tp1", False, 4),
            ("Follow-Up Fractional Anisotropy $\\text{FA}_{\\text{TP2}} \\in [0, 1]$", "mean_fa_tp2", False, 4),
            ("Longitudinal FA Shift $\\Delta\\text{FA}$", "delta_fa", True, 4),
            ("3D Strain-to-Diffusion Collinearity $\\vert\\cos\\gamma\\vert \\in [0, 1]$", "mean_strain_dti_cos_gamma", False, 4),
            ("3D Strain-to-Diffusion Acute Angle $\\gamma$ (°)", "mean_strain_dti_angle_deg", False, 2),
            ("Centerline Tangent-to-Diffusion Collinearity $\\vert\\hat{t}\\cdot\\hat{v}_1^{\\text{DTI}}\\vert$", "mean_tangent_dti_cos", False, 4),
            ("Centerline Tangent-to-Diffusion Angle $\\theta_{t,\\text{DTI}}$ (°)", "mean_tangent_dti_angle_deg", False, 2),
        ]

        unw_lines = [
            "| DTI & Biomechanical Coupling Metric (TP1 Vessels) | Mean ± SD | 95% CI | Median [IQR] | Min - Max |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        w_lines = [
            "| Weighted DTI & Coupling Metric ($w_i \\in [0.10, 1.0]$) | Weighted Mean ± SD | 95% CI ($n_{\\text{eff}}$) | Weighted Median [IQR] | Min - Max |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        w_col = df_1["vessel_weight"] if "vessel_weight" in df_1.columns else []
        for label, col, signed, dec in specs:
            vals = df_1[col] if col in df_1.columns else []
            m_sd, ci, iqr, rng = strain_analysis.calc_strain_stats_row(vals, is_signed=signed, decimals=dec)
            unw_lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
            wm_sd, wci, wiqr, wrng, _, _ = strain_analysis.calc_weighted_strain_stats(vals, w_col, is_signed=signed, decimals=dec)
            w_lines.append(f"| **{label}** | {wm_sd} | {wci} | {wiqr} | {wrng} |")

        # Compute key correlation pairs
        corr_pairs = [
            ("Baseline $\\text{MD}_{\\text{TP1}}$ vs. Log-Jacobian $\\ln\\det(J)$", "mean_md_tp1", "mean_log_jacobian"),
            ("Longitudinal $\\Delta\\text{MD}$ vs. Log-Jacobian $\\ln\\det(J)$", "delta_md", "mean_log_jacobian"),
            ("Baseline $\\text{FA}_{\\text{TP1}}$ vs. Log-Jacobian $\\ln\\det(J)$", "mean_fa_tp1", "mean_log_jacobian"),
            ("Baseline $\\text{FA}_{\\text{TP1}}$ vs. Cross-Sectional Anisotropy $\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert$", "mean_fa_tp1", "anisotropy_index"),
            ("Baseline $\\text{FA}_{\\text{TP1}}$ vs. Transverse Dilation $\\epsilon_{\\text{cross}}$", "mean_fa_tp1", "mean_eps_transverse"),
            ("Baseline $\\text{FA}_{\\text{TP1}}$ vs. Radial Collinearity $\\vert\\cos\\alpha\\vert$", "mean_fa_tp1", "mean_radial_alignment_cos"),
        ]
        corr_lines = [
            "| Correlation Pair (TP1 Vessels) | $N$ | Pearson $r$ ($p$-value) | Spearman $\\rho$ ($p$-value) |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for clabel, cx, cy in corr_pairs:
            if cx in df_1.columns and cy in df_1.columns:
                x = df_1[cx].to_numpy(dtype=float)
                y = df_1[cy].to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                n_ok = int(np.sum(ok))
                if n_ok >= 5 and np.var(x[ok]) > 1e-12 and np.var(y[ok]) > 1e-12:
                    r_v, p_r = stats.pearsonr(x[ok], y[ok])
                    rho_v, p_s = stats.spearmanr(x[ok], y[ok])
                    corr_lines.append(f"| **{clabel}** | {n_ok} | $r={r_v:+.3f}$ ($p={p_r:.4f}$) | $\\rho={rho_v:+.3f}$ ($p={p_s:.4f}$) |")
                else:
                    corr_lines.append(f"| **{clabel}** | {n_ok} | - | - |")

        report_md = f"""# 7T MRI ePVS DTI Microstructure & Strain Coupling Report: Subject {context.subject_id} ({context.modality})

## 1. Full-Lumen DTI Diffusivity, Anisotropy & 3D Vector Alignment (Unweighted)
{chr(10).join(unw_lines)}

## 2. Volume- & Length-Weighted DTI & Vector Alignment Statistics
{chr(10).join(w_lines)}

## 3. Microstructural-Biomechanical Correlation Summary
{chr(10).join(corr_lines)}
"""
        out_path = Path(context.out_subj_dir) / "subject_dti_analysis_report.md"
        out_path.write_text(report_md, encoding="utf-8")
        return report_md

    def generate_cohort_summary(
        self,
        cohort_results: list[dict],
        cohort_out_dir: Path | str,
        aggregation_mode: str = "both",
    ) -> str:
        df_cohort = pd.DataFrame(cohort_results)
        if len(df_cohort) == 0 or "tp1_dti_mean_cos_gamma" not in df_cohort.columns:
            return ""

        cohort_out_dir = Path(cohort_out_dir)
        parent_dir = cohort_out_dir.parent
        mod_str = str(df_cohort["modality"].iloc[0]) if "modality" in df_cohort.columns else config.DEFAULT_MODALITY

        # Pool all PVS object-level DTI CSVs across subjects
        pooled_dfs = []
        subj_corr_rows = []
        for r in cohort_results:
            sid = r.get("subject_id")
            if not sid:
                continue
            f_csv = parent_dir / str(sid) / "pvs_dti_metrics_summary.csv"
            if f_csv.is_file() and f_csv.stat().st_size > 0:
                df_s = pd.read_csv(f_csv)
                pooled_dfs.append(df_s)
                df_s1 = df_s[df_s["timepoint_source"] == "tp1"]
                n_v = len(df_s1)

                def _fmt_r(col_x, col_y):
                    if n_v < 5 or col_x not in df_s1.columns or col_y not in df_s1.columns:
                        return "-"
                    x = df_s1[col_x].to_numpy(dtype=float)
                    y = df_s1[col_y].to_numpy(dtype=float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    if np.sum(ok) < 5 or np.var(x[ok]) <= 1e-12 or np.var(y[ok]) <= 1e-12:
                        return "-"
                    rv, pv = stats.pearsonr(x[ok], y[ok])
                    p_s = "<0.001" if pv < 0.001 else f"{pv:.3f}"
                    return f"{rv:+.3f} ({p_s})"

                subj_corr_rows.append(
                    f"| {sid} | {n_v} | {_fmt_r('mean_md_tp1', 'mean_log_jacobian')} | "
                    f"{_fmt_r('delta_md', 'mean_log_jacobian')} | "
                    f"{_fmt_r('mean_fa_tp1', 'mean_log_jacobian')} | "
                    f"{_fmt_r('delta_fa', 'mean_log_jacobian')} |"
                )

        df_micro = pd.concat(pooled_dfs, ignore_index=True) if pooled_dfs else pd.DataFrame(columns=DTI_CSV_COLS)
        df_micro_tp1 = df_micro[df_micro["timepoint_source"] == "tp1"].copy() if len(df_micro) > 0 else pd.DataFrame(columns=DTI_CSV_COLS)

        def _build_macro_table(is_weighted: bool) -> str:
            pref = "tp1_dti_wmean" if is_weighted else "tp1_dti_mean"
            specs = [
                ("Baseline $\\text{MD}_{\\text{TP1}}$ ($\\text{mm}^2/\\text{s}$)", f"{pref}_md_tp1", False, 6),
                ("Follow-Up $\\text{MD}_{\\text{TP2}}$ ($\\text{mm}^2/\\text{s}$)", f"{pref}_md_tp2", False, 6),
                ("Longitudinal $\\Delta\\text{MD}$ ($\\text{mm}^2/\\text{s}$)", f"{pref}_delta_md", True, 6),
                ("Baseline $\\text{FA}_{\\text{TP1}}$", f"{pref}_fa_tp1", False, 4),
                ("Follow-Up $\\text{FA}_{\\text{TP2}}$", f"{pref}_fa_tp2", False, 4),
                ("Longitudinal $\\Delta\\text{FA}$", f"{pref}_delta_fa", True, 4),
                ("3D Strain-to-Diffusion $\\vert\\cos\\gamma\\vert$", f"{pref}_cos_gamma", False, 4),
                ("Axial Tangent-to-Diffusion $\\vert\\cos\\delta\\vert$", f"{pref}_tangent_cos", False, 4),
            ]
            hdr = "Weighted Subject Macro" if is_weighted else "Unweighted Subject Macro"
            lines = [
                f"| {hdr} Metric (TP1 Vessels) | Mean ± SD | 95% CI | Median [IQR] | Min - Max |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            for label, col, signed, dec in specs:
                vals = df_cohort[col] if col in df_cohort.columns else []
                m_sd, ci, iqr, rng = strain_analysis.calc_strain_stats_row(vals, is_signed=signed, decimals=dec)
                lines.append(f"| **{label}** | {m_sd} | {ci} | {iqr} | {rng} |")
            return "\n".join(lines)

        def _build_dti_null_table(is_weighted: bool) -> str:
            pref = "tp1_dti_wmean" if is_weighted else "tp1_dti_mean"
            specs = [
                ("3D Strain-to-Diffusion ($\\vert\\cos\\gamma\\vert$)", f"{pref}_cos_gamma", 0.5, "$0.5000$", 4),
                ("Axial Tangent-to-Diffusion ($\\vert\\cos\\delta\\vert$)", f"{pref}_tangent_cos", 0.5, "$0.5000$", 4),
            ]
            lines = [
                "| DTI Alignment Metric | Null ($\\mu_0$) | Observed Mean ± SD | $t$-stat | $p_t$ | $p_W$ (Wilcoxon) | Cohen's $d$ |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
            for lbl, col, mu0, mu0_str, dec in specs:
                if col in df_cohort.columns:
                    res = strain_analysis.calc_null_hypothesis_stats(df_cohort[col], mu0=mu0)
                    lines.append(strain_analysis._fmt_null_row(lbl, mu0, mu0_str, res, dec=dec))
            return "\n".join(lines)

        micro_corr_pairs = [
            ("PVS Object $\\text{MD}_{\\text{TP1}}$ vs. $\\ln\\det(J)$", "mean_md_tp1", "mean_log_jacobian"),
            ("PVS Object $\\text{MD}_{\\text{TP2}}$ vs. $\\ln\\det(J)$", "mean_md_tp2", "mean_log_jacobian"),
            ("PVS Object $\\Delta\\text{MD}$ vs. $\\ln\\det(J)$", "delta_md", "mean_log_jacobian"),
            ("PVS Object $\\text{FA}_{\\text{TP1}}$ vs. $\\ln\\det(J)$", "mean_fa_tp1", "mean_log_jacobian"),
            ("PVS Object $\\text{FA}_{\\text{TP2}}$ vs. $\\ln\\det(J)$", "mean_fa_tp2", "mean_log_jacobian"),
            ("PVS Object $\\Delta\\text{FA}$ vs. $\\ln\\det(J)$", "delta_fa", "mean_log_jacobian"),
            ("PVS Object $\\text{FA}_{\\text{TP1}}$ vs. Anisotropy $\\vert\\epsilon_{\\perp,1}-\\epsilon_{\\perp,2}\\vert$", "mean_fa_tp1", "anisotropy_index"),
            ("PVS Object $\\text{FA}_{\\text{TP1}}$ vs. Radial Collinearity $\\vert\\cos\\alpha\\vert$", "mean_fa_tp1", "mean_radial_alignment_cos"),
        ]
        micro_corr_lines = [
            "| Pooled Cohort PVS Object-Wise Correlation Pair (Micro) | $N_{\\text{vessels}}$ | Pearson $r$ ($p$-value) | Spearman $\\rho$ ($p$-value) |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for clabel, cx, cy in micro_corr_pairs:
            if len(df_micro_tp1) >= 5 and cx in df_micro_tp1.columns and cy in df_micro_tp1.columns:
                x = df_micro_tp1[cx].to_numpy(dtype=float)
                y = df_micro_tp1[cy].to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                n_ok = int(np.sum(ok))
                if n_ok >= 5 and np.var(x[ok]) > 1e-12 and np.var(y[ok]) > 1e-12:
                    r_v, p_r = stats.pearsonr(x[ok], y[ok])
                    rho_v, p_s = stats.spearmanr(x[ok], y[ok])
                    micro_corr_lines.append(
                        f"| **{clabel}** | {n_ok} | $r={r_v:+.3f}$ ($p={p_r:.4e}$) | $\\rho={rho_v:+.3f}$ ($p={p_s:.4e}$) |"
                    )
                else:
                    micro_corr_lines.append(f"| **{clabel}** | {n_ok} | - | - |")

        report_md = f"""# 7T MRI ePVS DTI Microstructure & Strain Coupling: Cohort Summary ({mod_str})

**Total Analyzed Subjects:** {len(df_cohort)} | **Total Pooled TP1 PVS Objects:** {len(df_micro_tp1)}

## 1A. Cohort Subject-Level (Macro, Unweighted) DTI & 3D Vector Alignment Summary
{_build_macro_table(is_weighted=False)}

## 1B. Cohort Subject-Level (Macro, Weighted $w_i$) DTI & 3D Vector Alignment Summary
{_build_macro_table(is_weighted=True)}

## 2. Cohort Statistical Null-Hypothesis Analysis (vs. 3D Random Axis Null $\\mu_0 = 0.500$)

### Unweighted Subject Means
{_build_dti_null_table(is_weighted=False)}

### Weighted Subject Means ($w_i$)
{_build_dti_null_table(is_weighted=True)}

## 3. Cohort Pooled PVS Object-Wise (Micro) Correlation Summary
{chr(10).join(micro_corr_lines)}

## 4. Subject-Wise Within-Brain PVS Object Correlation Breakdown ($r$ and $p$-value)

| Subject ID | TP1 Vessels | $\\text{{MD}}_{{\\text{{TP1}}}}$ vs. $\\ln\\det(J)$ | $\\Delta\\text{{MD}}$ vs. $\\ln\\det(J)$ | $\\text{{FA}}_{{\\text{{TP1}}}}$ vs. $\\ln\\det(J)$ | $\\Delta\\text{{FA}}$ vs. $\\ln\\det(J)$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(subj_corr_rows)}
"""
        out_path = cohort_out_dir / "cohort_dti_analysis_report.md"
        out_path.write_text(report_md, encoding="utf-8")
        return report_md

    def generate_plots(
        self,
        context: SubjectContext | None,
        cohort_results: list[dict] | None,
        images_dir: Path | str,
        is_cohort: bool = False,
    ) -> list[Path]:
        if not is_cohort and (context is None or not context.with_dti):
            return []
        images_dir = Path(images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

        return plots_dti.generate_all_dti_plots(
            context=context,
            cohort_results=cohort_results,
            images_dir=images_dir,
            is_cohort=is_cohort,
        )