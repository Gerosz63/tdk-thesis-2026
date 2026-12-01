"""
================================================================================
7T MRI ePVS Deformation Pipeline: Biomechanics & Strain Decomposition
================================================================================
Ingests ANTs registration fields (converting ITK LPS+ vector/tensor bases to
NIfTI RAS+ world coordinates), and projects configurable continuum strain tensors
(Biot Stretch U - I, Eulerian Biot I - V^-1, Green-Lagrange, Eulerian-Almansi,
Hencky Logarithmic, or Infinitesimal) onto centerline Bishop frames and full 3D
vessel lumen geometry with:
  1. Unsigned in-plane radial spoke collinearity |cos(alpha)| in [0, 1].
  2. 3D strain-to-cross-sectional-plane alignment cos(beta) in [0, 1].
================================================================================
"""

from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import src.config as config
from src.config import StrainTensorType
from src.data_models import BranchSegment


class DeformationFieldManager:
    """Manages continuous trilinear sampling of ANTs Jacobian tensors, displacement fields, and log-Jacobian maps."""

    def __init__(
        self,
        jacobian_path: Path | str,
        displacement_path: Path | str,
        mask_shape: tuple,
        affine: np.ndarray,
        log_jac_data: np.ndarray | None = None,
    ):
        self.affine = affine
        self.inv_affine = np.linalg.inv(affine)
        self.shape = mask_shape
        self.jacobian_data = None
        self.displacement_data = None
        self.log_jac_data = log_jac_data

        jacobian_path = Path(jacobian_path)
        displacement_path = Path(displacement_path)

        if not jacobian_path.is_file():
            raise FileNotFoundError(
                f"[!] CRITICAL ERROR: Real Jacobian file not found at: '{jacobian_path}'. "
                "Execution terminated to ensure only real MRI deformation data is analyzed."
            )

        print(f"[*] Loading Jacobian Tensor Field: {jacobian_path}")
        jac_nii = nib.load(jacobian_path)
        data_jac = np.array(jac_nii.dataobj, dtype=np.float64, copy=True)
        if data_jac.ndim == 5 and data_jac.shape[3] == 1 and data_jac.shape[4] == 9:
            data_jac = data_jac.reshape(data_jac.shape[0], data_jac.shape[1], data_jac.shape[2], 3, 3)
        elif data_jac.ndim == 4 and data_jac.shape[3] == 9:
            data_jac = data_jac.reshape(data_jac.shape[0], data_jac.shape[1], data_jac.shape[2], 3, 3)
        elif data_jac.ndim != 5 or data_jac.shape[3:] != (3, 3):
            raise ValueError(
                f"[!] CRITICAL ERROR: Jacobian tensor field has unexpected shape {data_jac.shape}. "
                "Expected 3x3 tensor at each voxel."
            )

        # Convert ANTs/ITK LPS+ physical tensor basis to NIfTI RAS+ world basis: J_RAS = F @ J_LPS @ F
        # where F = diag(-1, -1, +1) flips the X-Z and Y-Z off-diagonal shear signs.
        data_jac[..., 0, 2] *= -1.0
        data_jac[..., 2, 0] *= -1.0
        data_jac[..., 1, 2] *= -1.0
        data_jac[..., 2, 1] *= -1.0

        self.jacobian_data = data_jac
        print(f"[+] Real Jacobian field loaded and aligned to RAS+ world basis: {self.jacobian_data.shape}")

        if not displacement_path.is_file():
            raise FileNotFoundError(
                f"[!] CRITICAL ERROR: Real Displacement field not found at: '{displacement_path}'. "
                "Execution terminated to ensure only real MRI deformation data is analyzed."
            )

        print(f"[*] Loading Displacement Vector Field: {displacement_path}")
        disp_nii = nib.load(displacement_path)
        data_disp = np.array(disp_nii.dataobj, dtype=np.float64, copy=True)
        if data_disp.ndim == 5 and data_disp.shape[3] == 1 and data_disp.shape[4] == 3:
            data_disp = data_disp.squeeze(axis=3)
        elif data_disp.ndim != 4 or data_disp.shape[3] != 3:
            raise ValueError(
                f"[!] CRITICAL ERROR: Displacement vector field has unexpected shape {data_disp.shape}. "
                "Expected 3-component vector at each voxel."
            )

        # Convert ANTs/ITK LPS+ displacement vector components to NIfTI RAS+ world basis: u_RAS = F @ u_LPS
        data_disp[..., 0] *= -1.0
        data_disp[..., 1] *= -1.0

        self.displacement_data = data_disp
        print(f"[+] Real Displacement field loaded and aligned to RAS+ world basis: {self.displacement_data.shape}")

    def _compute_trilinear_weights(self, world_pts: np.ndarray):
        """Computes grid indices and trilinear interpolation weights for an (N, 3) world coordinate array."""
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

        xd = x - x0
        yd = y - y0
        zd = z - z0

        w = (
            (1.0 - xd) * (1.0 - yd) * (1.0 - zd),
            (1.0 - xd) * (1.0 - yd) * zd,
            (1.0 - xd) * yd * (1.0 - zd),
            (1.0 - xd) * yd * zd,
            xd * (1.0 - yd) * (1.0 - zd),
            xd * (1.0 - yd) * zd,
            xd * yd * (1.0 - zd),
            xd * yd * zd,
        )
        return (x0, y0, z0, x1, y1, z1), w

    def sample_deformation_at_world(self, world_pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Samples ANTs Jacobian tensor J and displacement vector at a single world coordinate (mm)."""
        J_b, disp_b = self.sample_deformation_batch_at_world(np.asarray(world_pt, dtype=float).reshape(1, 3))
        return J_b[0], disp_b[0]

    def sample_deformation_batch_at_world(self, world_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized sub-voxel trilinear interpolation of ANTs Jacobian tensors and displacement vectors."""
        n_pts = len(world_pts)
        if n_pts == 0:
            return np.empty((0, 3, 3), dtype=float), np.empty((0, 3), dtype=float)

        (x0, y0, z0, x1, y1, z1), (w000, w001, w010, w011, w100, w101, w110, w111) = (
            self._compute_trilinear_weights(world_pts)
        )

        J_batch = (
            w000[:, None, None] * self.jacobian_data[x0, y0, z0]
            + w001[:, None, None] * self.jacobian_data[x0, y0, z1]
            + w010[:, None, None] * self.jacobian_data[x0, y1, z0]
            + w011[:, None, None] * self.jacobian_data[x0, y1, z1]
            + w100[:, None, None] * self.jacobian_data[x1, y0, z0]
            + w101[:, None, None] * self.jacobian_data[x1, y0, z1]
            + w110[:, None, None] * self.jacobian_data[x1, y1, z0]
            + w111[:, None, None] * self.jacobian_data[x1, y1, z1]
        )
        disp_batch = (
            w000[:, None] * self.displacement_data[x0, y0, z0]
            + w001[:, None] * self.displacement_data[x0, y0, z1]
            + w010[:, None] * self.displacement_data[x0, y1, z0]
            + w011[:, None] * self.displacement_data[x0, y1, z1]
            + w100[:, None] * self.displacement_data[x1, y0, z0]
            + w101[:, None] * self.displacement_data[x1, y0, z1]
            + w110[:, None] * self.displacement_data[x1, y1, z0]
            + w111[:, None] * self.displacement_data[x1, y1, z1]
        )
        return J_batch, disp_batch

    def sample_log_jac_batch_at_world(self, world_pts: np.ndarray, J_fallback: np.ndarray | None = None) -> np.ndarray:
        """Vectorized sub-voxel trilinear interpolation of the scalar ANTs log-Jacobian field."""
        n_pts = len(world_pts)
        if n_pts == 0:
            return np.empty(0, dtype=float)

        if self.log_jac_data is None:
            if J_fallback is not None:
                return np.log(np.maximum(1e-12, np.linalg.det(J_fallback)))
            J_b, _ = self.sample_deformation_batch_at_world(world_pts)
            return np.log(np.maximum(1e-12, np.linalg.det(J_b)))

        (x0, y0, z0, x1, y1, z1), (w000, w001, w010, w011, w100, w101, w110, w111) = (
            self._compute_trilinear_weights(world_pts)
        )
        lj = self.log_jac_data
        return (
            w000 * lj[x0, y0, z0]
            + w001 * lj[x0, y0, z1]
            + w010 * lj[x0, y1, z0]
            + w011 * lj[x0, y1, z1]
            + w100 * lj[x1, y0, z0]
            + w101 * lj[x1, y0, z1]
            + w110 * lj[x1, y1, z0]
            + w111 * lj[x1, y1, z1]
        )


def compute_green_lagrange_strain(J: np.ndarray) -> np.ndarray:
    """Computes Lagrangian Green-Lagrange strain tensor E = 0.5 * (J^T * J - I_3)."""
    if J.ndim == 3:
        return 0.5 * (np.swapaxes(J, 1, 2) @ J - np.eye(3)[None, :, :])
    return 0.5 * (J.T @ J - np.eye(3))


def compute_eulerian_almansi_strain(J: np.ndarray) -> np.ndarray:
    """Computes Spatial Eulerian-Almansi strain tensor e = 0.5 * (I_3 - J^-T * J^-1)."""
    J_inv = np.linalg.inv(J)
    if J.ndim == 3:
        return 0.5 * (np.eye(3)[None, :, :] - np.swapaxes(J_inv, 1, 2) @ J_inv)
    return 0.5 * (np.eye(3) - J_inv.T @ J_inv)


def compute_strain_tensor(
    J: np.ndarray,
    tensor_type: StrainTensorType | str = config.DEFAULT_TP1_STRAIN_TENSOR,
) -> np.ndarray:
    """Unified dispatcher for continuum mechanics strain tensors given deformation gradient J."""
    t_type = StrainTensorType(tensor_type)
    if t_type == StrainTensorType.GREEN_LAGRANGE:
        return compute_green_lagrange_strain(J)
    if t_type == StrainTensorType.EULERIAN_ALMANSI:
        return compute_eulerian_almansi_strain(J)
    if t_type == StrainTensorType.INFINITESIMAL:
        if J.ndim == 3:
            return 0.5 * (J + np.swapaxes(J, 1, 2)) - np.eye(3)[None, :, :]
        return 0.5 * (J + J.T) - np.eye(3)

    if t_type == StrainTensorType.EULERIAN_BIOT_STRETCH:
        # e_Biot = I_3 - V^-1 = I_3 - sqrtm(J^-T J^-1)
        J_inv = np.linalg.inv(J)
        B_inv = np.swapaxes(J_inv, 1, 2) @ J_inv if J.ndim == 3 else (J_inv.T @ J_inv)
        eigvals, eigvecs = np.linalg.eigh(B_inv)
        eigvals = np.maximum(eigvals, 1e-12)
        diag_eb = 1.0 - np.sqrt(eigvals)
        if J.ndim == 3:
            return np.einsum("nij,nj,nkj->nik", eigvecs, diag_eb, eigvecs)
        return eigvecs @ np.diag(diag_eb) @ eigvecs.T

    # Spectral decomposition of Right Cauchy-Green tensor C = J^T J for Biot Stretch or Hencky Logarithmic
    C = np.swapaxes(J, 1, 2) @ J if J.ndim == 3 else (J.T @ J)
    eigvals, eigvecs = np.linalg.eigh(C)
    eigvals = np.maximum(eigvals, 1e-12)

    if t_type == StrainTensorType.BIOT_STRETCH:
        # E_Biot = U - I_3 = sqrtm(J^T J) - I_3 (Direct physical stretch ΔL / L1)
        diag_b = np.sqrt(eigvals) - 1.0
        if J.ndim == 3:
            return np.einsum("nij,nj,nkj->nik", eigvecs, diag_b, eigvecs)
        return eigvecs @ np.diag(diag_b) @ eigvecs.T

    if t_type == StrainTensorType.HENCKY_LOGARITHMIC:
        # H = 0.5 * ln(C) = ln(U)
        diag_h = 0.5 * np.log(eigvals)
        if J.ndim == 3:
            return np.einsum("nij,nj,nkj->nik", eigvecs, diag_h, eigvecs)
        return eigvecs @ np.diag(diag_h) @ eigvecs.T

    raise ValueError(f"[!] Unsupported StrainTensorType: {tensor_type}")


def _sample_strain_and_jacobian_tensors(
    world_pts: np.ndarray,
    field_manager: DeformationFieldManager,
    tensor_type: StrainTensorType | str = config.DEFAULT_TP1_STRAIN_TENSOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Samples deformation gradient J, the requested strain tensor, and log(det J)."""
    if len(world_pts) == 0:
        return np.empty((0, 3, 3)), np.empty((0, 3, 3)), np.empty(0)

    t_type = StrainTensorType(tensor_type)
    if t_type in (StrainTensorType.EULERIAN_ALMANSI, StrainTensorType.EULERIAN_BIOT_STRETCH):
        # Pullback deformed TP2 coordinates to reference material coordinates: X1 = x2 - u(x2)
        _, disp_at_x2 = field_manager.sample_deformation_batch_at_world(world_pts)
        sample_pts = world_pts - disp_at_x2
    else:
        sample_pts = world_pts

    J_batch, _ = field_manager.sample_deformation_batch_at_world(sample_pts)
    strain_batch = compute_strain_tensor(J_batch, tensor_type=t_type)
    log_jac_batch = field_manager.sample_log_jac_batch_at_world(sample_pts, J_fallback=J_batch)

    return strain_batch, J_batch, log_jac_batch


def compute_branch_directional_strains(
    spline_pts: np.ndarray,
    tangents: np.ndarray,
    norm1: np.ndarray,
    norm2: np.ndarray,
    field_manager: DeformationFieldManager,
    tensor_type: StrainTensorType | str = config.DEFAULT_TP1_STRAIN_TENSOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decomposes strain along the spline into axial and principal transverse orthogonal vectors."""
    M = len(spline_pts)
    if M < 2 or len(tangents) != M or len(norm1) != M or len(norm2) != M:
        return (
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty((0, 3)),
            np.empty((0, 3)),
            np.empty((0, 3)),
        )

    E_batch, _, _ = _sample_strain_and_jacobian_tensors(
        spline_pts, field_manager, tensor_type=tensor_type
    )

    # Vectorized axial strain: t_hat^T @ E @ t_hat
    eps_axial = np.einsum("mi,mij,mj->m", tangents, E_batch, tangents)
    v_ax = eps_axial[:, None] * tangents

    # Vectorized 2x2 transverse principal strain eigendecomposition
    N_mat = np.stack([norm1, norm2], axis=-1)  # (M, 3, 2)
    E_trans = np.swapaxes(N_mat, 1, 2) @ E_batch @ N_mat  # (M, 2, 2)
    eigvals, eigvecs = np.linalg.eigh(E_trans)

    eps_perp1 = eigvals[:, 1]
    eps_perp2 = eigvals[:, 0]
    dir1 = np.einsum("mik,mk->mi", N_mat, eigvecs[:, :, 1])
    dir2 = np.einsum("mik,mk->mi", N_mat, eigvecs[:, :, 0])

    v_p1 = eps_perp1[:, None] * dir1
    v_p2 = eps_perp2[:, None] * dir2

    return eps_axial, eps_perp1, eps_perp2, v_ax, v_p1, v_p2


def _interp_empty_stations(station_vals: np.ndarray, station_counts: np.ndarray, fallback_vals: np.ndarray | None = None) -> np.ndarray:
    """Linearly interpolates stations that had 0 assigned voxels across populated stations."""
    M = len(station_vals)
    valid = (station_counts > 0) & np.isfinite(station_vals)
    if np.all(valid):
        return station_vals
    if not np.any(valid):
        return fallback_vals.copy() if fallback_vals is not None else np.zeros(M)
    x_all = np.arange(M, dtype=float)
    return np.interp(x_all, x_all[valid], station_vals[valid])


def evaluate_component_full_lumen_strains(
    lumen_pts_world: np.ndarray,
    branches_init: list[dict],
    field_manager: DeformationFieldManager,
    tensor_type: StrainTensorType | str = config.DEFAULT_TP1_STRAIN_TENSOR,
) -> tuple[list[dict], dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates directional strains across ALL 3D lumen voxels of the PVS component using Option J-A

    junction tie-breaking, computing:
      - In-plane radial spoke collinearity: |cos(alpha)| = |s_perp . r_hat| / ||s_perp|| in [0, 1]
      - 3D cross-sectional plane alignment: cos(beta) = ||s_perp|| / ||s_3D|| in [0, 1], where s_3D = E @ r_hat.

    Returns:
        enriched_branches: List of branch dicts with branch-level means and 32-station profiles.
        vessel_voxel_means: Dict of direct unweighted averages across all 3D lumen voxels of the vessel.
        lumen_rel_vec: (N_lumen, 3) combined intrinsic deformation vectors.
        lumen_radial_vec: (N_lumen, 3) radial deformation vectors.
        lumen_axial_vec: (N_lumen, 3) axial deformation vectors.
        lumen_cos_alpha: (N_lumen,) unsigned radial strain collinearity |cos(alpha)| in [0, 1].
        lumen_cos_beta: (N_lumen,) 3D strain-to-cross-sectional-plane alignment cos(beta) in [0, 1].
    """
    n_lumen = len(lumen_pts_world)
    lumen_rel_vec = np.zeros((n_lumen, 3))
    lumen_radial_vec = np.zeros((n_lumen, 3))
    lumen_axial_vec = np.zeros((n_lumen, 3))
    lumen_cos_alpha = np.full(n_lumen, np.nan)
    lumen_cos_beta = np.full(n_lumen, np.nan)

    empty_vessel_means = {
        "mean_eps_axial": 0.0,
        "mean_eps_perp1": 0.0,
        "mean_eps_perp2": 0.0,
        "mean_eps_transverse": 0.0,
        "anisotropy_index": 0.0,
        "volumetric_strain_trE": 0.0,
        "jacobian_volumetric_strain": 0.0,
        "mean_log_jacobian": 0.0,
        "mean_radial_alignment_cos": float("nan"),
        "mean_plane_alignment_cos": float("nan"),
        "mean_abs_eps_axial": 0.0,
        "mean_l2_eps_cross": 0.0,
        "mean_shear_ax_tr": 0.0,
        "mean_pct_axial_energy": float("nan"),
        "mean_pct_cross_energy": float("nan"),
        "mean_pct_shear_energy": float("nan"),
        "mean_shear_rtheta": float("nan"),
        "mean_shear_rt": float("nan"),
        "mean_circularity_ratio": float("nan"),
        "mean_radial_symmetry_ratio": float("nan"),
    }

    if not branches_init or n_lumen == 0:
        return [], empty_vessel_means, lumen_rel_vec, lumen_radial_vec, lumen_axial_vec, lumen_cos_alpha, lumen_cos_beta

    flat_pts = []
    flat_tangents = []
    flat_n1 = []
    flat_n2 = []
    flat_b_pos = []
    flat_m_pos = []

    for b_pos, b_data in enumerate(branches_init):
        M = len(b_data["spline_pts"])
        flat_pts.append(b_data["spline_pts"])
        flat_tangents.append(b_data["tangents"])
        flat_n1.append(b_data["norm1"])
        flat_n2.append(b_data["norm2"])
        flat_b_pos.append(np.full(M, b_pos, dtype=int)) # branch positions
        flat_m_pos.append(np.arange(M, dtype=int)) # position inside the branch

    all_pts = np.vstack(flat_pts)
    all_tangents = np.vstack(flat_tangents)
    all_n1 = np.vstack(flat_n1)
    all_n2 = np.vstack(flat_n2)
    all_b_pos = np.concatenate(flat_b_pos)
    all_m_pos = np.concatenate(flat_m_pos)

    total_spline_pts = len(all_pts)
    kdtree = cKDTree(all_pts)
    k_query = min(max(2, len(branches_init) * 2), total_spline_pts) # k
    dists, idxs = kdtree.query(lumen_pts_world, k=k_query) # (N, k)

    if k_query == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Option J-A Tie-Breaking at Shared Junction Nodes:
    d_min = dists[:, 0:1]
    tied_mask = dists <= (d_min + 1e-3)
    r_cand = lumen_pts_world[:, None, :] - all_pts[idxs]
    ax_proj = np.abs(np.einsum("nki,nki->nk", r_cand, all_tangents[idxs]))
    ax_proj_masked = np.where(tied_mask, ax_proj, np.inf)
    best_k = np.argmin(ax_proj_masked, axis=1)
    best_s = idxs[np.arange(n_lumen), best_k]

    vox_b_pos = all_b_pos[best_s]
    vox_m_pos = all_m_pos[best_s]

    c_pt = all_pts[best_s]
    t_hat = all_tangents[best_s]
    n1_hat = all_n1[best_s]
    n2_hat = all_n2[best_s]

    E_batch, J_batch, vox_log_jac = _sample_strain_and_jacobian_tensors(
        lumen_pts_world, field_manager, tensor_type=tensor_type
    )
    vox_jac_vol_strain = np.linalg.det(J_batch) - 1.0

    # 1. Axial strain at all lumen voxels
    vox_e_ax = np.einsum("ni,nij,nj->n", t_hat, E_batch, t_hat)

    # 2. Principal transverse strains in the matched cross-sectional plane (n1_hat, n2_hat)
    N_mat = np.stack([n1_hat, n2_hat], axis=-1)  # (N_lumen, 3, 2)
    E_trans = np.swapaxes(N_mat, 1, 2) @ E_batch @ N_mat  # (N_lumen, 2, 2)
    eigvals, eigvecs = np.linalg.eigh(E_trans)

    vox_e_p1 = eigvals[:, 1]
    vox_e_p2 = eigvals[:, 0]
    d1_hat = np.einsum("nik,nk->ni", N_mat, eigvecs[:, :, 1])
    d2_hat = np.einsum("nik,nk->ni", N_mat, eigvecs[:, :, 0])

    # L2 Deformation Energy Share (0-100%, zero opposite-sign cancellation),
    # Deformed Cross-Sectional Circularity (1 + e_p2)/(1 + e_p1), and
    # cale-Free Transverse Symmetry Ratio 2*e_p1*e_p2 / (e_p1^2 + e_p2^2)
    vox_abs_e_ax = np.abs(vox_e_ax)
    vox_l2_e_cross = np.sqrt((vox_e_p1 ** 2) + (vox_e_p2 ** 2))

    # Out-of-plane axial-transverse shear components in the Bishop frame (basis-invariant norm)
    vox_e_tn1 = np.einsum("ni,nij,nj->n", t_hat, E_batch, n1_hat)
    vox_e_tn2 = np.einsum("ni,nij,nj->n", t_hat, E_batch, n2_hat)
    vox_shear_sq = 2.0 * ((vox_e_tn1 ** 2) + (vox_e_tn2 ** 2))
    vox_shear_ax_tr = np.sqrt(vox_shear_sq)

    frob_sq = (vox_e_ax ** 2) + ((vox_e_p1 ** 2) + (vox_e_p2 ** 2)) + vox_shear_sq
    valid_frob = frob_sq > 1e-18
    vox_pct_ax = np.full(n_lumen, np.nan, dtype=float)
    vox_pct_cr = np.full(n_lumen, np.nan, dtype=float)
    vox_pct_sh = np.full(n_lumen, np.nan, dtype=float)
    vox_pct_ax[valid_frob] = ((vox_e_ax[valid_frob] ** 2) / frob_sq[valid_frob]) * 100.0
    vox_pct_cr[valid_frob] = (((vox_e_p1[valid_frob] ** 2) + (vox_e_p2[valid_frob] ** 2)) / frob_sq[valid_frob]) * 100.0
    vox_pct_sh[valid_frob] = (vox_shear_sq[valid_frob] / frob_sq[valid_frob]) * 100.0

    # Deformed Cross-Sectional Circularity (1 + e_p2)/(1 + e_p1) & Scale-Free Transverse Symmetry Ratio
    lam1 = 1.0 + vox_e_p1
    lam2 = 1.0 + vox_e_p2
    valid_lam = (lam1 > 1e-6) & (lam2 > 0.0)
    vox_circ_ratio = np.full(n_lumen, np.nan, dtype=float)
    vox_circ_ratio[valid_lam] = np.clip(lam2[valid_lam] / lam1[valid_lam], 0.0, 1.0)

    trans_sq = (vox_e_p1 ** 2) + (vox_e_p2 ** 2)
    valid_tsq = trans_sq > 1e-18
    vox_rad_sym = np.full(n_lumen, np.nan, dtype=float)
    vox_rad_sym[valid_tsq] = np.clip(
        (2.0 * vox_e_p1[valid_tsq] * vox_e_p2[valid_tsq]) / trans_sq[valid_tsq], -1.0, 1.0
    )

    # 3. Outward radial spoke r_hat, in-plane |cos(alpha)|, and 3D plane alignment cos(beta)
    r_vec = lumen_pts_world - c_pt
    v1_perp = r_vec - np.sum(r_vec * t_hat, axis=1, keepdims=True) * t_hat
    norm_v1 = np.linalg.norm(v1_perp, axis=1)

    off_axis = norm_v1 >= 1e-4
    r_hat = np.zeros_like(v1_perp)

    vox_shear_rtheta = np.full(n_lumen, np.nan)
    vox_shear_rt = np.full(n_lumen, np.nan)

    if np.any(off_axis):
        r_hat[off_axis] = v1_perp[off_axis] / norm_v1[off_axis, None]
        r_off = r_hat[off_axis]
        E_off = E_batch[off_axis]
        t_off = t_hat[off_axis]

        # Full 3D strain vector acting on the radial spoke: s_3D = E @ r_hat
        s_3d = np.einsum("nij,nj->ni", E_off, r_off)
        norm_s3d = np.linalg.norm(s_3d, axis=1)

        # Projection of s_3D onto the cross-sectional plane (orthogonal to t_hat): s_perp = s_3D - (s_3D . t_hat) t_hat
        s_ax_proj = np.sum(s_3d * t_off, axis=1, keepdims=True)
        s_perp = s_3d - s_ax_proj * t_off
        norm_sperp = np.linalg.norm(s_perp, axis=1)

        off_indices = np.where(off_axis)[0]

        # cos(beta) = ||s_perp|| / ||s_3D|| in [0, 1] (angle between 3D strain vector and cross-sectional plane)
        valid_3d = norm_s3d > 1e-12
        if np.any(valid_3d):
            cos_b = np.clip(norm_sperp[valid_3d] / norm_s3d[valid_3d], 0.0, 1.0)
            lumen_cos_beta[off_indices[valid_3d]] = cos_b

        # |cos(alpha)| = |s_perp . r_hat| / ||s_perp|| in [0, 1] (in-plane radial spoke collinearity)
        valid_perp = norm_sperp > 1e-12
        if np.any(valid_perp):
            cos_a = np.clip(
                np.abs(np.sum(s_perp[valid_perp] * r_off[valid_perp], axis=1)) / norm_sperp[valid_perp],
                0.0,
                1.0,
            )
            lumen_cos_alpha[off_indices[valid_perp]] = cos_a

        theta_off = np.cross(t_off, r_off)
        theta_off /= np.maximum(np.linalg.norm(theta_off, axis=1, keepdims=True), 1e-12)
        vox_shear_rtheta[off_indices] = np.abs(np.einsum("ni,nij,nj->n", theta_off, E_off, r_off))
        vox_shear_rt[off_indices] = np.abs(np.einsum("ni,nij,nj->n", t_off, E_off, r_off))

    on_axis = ~off_axis
    if np.any(on_axis):
        t_on = t_hat[on_axis]
        aux = np.where(
            np.abs(t_on[:, 2:3]) < 0.9,
            np.array([[0.0, 0.0, 1.0]]),
            np.array([[0.0, 1.0, 0.0]]),
        )
        r_on = np.cross(t_on, aux)
        r_on /= np.maximum(np.linalg.norm(r_on, axis=1, keepdims=True), 1e-12)
        r_hat[on_axis] = r_on

    e_rad = np.einsum("ni,nij,nj->n", r_hat, E_batch, r_hat)
    lumen_radial_vec = e_rad[:, None] * r_hat
    lumen_axial_vec = vox_e_ax[:, None] * t_hat
    lumen_rel_vec = lumen_radial_vec + lumen_axial_vec

    # Direct unweighted averages over all 3D lumen voxels of the entire PVS vessel
    v_eax = float(np.mean(vox_e_ax))
    v_ep1 = float(np.mean(vox_e_p1))
    v_ep2 = float(np.mean(vox_e_p2))
    v_etr = v_ep1 + v_ep2
    v_aniso = float(np.mean(np.abs(vox_e_p1 - vox_e_p2)))
    v_tre = v_eax + v_etr
    v_jac_vol = float(np.mean(vox_jac_vol_strain))
    v_log_jac = float(np.mean(vox_log_jac))

    valid_lumen_cos_a = lumen_cos_alpha[np.isfinite(lumen_cos_alpha)]
    v_cos_a = float(np.mean(valid_lumen_cos_a)) if len(valid_lumen_cos_a) > 0 else float("nan")

    valid_lumen_cos_b = lumen_cos_beta[np.isfinite(lumen_cos_beta)]
    v_cos_b = float(np.mean(valid_lumen_cos_b)) if len(valid_lumen_cos_b) > 0 else float("nan")

    def _nanmean_safe(arr):
        ok = np.isfinite(arr)
        return float(np.mean(arr[ok])) if np.any(ok) else float("nan")

    vessel_voxel_means = {
        "mean_eps_axial": v_eax,
        "mean_eps_perp1": v_ep1,
        "mean_eps_perp2": v_ep2,
        "mean_eps_transverse": v_etr,
        "anisotropy_index": v_aniso,
        "volumetric_strain_trE": v_tre,
        "jacobian_volumetric_strain": v_jac_vol,
        "mean_log_jacobian": v_log_jac,
        "mean_radial_alignment_cos": v_cos_a,
        "mean_plane_alignment_cos": v_cos_b,
        "mean_pct_axial_energy": _nanmean_safe(vox_pct_ax),
        "mean_pct_cross_energy": _nanmean_safe(vox_pct_cr),
        "mean_circularity_ratio": _nanmean_safe(vox_circ_ratio),
        "mean_radial_symmetry_ratio": _nanmean_safe(vox_rad_sym),
        "mean_abs_eps_axial": float(np.mean(vox_abs_e_ax)),
        "mean_l2_eps_cross": float(np.mean(vox_l2_e_cross)),
        "mean_shear_ax_tr": float(np.mean(vox_shear_ax_tr)),
        "mean_pct_axial_energy": _nanmean_safe(vox_pct_ax),
        "mean_pct_cross_energy": _nanmean_safe(vox_pct_cr),
        "mean_pct_shear_energy": _nanmean_safe(vox_pct_sh),
        "mean_shear_rtheta": _nanmean_safe(vox_shear_rtheta),
        "mean_shear_rt": _nanmean_safe(vox_shear_rt),
        "mean_circularity_ratio": _nanmean_safe(vox_circ_ratio),
        "mean_radial_symmetry_ratio": _nanmean_safe(vox_rad_sym),
    }

    enriched_branches = []
    for b_pos, b_data in enumerate(branches_init):
        spline_pts = b_data["spline_pts"]
        tangents = b_data["tangents"]
        norm1 = b_data["norm1"]
        norm2 = b_data["norm2"]
        M = len(spline_pts)

        fb_ax, fb_p1, fb_p2, fb_vax, fb_vp1, fb_vp2 = compute_branch_directional_strains(
            spline_pts, tangents, norm1, norm2, field_manager, tensor_type=tensor_type
        )

        b_mask = vox_b_pos == b_pos
        b_vox_count = int(np.sum(b_mask))

        if b_vox_count > 0:
            m_ax = float(np.mean(vox_e_ax[b_mask]))
            m_p1 = float(np.mean(vox_e_p1[b_mask]))
            m_p2 = float(np.mean(vox_e_p2[b_mask]))
            m_jac_vol = float(np.mean(vox_jac_vol_strain[b_mask]))
            m_log_jac = float(np.mean(vox_log_jac[b_mask]))

            b_cos_a_vals = lumen_cos_alpha[b_mask]
            valid_cos_a = b_cos_a_vals[np.isfinite(b_cos_a_vals)]
            m_cos_a = float(np.mean(valid_cos_a)) if len(valid_cos_a) > 0 else float("nan")

            b_cos_b_vals = lumen_cos_beta[b_mask]
            valid_cos_b = b_cos_b_vals[np.isfinite(b_cos_b_vals)]
            m_cos_b = float(np.mean(valid_cos_b)) if len(valid_cos_b) > 0 else float("nan")

            b_pct_ax_vals = vox_pct_ax[b_mask]
            b_pct_cr_vals = vox_pct_cr[b_mask]
            m_pct_ax = _nanmean_safe(b_pct_ax_vals)
            m_pct_cr = _nanmean_safe(b_pct_cr_vals)
            m_circ = _nanmean_safe(vox_circ_ratio[b_mask])
            m_rsym = _nanmean_safe(vox_rad_sym[b_mask])


            st_ax = np.zeros(M, dtype=float)
            st_p1 = np.zeros(M, dtype=float)
            st_p2 = np.zeros(M, dtype=float)
            st_cos_a = np.full(M, np.nan, dtype=float)
            st_cos_b = np.full(M, np.nan, dtype=float)
            st_cnt = np.zeros(M, dtype=int)
            st_cos_a_cnt = np.zeros(M, dtype=int)
            st_cos_b_cnt = np.zeros(M, dtype=int)
            st_pct_ax = np.full(M, np.nan, dtype=float)
            st_pct_cr = np.full(M, np.nan, dtype=float)
            st_pct_cnt = np.zeros(M, dtype=int)

            b_stations = vox_m_pos[b_mask]
            b_eax = vox_e_ax[b_mask]
            b_ep1 = vox_e_p1[b_mask]
            b_ep2 = vox_e_p2[b_mask]

            b_abs_ax = vox_abs_e_ax[b_mask]
            b_l2_cr = vox_l2_e_cross[b_mask]
            b_sh = vox_shear_ax_tr[b_mask]
            b_pa = vox_pct_ax[b_mask]
            b_pc = vox_pct_cr[b_mask]
            b_ps = vox_pct_sh[b_mask]
            b_srth = vox_shear_rtheta[b_mask]
            b_srt = vox_shear_rt[b_mask]

            st_abs_ax = np.zeros(M, dtype=float)
            st_l2_cr = np.zeros(M, dtype=float)
            st_sh = np.zeros(M, dtype=float)
            st_pct_ax = np.full(M, np.nan, dtype=float)
            st_pct_cr = np.full(M, np.nan, dtype=float)
            st_pct_sh = np.full(M, np.nan, dtype=float)
            st_sh_rtheta = np.full(M, np.nan, dtype=float)
            st_sh_rt = np.full(M, np.nan, dtype=float)
            st_pct_cnt = np.zeros(M, dtype=int)
            st_rth_cnt = np.zeros(M, dtype=int)

            for m in range(M):
                m_sel = b_stations == m
                c_m = int(np.sum(m_sel))
                st_cnt[m] = c_m
                if c_m > 0:
                    st_ax[m] = float(np.mean(b_eax[m_sel]))
                    st_p1[m] = float(np.mean(b_ep1[m_sel]))
                    st_p2[m] = float(np.mean(b_ep2[m_sel]))

                    m_ca_arr = b_cos_a_vals[m_sel]
                    m_ca_ok = m_ca_arr[np.isfinite(m_ca_arr)]
                    if len(m_ca_ok) > 0:
                        st_cos_a[m] = float(np.mean(m_ca_ok))
                        st_cos_a_cnt[m] = len(m_ca_ok)

                    m_cb_arr = b_cos_b_vals[m_sel]
                    m_cb_ok = m_cb_arr[np.isfinite(m_cb_arr)]
                    if len(m_cb_ok) > 0:
                        st_cos_b[m] = float(np.mean(m_cb_ok))
                        st_cos_b_cnt[m] = len(m_cb_ok)

                    m_pa_ok = b_pct_ax_vals[m_sel][np.isfinite(b_pct_ax_vals[m_sel])]
                    m_pc_ok = b_pct_cr_vals[m_sel][np.isfinite(b_pct_cr_vals[m_sel])]
                    if len(m_pa_ok) > 0:
                        st_pct_ax[m] = float(np.mean(m_pa_ok))
                        st_pct_cr[m] = float(np.mean(m_pc_ok))
                        st_pct_cnt[m] = len(m_pa_ok)

                    st_abs_ax[m] = float(np.mean(b_abs_ax[m_sel]))
                    st_l2_cr[m] = float(np.mean(b_l2_cr[m_sel]))
                    st_sh[m] = float(np.mean(b_sh[m_sel]))
                    ok_p = np.isfinite(b_pa[m_sel])
                    if np.any(ok_p):
                        st_pct_ax[m] = float(np.mean(b_pa[m_sel][ok_p]))
                        st_pct_cr[m] = float(np.mean(b_pc[m_sel][ok_p]))
                        st_pct_sh[m] = float(np.mean(b_ps[m_sel][ok_p]))
                        st_pct_cnt[m] = int(np.sum(ok_p))
                    ok_rth = np.isfinite(b_srth[m_sel])
                    if np.any(ok_rth):
                        st_sh_rtheta[m] = float(np.mean(b_srth[m_sel][ok_rth]))
                        st_sh_rt[m] = float(np.mean(b_srt[m_sel][ok_rth]))
                        st_rth_cnt[m] = int(np.sum(ok_rth))

            st_ax = _interp_empty_stations(st_ax, st_cnt, fb_ax)
            st_p1 = _interp_empty_stations(st_p1, st_cnt, fb_p1)
            st_p2 = _interp_empty_stations(st_p2, st_cnt, fb_p2)
            if np.any(st_cos_a_cnt > 0):
                st_cos_a = _interp_empty_stations(st_cos_a, st_cos_a_cnt)
            if np.any(st_cos_b_cnt > 0):
                st_cos_b = _interp_empty_stations(st_cos_b, st_cos_b_cnt)
            if np.any(st_pct_cnt > 0):
                st_pct_ax = _interp_empty_stations(st_pct_ax, st_pct_cnt)
                st_pct_cr = _interp_empty_stations(st_pct_cr, st_pct_cnt)

            st_abs_ax = _interp_empty_stations(st_abs_ax, st_cnt, np.abs(fb_ax))
            st_l2_cr = _interp_empty_stations(st_l2_cr, st_cnt, np.sqrt(fb_p1**2 + fb_p2**2))
            st_sh = _interp_empty_stations(st_sh, st_cnt, np.zeros(M))
            if np.any(st_pct_cnt > 0):
                st_pct_ax = _interp_empty_stations(st_pct_ax, st_pct_cnt)
                st_pct_cr = _interp_empty_stations(st_pct_cr, st_pct_cnt)
                st_pct_sh = _interp_empty_stations(st_pct_sh, st_pct_cnt)
            if np.any(st_rth_cnt > 0):
                st_sh_rtheta = _interp_empty_stations(st_sh_rtheta, st_rth_cnt)
                st_sh_rt = _interp_empty_stations(st_sh_rt, st_rth_cnt)
            
        else:
            _, fb_J, fb_lj = _sample_strain_and_jacobian_tensors(
                spline_pts, field_manager, tensor_type=tensor_type
            )
            m_ax = float(np.mean(fb_ax)) if len(fb_ax) > 0 else 0.0
            m_p1 = float(np.mean(fb_p1)) if len(fb_p1) > 0 else 0.0
            m_p2 = float(np.mean(fb_p2)) if len(fb_p2) > 0 else 0.0
            m_jac_vol = float(np.mean(np.linalg.det(fb_J) - 1.0)) if len(fb_J) > 0 else 0.0
            m_log_jac = float(np.mean(fb_lj)) if len(fb_lj) > 0 else 0.0
            m_cos_a = float("nan")
            m_cos_b = float("nan")
            st_ax, st_p1, st_p2 = fb_ax, fb_p1, fb_p2
            st_cos_a = np.full(M, np.nan, dtype=float)
            st_cos_b = np.full(M, np.nan, dtype=float)
            fb_sq = fb_ax ** 2 + fb_p1 ** 2 + fb_p2 ** 2
            st_pct_ax = np.where(fb_sq > 1e-18, (fb_ax ** 2 / np.maximum(fb_sq, 1e-18)) * 100.0, np.nan)
            st_pct_cr = np.where(fb_sq > 1e-18, ((fb_p1 ** 2 + fb_p2 ** 2) / np.maximum(fb_sq, 1e-18)) * 100.0, np.nan)
            m_pct_ax = _nanmean_safe(st_pct_ax)
            m_pct_cr = _nanmean_safe(st_pct_cr)
            m_circ = float("nan")
            m_rsym = float("nan")

        enriched = dict(b_data)
        enriched.update({
            "lumen_voxel_count": b_vox_count,
            "mean_eps_axial": m_ax,
            "mean_eps_perp1": m_p1,
            "mean_eps_perp2": m_p2,
            "mean_jacobian_vol_strain": m_jac_vol,
            "mean_log_jacobian": m_log_jac,
            "mean_radial_alignment_cos": m_cos_a,
            "mean_plane_alignment_cos": m_cos_b,
            "e_ax": st_ax,
            "e_p1": st_p1,
            "e_p2": st_p2,
            "rad_align_cos_profile": st_cos_a,
            "plane_align_cos_profile": st_cos_b,
            "v_ax": fb_vax,
            "v_p1": fb_vp1,
            "v_p2": fb_vp2,
            "mean_pct_axial_energy": m_pct_ax,
            "mean_pct_cross_energy": m_pct_cr,
            "mean_circularity_ratio": m_circ,
            "mean_radial_symmetry_ratio": m_rsym,
            "pct_ax_profile": st_pct_ax,
            "pct_cr_profile": st_pct_cr,
            "mean_abs_eps_axial": float(np.mean(b_abs_ax)) if b_vox_count > 0 else float(np.mean(np.abs(fb_ax))),
            "mean_l2_eps_cross": float(np.mean(b_l2_cr)) if b_vox_count > 0 else float(np.mean(np.sqrt(fb_p1**2 + fb_p2**2))),
            "mean_shear_ax_tr": float(np.mean(b_sh)) if b_vox_count > 0 else 0.0,
            "mean_pct_axial_energy": _nanmean_safe(b_pa) if b_vox_count > 0 else float("nan"),
            "mean_pct_cross_energy": _nanmean_safe(b_pc) if b_vox_count > 0 else float("nan"),
            "mean_pct_shear_energy": _nanmean_safe(b_ps) if b_vox_count > 0 else float("nan"),
            "mean_shear_rtheta": _nanmean_safe(b_srth) if b_vox_count > 0 else float("nan"),
            "mean_shear_rt": _nanmean_safe(b_srt) if b_vox_count > 0 else float("nan"),
            "abs_e_ax_profile": st_abs_ax if b_vox_count > 0 else np.abs(fb_ax),
            "l2_e_cross_profile": st_l2_cr if b_vox_count > 0 else np.sqrt(fb_p1**2 + fb_p2**2),
            "e_shear_profile": st_sh if b_vox_count > 0 else np.zeros(M),
            "pct_ax_profile": st_pct_ax if b_vox_count > 0 else np.full(M, np.nan),
            "pct_cr_profile": st_pct_cr if b_vox_count > 0 else np.full(M, np.nan),
            "pct_sh_profile": st_pct_sh if b_vox_count > 0 else np.full(M, np.nan),
            "shear_rtheta_profile": st_sh_rtheta if b_vox_count > 0 else np.full(M, np.nan),
            "shear_rt_profile": st_sh_rt if b_vox_count > 0 else np.full(M, np.nan),
        })
        enriched_branches.append(enriched)

    return (
        enriched_branches,
        vessel_voxel_means,
        lumen_rel_vec,
        lumen_radial_vec,
        lumen_axial_vec,
        lumen_cos_alpha,
        lumen_cos_beta,
    )


def compute_lumen_intrinsic_deformation(
    lumen_pts_world: np.ndarray,
    branches: list[BranchSegment],
    field_manager: DeformationFieldManager,
    tensor_type: StrainTensorType | str = config.DEFAULT_TP1_STRAIN_TENSOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backwards-compatible wrapper projecting strain onto local vessel geometry."""
    branches_init = [
        {
            "b_idx": b.branch_id,
            "path_nodes": b.node_indices,
            "spline_pts": b.spline_curve_world,
            "tangents": b.tangents,
            "norm1": b.bishop_normals_1,
            "norm2": b.bishop_normals_2,
            "b_len": b.length_mm,
        }
        for b in branches
        if len(b.spline_curve_world) >= 2
    ]
    _, _, l_rel, l_rad, l_ax, _, _ = evaluate_component_full_lumen_strains(
        lumen_pts_world, branches_init, field_manager, tensor_type=tensor_type
    )
    return l_rel, l_rad, l_ax