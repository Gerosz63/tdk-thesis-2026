"""
================================================================================
7T MRI ePVS Deformation Pipeline: Data Schemas & Dataclasses
================================================================================
Defines strict data contracts for vessel branches, components, and tensor arrays.
================================================================================
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class BranchSegment:
    """Represents an unbranched segment of an ePVS between two topological vertices."""
    branch_id: int
    node_indices: list[int]
    spline_curve_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    tangents: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    bishop_normals_1: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    bishop_normals_2: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    eps_axial: np.ndarray = field(default_factory=lambda: np.empty(0))
    eps_perp1: np.ndarray = field(default_factory=lambda: np.empty(0))
    eps_perp2: np.ndarray = field(default_factory=lambda: np.empty(0))
    radial_alignment_cos: np.ndarray = field(default_factory=lambda: np.empty(0))
    plane_alignment_cos: np.ndarray = field(default_factory=lambda: np.empty(0))
    v_axial_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    v_perp1_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    v_perp2_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    length_mm: float = 0.0
    lumen_voxel_count: int = 0
    mean_radial_alignment_cos: float = float("nan")
    mean_plane_alignment_cos: float = float("nan")
    mean_jacobian_vol_strain: float = 0.0
    mean_log_jacobian: float = 0.0


@dataclass
class BranchedPVSComponent:
    """Represents a complete 3D connected component of enlarged perivascular space."""
    comp_id: int
    voxel_count: int
    volume_mm3: float
    is_valid: bool = False
    has_branches: bool = False
    raw_nodes_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    raw_edges: list = field(default_factory=list)
    pruned_nodes_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    pruned_edges: list = field(default_factory=list)
    excised_hooks_world: list = field(default_factory=list)
    edt_nodes_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    edt_edges: list = field(default_factory=list)
    branches: list[BranchSegment] = field(default_factory=list)
    lumen_voxel_pts_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    lumen_voxel_rel_vec_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    lumen_voxel_radial_vec_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    lumen_voxel_axial_vec_world: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    lumen_voxel_cos_alpha: np.ndarray = field(default_factory=lambda: np.empty(0))
    lumen_voxel_cos_beta: np.ndarray = field(default_factory=lambda: np.empty(0))
    mean_radius_mm: float = 0.0
    total_length_mm: float = 0.0
    bounds_world: np.ndarray = field(default_factory=lambda: np.zeros(6))