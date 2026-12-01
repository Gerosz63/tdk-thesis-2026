"""
================================================================================
7T MRI ePVS Deformation Pipeline: 3D Discrete & Differential Geometry
================================================================================
Contains algorithms for unified component extraction, topological thinning,
cycle pruning, line-of-sight EDT refinement with continuous sub-voxel radius
evaluation, multi-branch decomposition, centripetal B-splines, and Bishop
parallel transport frames.
================================================================================
"""

from concurrent.futures import ThreadPoolExecutor
import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import splev, splprep
from skimage.morphology import skeletonize


def voxel_to_world(pts_ijk: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Converts discrete voxel indices (I, J, K) to continuous physical world coordinates (mm, RAS+)."""
    if len(pts_ijk) == 0:
        return np.empty((0, 3))
    homog = np.hstack([pts_ijk, np.ones((pts_ijk.shape[0], 1))])
    return (affine @ homog.T).T[:, :3]


def _skeletonize_single_component(
    task: tuple[int, tuple[slice, ...], np.ndarray, int],
) -> tuple[tuple[slice, ...], np.ndarray, int, np.ndarray] | None:
    """Worker function that skeletonizes a single isolated 3D component sub-volume."""
    comp_idx, sl, labeled_raw, min_skeleton_nodes = task
    c_local = labeled_raw[sl] == comp_idx
    v_count = int(np.sum(c_local))
    if v_count == 0:
        return None

    pad_w = 1
    c_pad = np.pad(c_local, pad_w, mode="constant", constant_values=False)
    skel_pad = skeletonize(c_pad)
    skel_local = skel_pad[pad_w:-pad_w, pad_w:-pad_w, pad_w:-pad_w]
    skel_pts_local = np.argwhere(skel_local)

    return sl, c_local, v_count, skel_pts_local


def extract_and_skeletonize_components(
    mask_vol: np.ndarray,
    min_skeleton_nodes: int = 2,
    num_workers: int = 1,
) -> tuple[np.ndarray, int, list[dict]]:
    """Labels 26-connected components, performs 3D topological skeletonization in parallel,

    and filters sub-resolution noise while maintaining deterministic component IDs.

    Returns:
        labeled_valid: 3D int32 array where each valid vessel has a sequential ID (1..N).
        noise_count: Number of sub-resolution components pruned.
        valid_components: List of dicts with pre-computed slices, masks, and skeleton nodes.
    """
    struct_26 = ndi.generate_binary_structure(3, 3)
    labeled_raw, num_features = ndi.label(mask_vol > 0, structure=struct_26)

    if num_features == 0:
        return np.zeros_like(mask_vol, dtype=np.int32), 0, []

    slices = ndi.find_objects(labeled_raw)
    labeled_valid = np.zeros_like(mask_vol, dtype=np.int32)
    valid_components = []
    noise_count = 0
    valid_id = 1

    tasks = [
        (comp_idx, sl, labeled_raw, min_skeleton_nodes)
        for comp_idx, sl in enumerate(slices, start=1)
        if sl is not None
    ]

    if num_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(_skeletonize_single_component, tasks))
    else:
        results = [_skeletonize_single_component(t) for t in tasks]

    for res in results:
        if res is None:
            continue
        sl, c_local, v_count, skel_pts_local = res
        if len(skel_pts_local) < min_skeleton_nodes:
            noise_count += 1
            continue

        labeled_valid[sl][c_local] = valid_id
        valid_components.append({
            "comp_id": valid_id,
            "slice": sl,
            "c_local": c_local,
            "v_count": v_count,
            "skel_pts_local": skel_pts_local,
        })
        valid_id += 1

    return labeled_valid, noise_count, valid_components


def build_skeleton_graph(skel_ijk: np.ndarray) -> tuple[nx.Graph, dict[tuple, int]]:
    """Builds a 26-connected spatial adjacency graph from 3D skeleton voxel coordinates."""
    coords_set = {tuple(pt): idx for idx, pt in enumerate(skel_ijk)}
    G = nx.Graph()
    for idx, pt in enumerate(skel_ijk):
        G.add_node(idx, ijk=pt)

    offsets = [
        np.array([dx, dy, dz])
        for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    for idx, pt in enumerate(skel_ijk):
        for off in offsets:
            neighbor = tuple(pt + off)
            if neighbor in coords_set and coords_set[neighbor] > idx:
                G.add_edge(idx, coords_set[neighbor])
    return G, coords_set


def resolve_cycles_selectively_via_chords(
    G: nx.Graph, skel_pts_local: np.ndarray, comp_mask_local: np.ndarray
) -> nx.Graph:
    """Cuts spurious loops inside solid masses while preserving true anatomical loops enclosing parenchyma."""
    G_clean = G.copy()
    try:
        cycles = nx.cycle_basis(G_clean)
    except Exception:
        return G_clean

    pad = 2
    padded_mask = np.pad(comp_mask_local, pad, mode="constant", constant_values=0)
    edt_padded = ndi.distance_transform_edt(padded_mask)

    for cycle in cycles:
        if len(cycle) < 3:
            continue

        cycle_pts = skel_pts_local[cycle] + pad
        centroid = np.mean(cycle_pts, axis=0)

        is_spurious_circle = True
        n_nodes = len(cycle)

        for i in range(n_nodes):
            for j in range(i + 2, n_nodes):
                if i == 0 and j == n_nodes - 1:
                    continue
                p_start = cycle_pts[i]
                p_end = cycle_pts[j]
                steps = max(5, int(np.linalg.norm(p_end - p_start) * 2))
                ray_pts = np.round(p_start[None, :] + np.linspace(0, 1, steps)[:, None] * (p_end - p_start)).astype(int)
                samples = padded_mask[ray_pts[:, 0], ray_pts[:, 1], ray_pts[:, 2]]

                if np.any(samples == 0):
                    is_spurious_circle = False
                    break
            if not is_spurious_circle:
                break

        if is_spurious_circle:
            for pt in cycle_pts:
                steps = max(4, int(np.linalg.norm(pt - centroid) * 2))
                ray_pts = np.round(centroid[None, :] + np.linspace(0, 1, steps)[:, None] * (pt - centroid)).astype(int)
                samples = padded_mask[ray_pts[:, 0], ray_pts[:, 1], ray_pts[:, 2]]
                if np.any(samples == 0):
                    is_spurious_circle = False
                    break

        if is_spurious_circle:
            cycle_edges = list(zip(cycle, cycle[1:] + [cycle[0]]))
            edge_edts = []
            for u, v in cycle_edges:
                u_pt = skel_pts_local[u] + pad
                v_pt = skel_pts_local[v] + pad
                mean_edt = 0.5 * (edt_padded[u_pt[0], u_pt[1], u_pt[2]] + edt_padded[v_pt[0], v_pt[1], v_pt[2]])
                edge_edts.append(mean_edt)

            min_idx = int(np.argmin(edge_edts))
            cut_edge = cycle_edges[min_idx]
            if G_clean.has_edge(cut_edge[0], cut_edge[1]):
                G_clean.remove_edge(cut_edge[0], cut_edge[1])

    return G_clean


def prune_terminal_hooks(
    G: nx.Graph, world_coords: np.ndarray, cos_thresh: float
) -> tuple[nx.Graph, list[np.ndarray]]:
    """Excises spurious stepped-rasterization hooks bending sharper than the threshold angle."""
    G_pruned = G.copy()
    excised = []
    endpoints = [n for n, deg in G_pruned.degree() if deg == 1]

    for ep in endpoints:
        if G_pruned.number_of_nodes() <= 2:
            break
        if ep not in G_pruned:
            continue
        neighbors = list(G_pruned.neighbors(ep))
        if not neighbors:
            continue
        v1 = neighbors[0]
        v1_neighbors = [n for n in G_pruned.neighbors(v1) if n != ep]
        if not v1_neighbors:
            continue

        p0, p1 = world_coords[ep], world_coords[v1]
        d_term = p0 - p1
        norm_term = np.linalg.norm(d_term)
        if norm_term < 1e-6:
            continue

        cos_angles = []
        for v2 in v1_neighbors:
            p2 = world_coords[v2]
            d_body = p1 - p2
            norm_body = np.linalg.norm(d_body)
            if norm_body >= 1e-6:
                cos_angles.append(float(np.dot(d_term, d_body) / (norm_term * norm_body)))

        if cos_angles and max(cos_angles) < cos_thresh:
            excised.append(np.array([p1, p0]))
            G_pruned.remove_node(ep)

    return G_pruned, excised


def compute_edt_centroids(
    comp_mask_local: np.ndarray,
    skel_pts_local: np.ndarray,
    G_pruned: nx.Graph,
    offset: np.ndarray,
    affine: np.ndarray,
    spacing: tuple,
    search_radius: int = 2,
) -> tuple[np.ndarray, float]:
    """Applies Line-of-Sight EDT centroid refinement and transverse-only endpoint projection,

    and computes the continuous sub-voxel radius from the refined centroid to the nearest
    background voxel center in physical millimeters (Audit Point +9).
    """
    pad = search_radius + 1
    padded_mask = np.pad(comp_mask_local, pad, mode="constant", constant_values=0)
    spacing_arr = np.asarray(spacing, dtype=float)
    isolated_edt = ndi.distance_transform_edt(padded_mask, sampling=spacing_arr)
    inv_affine = np.linalg.inv(affine)

    # Pre-extract background voxel coordinates in padded space for exact sub-voxel radius calculation
    bg_coords_pad = np.argwhere(padded_mask == 0).astype(float)

    refined_world = []
    sampled_radii = []
    step_fractions = np.linspace(0.0, 1.0, max(4, search_radius * 2))
    r_range = np.arange(-search_radius, search_radius + 1)
    grid_di, grid_dj, grid_dk = np.meshgrid(r_range, r_range, r_range, indexing="ij")
    offsets = np.stack([grid_di.ravel(), grid_dj.ravel(), grid_dk.ravel()], axis=1)

    for idx, pt in enumerate(skel_pts_local):
        p_orig_world = voxel_to_world(np.array([pt + offset]), affine)[0]

        if idx not in G_pruned:
            refined_world.append(p_orig_world)
            continue

        center_pad = pt + pad
        pi, pj, pk = center_pad

        rays = center_pad[None, None, :] + offsets[:, None, :] * step_fractions[None, :, None]
        rays_idx = np.round(rays).astype(int)
        mask_samples = padded_mask[rays_idx[:, :, 0], rays_idx[:, :, 1], rays_idx[:, :, 2]]
        is_visible = np.all(mask_samples == 1, axis=1).reshape((2 * search_radius + 1,) * 3)

        patch_edt = isolated_edt[
            pi - search_radius : pi + search_radius + 1,
            pj - search_radius : pj + search_radius + 1,
            pk - search_radius : pk + search_radius + 1,
        ].copy()
        patch_edt[~is_visible] = 0.0
        total_w = np.sum(patch_edt)

        p_final_world = p_orig_world
        c_pad_subvoxel = center_pad.astype(float)

        if total_w > 0:
            grid_i, grid_j, grid_k = np.mgrid[
                pi - search_radius : pi + search_radius + 1,
                pj - search_radius : pj + search_radius + 1,
                pk - search_radius : pk + search_radius + 1,
            ]
            ci_pad = float(np.sum(grid_i * patch_edt) / total_w)
            cj_pad = float(np.sum(grid_j * patch_edt) / total_w)
            ck_pad = float(np.sum(grid_k * patch_edt) / total_w)
            c_pad_subvoxel = np.array([ci_pad, cj_pad, ck_pad], dtype=float)

            ci_glob = (ci_pad - pad) + offset[0]
            cj_glob = (cj_pad - pad) + offset[1]
            ck_glob = (ck_pad - pad) + offset[2]
            p_com_world = voxel_to_world(np.array([[ci_glob, cj_glob, ck_glob]]), affine)[0]
            p_final_world = p_com_world

            delta_p = p_com_world - p_orig_world
            if G_pruned.degree(idx) == 1:
                neighbors = list(G_pruned.neighbors(idx))
                if neighbors:
                    neighbor_pt = skel_pts_local[neighbors[0]] + offset
                    p_neighbor_world = voxel_to_world(np.array([neighbor_pt]), affine)[0]
                    t_dir = p_orig_world - p_neighbor_world
                    norm_t = float(np.linalg.norm(t_dir))
                    if norm_t > 1e-5:
                        t_hat = t_dir / norm_t
                        axial_shift = float(np.dot(delta_p, t_hat))
                        if axial_shift < 0.0:
                            p_final_world = p_orig_world + (delta_p - axial_shift * t_hat)
                            vox_glob = (inv_affine @ np.append(p_final_world, 1.0))[:3]
                            c_pad_subvoxel = (vox_glob - offset) + pad

        refined_world.append(p_final_world)

        # Continuous sub-voxel Euclidean distance from refined centroid c_pad_subvoxel to nearest background voxel
        if len(bg_coords_pad) > 0:
            diff_mm = (bg_coords_pad - c_pad_subvoxel[None, :]) * spacing_arr[None, :]
            local_radius = float(np.sqrt(np.min(np.sum(diff_mm ** 2, axis=1))))
        else:
            local_radius = float(isolated_edt[pi, pj, pk])
        sampled_radii.append(local_radius)

    mean_radius = float(np.mean(sampled_radii)) if sampled_radii else 0.0
    return np.array(refined_world), mean_radius


def decompose_graph_into_branches(G: nx.Graph, coords_world: np.ndarray) -> list[list[int]]:
    """Decomposes a pruned skeleton graph into branch node chains between endpoints and junctions."""
    if G.number_of_nodes() < 2:
        return []

    branch_paths = []
    visited_edges = set()
    special_nodes = {n for n, deg in G.degree() if deg != 2}

    if not special_nodes:
        cycle = nx.cycle_basis(G)
        if cycle:
            return [cycle[0] + [cycle[0][0]]]
        return []

    for start_node in special_nodes:
        for nbr in G.neighbors(start_node):
            edge = tuple(sorted((start_node, nbr)))
            if edge in visited_edges:
                continue

            path = [start_node, nbr]
            visited_edges.add(edge)
            curr = nbr
            prev = start_node

            while G.degree(curr) == 2:
                next_nbrs = [n for n in G.neighbors(curr) if n != prev]
                if not next_nbrs:
                    break
                nxt = next_nbrs[0]
                edge_step = tuple(sorted((curr, nxt)))
                visited_edges.add(edge_step)
                path.append(nxt)
                prev, curr = curr, nxt
                if curr in special_nodes:
                    break

            if len(path) >= 2:
                branch_paths.append(path)

    return branch_paths


def construct_bishop_frame(curve_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates a Rotation-Minimizing Bishop Frame along a 3D space curve without twist singularities."""
    N = len(curve_pts)
    if N < 2:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))

    diffs = np.gradient(curve_pts, axis=0)
    tangent_norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    if np.all(tangent_norms < 1e-7):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))

    tangents = diffs / np.maximum(tangent_norms, 1e-8)
    normals_1 = np.zeros_like(tangents)
    normals_2 = np.zeros_like(tangents)

    t0 = tangents[0]
    seed = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n1_0 = np.cross(t0, seed)
    norm_n1_0 = np.linalg.norm(n1_0)
    if norm_n1_0 < 1e-7:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))

    n1_0 /= norm_n1_0
    normals_1[0] = n1_0
    normals_2[0] = np.cross(t0, n1_0)

    for i in range(N - 1):
        ti, tip1 = tangents[i], tangents[i + 1]
        axis = np.cross(ti, tip1)
        axis_norm = np.linalg.norm(axis)

        if axis_norm < 1e-7:
            normals_1[i + 1] = normals_1[i]
            normals_2[i + 1] = normals_2[i]
        else:
            axis_unit = axis / axis_norm
            angle = np.arccos(np.clip(np.dot(ti, tip1), -1.0, 1.0))

            cos_a, sin_a = np.cos(angle), np.sin(angle)
            v = normals_1[i]
            n1_rot = v * cos_a + np.cross(axis_unit, v) * sin_a + axis_unit * np.dot(axis_unit, v) * (1.0 - cos_a)
            n1_rot -= np.dot(n1_rot, tip1) * tip1
            n1_rot /= np.linalg.norm(n1_rot)

            normals_1[i + 1] = n1_rot
            normals_2[i + 1] = np.cross(tip1, n1_rot)

    return tangents, normals_1, normals_2


def fit_continuous_spline(ordered_pts: np.ndarray, num_eval: int) -> np.ndarray:
    """Fits an interpolating 3D centripetal B-spline without corner-cutting or ringing artifacts."""
    if len(ordered_pts) < 2:
        return np.empty((0, 3))

    diffs = np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)
    mask = np.ones(len(ordered_pts), dtype=bool)
    mask[1:] = diffs > 1e-4
    clean = ordered_pts[mask]
    N = len(clean)

    if N < 2:
        return np.empty((0, 3))

    dists = np.linalg.norm(np.diff(clean, axis=0), axis=1)
    total_arc_len = float(np.sum(dists))
    if total_arc_len < 1e-4:
        return np.empty((0, 3))

    if N <= 3:
        alphas = np.linspace(0, 1, num_eval)
        return clean[0][None, :] + alphas[:, None] * (clean[-1] - clean[0])[None, :]

    chord = np.zeros(N)
    chord[1:] = np.cumsum(np.sqrt(dists))
    total_len = chord[-1]
    if total_len < 1e-5:
        return np.empty((0, 3))

    u = chord / total_len
    k = min(3, N - 1)
    try:
        tck, _ = splprep(clean.T, u=u, s=0.0, k=k)
        u_fine = np.linspace(0, 1, num_eval)
        spline_eval = np.column_stack(splev(u_fine, tck))
        if np.sum(np.linalg.norm(np.diff(spline_eval, axis=0), axis=1)) < 1e-4:
            alphas = np.linspace(0, 1, num_eval)
            return clean[0][None, :] + alphas[:, None] * (clean[-1] - clean[0])[None, :]
        return spline_eval
    except Exception:
        t_orig = np.linspace(0, 1, N)
        t_fine = np.linspace(0, 1, num_eval)
        return np.column_stack([np.interp(t_fine, t_orig, clean[:, d]) for d in range(3)])