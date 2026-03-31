"""Utilities for extracting contact regions from colored meshes and
computing contact / penetration losses between two meshes.

Contact meshes use per-vertex colors to mark contactable regions:
  - **Red** (R>180, G<120, B<120) = right-hand contact region
  - **Green** (G>180, R<120, B<120) = left-hand contact region

The red regions on the human and object mesh should attract each other,
and the green regions on the human and object mesh should attract each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import trimesh


def _simplify_mesh_with_open3d(
    mesh: trimesh.Trimesh,
    target_faces: int,
) -> trimesh.Trimesh:
    """Fallback mesh decimation when trimesh's fast_simplification extra is absent."""
    import open3d as o3d

    o3d_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        triangles=o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
    )
    simplified = o3d_mesh.simplify_quadric_decimation(
        target_number_of_triangles=int(target_faces)
    )
    simplified.remove_degenerate_triangles()
    simplified.remove_duplicated_triangles()
    simplified.remove_duplicated_vertices()
    simplified.remove_non_manifold_edges()

    return trimesh.Trimesh(
        vertices=np.asarray(simplified.vertices).copy(),
        faces=np.asarray(simplified.triangles).copy(),
        process=False,
    )


def _mesh_to_sdf_with_open3d(
    mesh: trimesh.Trimesh,
    query_pts: np.ndarray,
) -> np.ndarray:
    """Compute signed distances with Open3D when mesh_to_sdf is unavailable."""
    import open3d as o3d

    legacy_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        triangles=o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh))

    chunk_size = 262144
    sdf_chunks: list[np.ndarray] = []
    for start in range(0, len(query_pts), chunk_size):
        stop = min(start + chunk_size, len(query_pts))
        query = o3d.core.Tensor(query_pts[start:stop], dtype=o3d.core.Dtype.Float32)
        sdf_chunks.append(scene.compute_signed_distance(query).numpy())
    return np.concatenate(sdf_chunks, axis=0)


# ---------------------------------------------------------------------------
# Contact region extraction
# ---------------------------------------------------------------------------

@dataclass
class ContactIndices:
    """Per-hand contact vertex indices extracted from a colored mesh."""
    right: np.ndarray   # red vertices  (right hand)
    left: np.ndarray    # green vertices (left hand)
    all: np.ndarray     # union of both


def extract_contact_vertex_indices(
    mesh: trimesh.Trimesh,
    color_threshold_high: int = 180,
    color_threshold_low: int = 120,
) -> ContactIndices:
    """Return vertex indices grouped by contact colour.

    Red  (right hand): R > *color_threshold_high* AND G < *color_threshold_low*
                       AND B < *color_threshold_low*.
    Green (left hand): G > *color_threshold_high* AND R < *color_threshold_low*
                       AND B < *color_threshold_low*.

    Args:
        mesh: A mesh with per-vertex colors.
        color_threshold_high: Minimum dominant channel value.
        color_threshold_low: Maximum non-dominant channel value.

    Returns:
        A ``ContactIndices`` with ``.right``, ``.left``, and ``.all`` arrays.
    """
    if mesh.visual is None or not hasattr(mesh.visual, "vertex_colors"):
        raise ValueError("Mesh has no vertex colors; cannot extract contact region.")
    vc = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.uint8)

    # Red = right hand
    red_mask = (
        (vc[:, 0] > color_threshold_high)
        & (vc[:, 1] < color_threshold_low)
        & (vc[:, 2] < color_threshold_low)
    )
    # Green = left hand
    green_mask = (
        (vc[:, 1] > color_threshold_high)
        & (vc[:, 0] < color_threshold_low)
        & (vc[:, 2] < color_threshold_low)
    )

    right_idx = np.where(red_mask)[0].astype(np.int32)
    left_idx = np.where(green_mask)[0].astype(np.int32)
    all_idx = np.union1d(right_idx, left_idx).astype(np.int32)

    return ContactIndices(right=right_idx, left=left_idx, all=all_idx)


# ---------------------------------------------------------------------------
# Contact loss
# ---------------------------------------------------------------------------

def _pairwise_contact_loss(
    pts_a: torch.Tensor,
    pts_b: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Bidirectional Chamfer-style attraction loss between two point sets.

    Uses linear distances beyond the threshold for strong, consistent gradients
    that pull contact regions together aggressively regardless of distance.
    """
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return torch.tensor(0.0, device=pts_a.device, dtype=pts_a.dtype)

    dists = torch.cdist(pts_a.unsqueeze(0), pts_b.unsqueeze(0)).squeeze(0)
    min_a2b = dists.min(dim=1).values
    min_b2a = dists.min(dim=0).values

    # Linear penalty beyond threshold for strong, constant-magnitude gradients
    loss_a2b = torch.clamp(min_a2b - threshold, min=0.0).mean()
    loss_b2a = torch.clamp(min_b2a - threshold, min=0.0).mean()
    return loss_a2b + loss_b2a


def contact_loss(
    human_contact_pts: torch.Tensor,
    object_contact_pts: torch.Tensor,
    threshold: float = 0.05,
    *,
    human_right_pts: torch.Tensor | None = None,
    human_left_pts: torch.Tensor | None = None,
    object_right_pts: torch.Tensor | None = None,
    object_left_pts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attraction loss: pull matching contact regions close together.

    If per-hand point sets are provided (right/left), the loss is computed
    separately for each hand and summed.  Otherwise falls back to a single
    combined attraction between *human_contact_pts* and *object_contact_pts*.

    Args:
        human_contact_pts: (Nh, 3) all human contact vertices (fallback).
        object_contact_pts: (No, 3) all object contact vertices (fallback).
        threshold: Distances below this are considered "in contact".
        human_right_pts: Human right-hand (red) contact vertices.
        human_left_pts: Human left-hand (green) contact vertices.
        object_right_pts: Object right-hand (red) contact vertices.
        object_left_pts: Object left-hand (green) contact vertices.

    Returns:
        Scalar loss.
    """
    has_per_hand = (
        human_right_pts is not None
        and human_left_pts is not None
        and object_right_pts is not None
        and object_left_pts is not None
    )

    if has_per_hand:
        loss_right = _pairwise_contact_loss(human_right_pts, object_right_pts, threshold)
        loss_left = _pairwise_contact_loss(human_left_pts, object_left_pts, threshold)
        return loss_right + loss_left
    else:
        return _pairwise_contact_loss(human_contact_pts, object_contact_pts, threshold)


# ---------------------------------------------------------------------------
# Penetration loss
# ---------------------------------------------------------------------------

def penetration_loss(
    human_verts: torch.Tensor,
    object_verts: torch.Tensor,
    human_faces: torch.Tensor,
    object_faces: torch.Tensor,
    sample_count: int = 5000,
) -> torch.Tensor:
    """Approximate penetration loss using signed-distance heuristic.

    For each sampled object vertex, check if it's inside the human mesh
    (and vice-versa) by comparing the distance to the nearest surface point
    with a winding-number-like heuristic using face normals.

    This is a simplified version that uses a point-to-surface distance
    approach: for each vertex of mesh A, find the nearest vertex of mesh B.
    If the direction from B's nearest vertex to A's vertex aligns with B's
    approximate surface normal at that point, A is *outside*; otherwise *inside*.

    We penalise "inside" points proportional to their distance.

    Args:
        human_verts: (Vh, 3)
        object_verts: (Vo, 3)
        human_faces: (Fh, 3) int64
        object_faces: (Fo, 3) int64
        sample_count: Subsample vertices for speed.

    Returns:
        Scalar loss.
    """
    loss = torch.tensor(0.0, device=human_verts.device, dtype=human_verts.dtype)

    # Object vertices penetrating human mesh
    loss = loss + _one_way_penetration(
        query_pts=object_verts,
        surface_verts=human_verts,
        surface_faces=human_faces,
        sample_count=sample_count,
    )

    # Human vertices penetrating object mesh
    loss = loss + _one_way_penetration(
        query_pts=human_verts,
        surface_verts=object_verts,
        surface_faces=object_faces,
        sample_count=sample_count,
    )

    return loss


def build_vertex_face_adjacency(
    surface_faces: torch.Tensor,
    num_verts: int,
    max_adj: int = 16,
) -> torch.Tensor:
    """Build a padded vertex→face adjacency tensor.

    Args:
        surface_faces: (F, 3) int64 face indices.
        num_verts: Number of vertices in the mesh.
        max_adj: Maximum number of adjacent faces to store per vertex.

    Returns:
        adj_faces: (V, max_adj) int64, padded with -1 for unused slots.
    """
    faces_np = surface_faces.cpu().numpy()
    fill_np = np.zeros(num_verts, dtype=np.int64)
    adj_np = np.full((num_verts, max_adj), -1, dtype=np.int64)
    for fi in range(faces_np.shape[0]):
        for vi in faces_np[fi]:
            pos = fill_np[vi]
            if pos < max_adj:
                adj_np[vi, pos] = fi
                fill_np[vi] = pos + 1
    return torch.as_tensor(adj_np, device=surface_faces.device, dtype=torch.long)


def _one_way_penetration(
    query_pts: torch.Tensor,
    surface_verts: torch.Tensor,
    surface_faces: torch.Tensor,
    sample_count: int,
    margin: float = 0.005,
    adj_faces: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalise query points that penetrate the surface mesh.

    Uses **vertex nearest-neighbour + face-normal voting** for robust
    inside/outside classification that is both memory-efficient (O(N*V)
    instead of O(N*F)) and reliable on thin structures like chair backs.

    Algorithm:
      1. Find the nearest surface vertex for each query point (``torch.cdist``).
      2. For each query point, gather the face normals of all faces adjacent
         to its nearest vertex.
      3. Dot each adjacent face normal with ``(query - nearest_vertex)``.
         If the **majority** of dots are negative, the query is inside.
         This majority-vote is much more robust than using a single averaged
         vertex normal, especially at edges of thin structures.
      4. Penalise inside points with linear + quadratic depth penalty.
      5. Soft margin repulsion for outside-but-close points.
    """
    # Subsample query points
    if query_pts.shape[0] > sample_count:
        idx = torch.randperm(query_pts.shape[0], device=query_pts.device)[:sample_count]
        query_pts = query_pts[idx]

    N = query_pts.shape[0]
    if N == 0 or surface_verts.shape[0] == 0:
        return torch.tensor(0.0, device=query_pts.device, dtype=query_pts.dtype)

    num_verts = surface_verts.shape[0]

    # --- Step 1: nearest surface vertex ---
    dists = torch.cdist(query_pts.unsqueeze(0), surface_verts.unsqueeze(0)).squeeze(0)
    min_dists, nearest_idx = dists.min(dim=1)  # (N,), (N,)

    nearest_pts = surface_verts[nearest_idx]  # (N, 3)
    direction = query_pts - nearest_pts       # (N, 3)

    # --- Step 2: build or reuse vertex→face adjacency ---
    if adj_faces is None:
        adj_faces = build_vertex_face_adjacency(
            surface_faces, num_verts, max_adj=16,
        )

    # --- Step 3: face-normal voting ---
    # Pre-compute face normals
    v0 = surface_verts[surface_faces[:, 0]]
    v1 = surface_verts[surface_faces[:, 1]]
    v2 = surface_verts[surface_faces[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)  # (F, 3)
    fn_len = face_normals.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    face_normals = face_normals / fn_len  # (F, 3)

    # Gather adjacent face indices for each query's nearest vertex: (N, max_adj)
    query_adj = adj_faces[nearest_idx]  # (N, max_adj)
    max_adj = query_adj.shape[1]
    valid_mask = query_adj >= 0  # (N, max_adj)

    # Gather face normals: (N, max_adj, 3)
    safe_idx = query_adj.clamp(min=0)  # replace -1 with 0 for gathering
    adj_normals = face_normals[safe_idx.reshape(-1)].reshape(N, max_adj, 3)

    # Dot product with direction: (N, max_adj)
    dots_adj = (adj_normals * direction.unsqueeze(1)).sum(dim=-1)

    # Mask invalid entries
    dots_adj = dots_adj.masked_fill(~valid_mask, 0.0)
    num_valid = valid_mask.float().sum(dim=1).clamp(min=1.0)  # (N,)

    # Count how many adjacent faces say "inside" (dot < 0)
    neg_count = ((dots_adj < 0) & valid_mask).float().sum(dim=1)  # (N,)

    # Majority vote: inside if more than half of adjacent faces say inside
    inside_mask = neg_count > (num_valid * 0.5)

    loss = torch.tensor(0.0, device=query_pts.device, dtype=query_pts.dtype)

    # Penetration loss: linear + quadratic
    if inside_mask.sum() > 0:
        pen_depths = min_dists[inside_mask]
        loss = loss + pen_depths.mean() + pen_depths.pow(2).mean()

    # Margin loss: soft repulsion for points just outside the surface
    if margin > 0:
        outside_close_mask = (~inside_mask) & (min_dists < margin)
        if outside_close_mask.sum() > 0:
            margin_depths = margin - min_dists[outside_close_mask]
            loss = loss + 0.5 * margin_depths.mean()

    return loss


def contact_coverage_loss(
    human_contact_pts: torch.Tensor,
    object_contact_pts: torch.Tensor,
    threshold: float = 0.01,
) -> torch.Tensor:
    """Encourage more contact vertices to be within *threshold* of the other mesh.

    For each human contact vertex, compute its distance to the nearest object
    contact vertex.  Vertices already within *threshold* are "in contact" and
    contribute zero loss.  Vertices beyond *threshold* are penalised with a
    smooth loss that pulls them closer, effectively maximising the contact area.

    The loss is the mean distance of *all* human contact vertices to the object
    surface, using a soft-clamp so that already-contacted vertices still
    produce a small attractive gradient without blowing up.

    Returns:
        Scalar loss (lower = more contact area).
    """
    if human_contact_pts.shape[0] == 0 or object_contact_pts.shape[0] == 0:
        return torch.tensor(0.0, device=human_contact_pts.device,
                            dtype=human_contact_pts.dtype)

    dists = torch.cdist(
        human_contact_pts.unsqueeze(0), object_contact_pts.unsqueeze(0),
    ).squeeze(0)
    min_dists = dists.min(dim=1).values  # (Nh,)

    # Soft attraction: all vertices pulled toward threshold, but those already
    # close enough contribute very little.
    loss = torch.clamp(min_dists - threshold, min=0.0).mean()
    return loss


def hand_penetration_loss(
    hand_verts: torch.Tensor,
    object_verts: torch.Tensor,
    object_faces: torch.Tensor,
    obj_adj_faces: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalise hand vertices that penetrate inside the object mesh.

    Unlike the global penetration loss, this operates only on the hand vertices
    so the gradient goes directly to hand_pose parameters.  No subsampling is
    done since the hand vertex count (~780) is already small.

    Args:
        obj_adj_faces: Optional pre-computed vertex→face adjacency for the
            object mesh (from ``build_vertex_face_adjacency``).  Pass this
            to avoid rebuilding it every iteration.

    Returns:
        Scalar loss.
    """
    if hand_verts.shape[0] == 0 or object_verts.shape[0] == 0:
        return torch.tensor(0.0, device=hand_verts.device, dtype=hand_verts.dtype)

    return _one_way_penetration(
        query_pts=hand_verts,
        surface_verts=object_verts,
        surface_faces=object_faces,
        sample_count=hand_verts.shape[0],  # no subsampling
        adj_faces=obj_adj_faces,
    )


def non_contact_repulsion_loss(
    non_contact_hand_verts: torch.Tensor,
    object_verts: torch.Tensor,
    threshold: float = 0.02,
) -> torch.Tensor:
    """Push non-contactable hand vertices away from the object surface.

    For each non-contact hand vertex, compute distance to the nearest object
    vertex.  If that distance is *below* *threshold*, apply a penalty that
    pushes it outward.  Vertices already farther than *threshold* contribute
    zero loss.

    Args:
        non_contact_hand_verts: (N, 3) hand vertices NOT in the contact region.
        object_verts: (M, 3) all object vertices.
        threshold: Distance below which repulsion kicks in (metres).

    Returns:
        Scalar loss (lower = less unwanted proximity).
    """
    if non_contact_hand_verts.shape[0] == 0 or object_verts.shape[0] == 0:
        return torch.tensor(0.0, device=non_contact_hand_verts.device,
                            dtype=non_contact_hand_verts.dtype)

    dists = torch.cdist(
        non_contact_hand_verts.unsqueeze(0), object_verts.unsqueeze(0),
    ).squeeze(0)
    min_dists = dists.min(dim=1).values  # (N,)

    # Penalise vertices closer than threshold — inverted soft clamp
    loss = torch.clamp(threshold - min_dists, min=0.0).mean()
    return loss


def simplify_object_mesh(
    obj_mesh: trimesh.Trimesh,
    contact_mesh: trimesh.Trimesh,
    max_vertices: int = 5000,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Simplify an object mesh if it exceeds *max_vertices*, migrating contact colours.

    The contact region is defined by per-vertex colours on *contact_mesh* (which
    must share the same topology / vertex order as *obj_mesh*).  After
    decimation the contact colours are transferred to the simplified mesh by
    nearest-neighbour lookup so that ``extract_contact_vertex_indices`` still
    works correctly.

    Args:
        obj_mesh: The canonical object mesh used for optimisation.
        contact_mesh: The colour-annotated contact mesh (same topology).
        max_vertices: If the mesh already has ≤ this many vertices, both
            meshes are returned unchanged.

    Returns:
        (simplified_obj_mesh, simplified_contact_mesh)
    """
    n_verts = len(obj_mesh.vertices)
    if n_verts <= max_vertices:
        return obj_mesh, contact_mesh

    target_faces = int(len(obj_mesh.faces) * (max_vertices / n_verts))
    target_faces = max(target_faces, 100)  # safety floor

    print(f"[simplify] Object mesh has {n_verts} verts / {len(obj_mesh.faces)} faces; "
          f"simplifying to ~{max_vertices} verts (target {target_faces} faces) ...")

    try:
        simplified = obj_mesh.simplify_quadric_decimation(face_count=target_faces)
    except ModuleNotFoundError as exc:
        if exc.name != "fast_simplification":
            raise
        print("[simplify] fast_simplification not installed; falling back to open3d")
        simplified = _simplify_mesh_with_open3d(obj_mesh, target_faces)

    print(f"[simplify] Result: {len(simplified.vertices)} verts / "
          f"{len(simplified.faces)} faces")

    # --- Migrate contact colours via nearest-neighbour ---
    old_verts = np.asarray(contact_mesh.vertices)  # (N_old, 3)
    new_verts = np.asarray(simplified.vertices)     # (N_new, 3)

    # Build a KDTree on the OLD vertices and query with NEW vertices
    from scipy.spatial import cKDTree
    tree = cKDTree(old_verts)
    _, nn_idx = tree.query(new_verts)  # nn_idx[i] = index in old mesh

    # Transfer vertex colours
    if contact_mesh.visual is not None and hasattr(contact_mesh.visual, "vertex_colors"):
        old_colors = np.asarray(contact_mesh.visual.vertex_colors)  # (N_old, 4)
        new_colors = old_colors[nn_idx]  # (N_new, 4)
    else:
        new_colors = np.full((len(new_verts), 4), 200, dtype=np.uint8)

    simplified_contact = trimesh.Trimesh(
        vertices=new_verts.copy(),
        faces=np.asarray(simplified.faces).copy(),
        vertex_colors=new_colors,
        process=False,
    )

    return simplified, simplified_contact


# ---------------------------------------------------------------------------
# SDF-based penetration
# ---------------------------------------------------------------------------

def build_object_sdf_grid(
    mesh: trimesh.Trimesh,
    resolution: int = 128,
    padding: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-compute a volumetric SDF grid for a canonical object mesh.

    The grid covers the mesh bounding box expanded by *padding* on each side,
    normalised to [-1, 1] so that ``F.grid_sample`` can be used directly.

    Args:
        mesh: Object mesh in canonical pose.
        resolution: Number of voxels along each axis.
        padding: Extra margin (in mesh units) around the bounding box.

    Returns:
        sdf_grid: (1, 1, D, H, W) float32 tensor — the SDF volume.
            **Negative = inside**, positive = outside.
        grid_origin: (3,) float32 — the world-space origin of the grid
            (minimum corner).
        grid_scale: (3,) float32 — the size of the grid in world units
            (max_corner - min_corner).
    """
    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    bb_min = verts_np.min(axis=0) - padding
    bb_max = verts_np.max(axis=0) + padding

    # Build sample points on a uniform grid
    lin = [np.linspace(bb_min[i], bb_max[i], resolution) for i in range(3)]
    gx, gy, gz = np.meshgrid(lin[0], lin[1], lin[2], indexing="ij")
    query_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)

    # Compute SDF at each grid point
    try:
        import mesh_to_sdf
    except ModuleNotFoundError as exc:
        if exc.name != "mesh_to_sdf":
            raise
        print("[SDF] mesh_to_sdf not installed; falling back to open3d")
        sdf_values = _mesh_to_sdf_with_open3d(mesh, query_pts)
    else:
        sdf_values = mesh_to_sdf.mesh_to_sdf(
            mesh,
            query_pts,
            surface_point_method="scan",
            sign_method="normal",
        )

    # mesh_to_sdf convention: negative = inside, positive = outside
    # This is already the standard SDF convention — no sign flip needed.
    sdf_values = sdf_values.astype(np.float32)

    sdf_vol = sdf_values.reshape(resolution, resolution, resolution)

    # Wrap as (1, 1, D, H, W) for grid_sample
    sdf_grid = torch.as_tensor(sdf_vol).unsqueeze(0).unsqueeze(0)

    grid_origin = torch.as_tensor(bb_min.astype(np.float32))
    grid_scale = torch.as_tensor((bb_max - bb_min).astype(np.float32))

    print(f"[SDF] Built {resolution}³ SDF grid, "
          f"bbox=[{bb_min}] ~ [{bb_max}], "
          f"SDF range=[{sdf_vol.min():.4f}, {sdf_vol.max():.4f}]")

    return sdf_grid, grid_origin, grid_scale


def query_sdf(
    points: torch.Tensor,
    sdf_grid: torch.Tensor,
    grid_origin: torch.Tensor,
    grid_scale: torch.Tensor,
) -> torch.Tensor:
    """Query the pre-computed SDF grid at arbitrary world-space points.

    Points are transformed to normalised [-1, 1] coordinates for
    ``F.grid_sample``.  Points outside the grid are clamped (border mode),
    returning the SDF value at the nearest grid boundary.

    Args:
        points: (N, 3) query points **in canonical object space**.
        sdf_grid: (1, 1, D, H, W) SDF volume.
        grid_origin: (3,) grid min corner.
        grid_scale: (3,) grid extent.

    Returns:
        sdf_vals: (N,) signed distances.  Negative = inside mesh.
    """
    # Normalise to [-1, 1]
    normed = (points - grid_origin) / grid_scale * 2.0 - 1.0  # (N, 3)

    # F.grid_sample 5D: grid (x,y,z) maps to input (W, H, D).
    # Our SDF grid is (1,1,D=x,H=y,W=z) because it was built with
    # indexing="ij" ⇒ sdf_vol[i,j,k] = SDF(x_i, y_j, z_k).
    # So grid_sample's x→W=z, y→H=y, z→D=x.  We must reverse the
    # coordinate order from (nx, ny, nz) to (nz, ny, nx).
    normed = normed[:, [2, 1, 0]]  # (N, 3) — now (nz, ny, nx)

    # grid_sample expects (B, C, D, H, W) input and (B, D_out, H_out, W_out, 3)
    # grid. We treat each point as a 1×1×1 sample.
    grid_pts = normed.reshape(1, -1, 1, 1, 3)  # (1, N, 1, 1, 3)

    sampled = torch.nn.functional.grid_sample(
        sdf_grid, grid_pts,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )  # (1, 1, N, 1, 1)

    return sampled.reshape(-1)  # (N,)


def sdf_contact_loss(
    contact_pts: torch.Tensor,
    sdf_grid: torch.Tensor,
    grid_origin: torch.Tensor,
    grid_scale: torch.Tensor,
) -> torch.Tensor:
    """Surface-contact loss: attract contact vertices to the SDF=0 surface.

    Unlike Chamfer-based contact loss which pulls points infinitely close
    (and through the surface), this loss drives contact points toward
    SDF=0 from both sides:
      - SDF > 0 (outside): pull toward surface
      - SDF < 0 (inside): push back to surface

    Uses |SDF|^2 so the gradient magnitude is proportional to distance
    from the surface, giving smooth convergence.

    Args:
        contact_pts: (N, 3) contact vertices in **canonical object space**.
        sdf_grid: (1, 1, D, H, W) SDF volume.
        grid_origin: (3,) grid min corner.
        grid_scale: (3,) grid extent.

    Returns:
        Scalar loss (lower = closer to surface).
    """
    if contact_pts.shape[0] == 0:
        return torch.tensor(0.0, device=contact_pts.device,
                            dtype=contact_pts.dtype)

    sdf_vals = query_sdf(points=contact_pts, sdf_grid=sdf_grid,
                         grid_origin=grid_origin, grid_scale=grid_scale)

    # Minimise |SDF|^2 — drives all contact points to the zero level-set
    return sdf_vals.pow(2).mean()


def sdf_penetration_loss(
    query_pts: torch.Tensor,
    sdf_grid: torch.Tensor,
    grid_origin: torch.Tensor,
    grid_scale: torch.Tensor,
    margin: float = 0.005,
) -> torch.Tensor:
    """Penetration loss using a pre-computed SDF grid.

    For query points with SDF < 0 (inside), penalise proportional to depth.
    For query points with 0 < SDF < margin (close outside), apply soft
    repulsion to keep them away from the surface.

    Args:
        query_pts: (N, 3) points in **canonical object space**.
        sdf_grid: (1, 1, D, H, W) SDF volume.
        grid_origin: (3,) grid min corner.
        grid_scale: (3,) grid extent.
        margin: Soft repulsion margin for near-surface points.

    Returns:
        Scalar loss.
    """
    if query_pts.shape[0] == 0:
        return torch.tensor(0.0, device=query_pts.device, dtype=query_pts.dtype)

    sdf_vals = query_sdf(points=query_pts, sdf_grid=sdf_grid,
                         grid_origin=grid_origin, grid_scale=grid_scale)

    loss = torch.tensor(0.0, device=query_pts.device, dtype=query_pts.dtype)

    # Penetration: SDF < 0 (inside) — linear penalty only
    inside_mask = sdf_vals < 0
    if inside_mask.sum() > 0:
        depths = -sdf_vals[inside_mask]  # positive penetration depth
        loss = loss + depths.mean()

    # Margin repulsion: 0 <= SDF < margin (close to surface but outside)
    if margin > 0:
        close_mask = (~inside_mask) & (sdf_vals < margin)
        if close_mask.sum() > 0:
            margin_depths = margin - sdf_vals[close_mask]
            loss = loss + 0.3 * margin_depths.mean()

    return loss


def compute_vertex_normals(
    verts: torch.Tensor,
    faces: torch.Tensor,
) -> torch.Tensor:
    """Compute per-vertex normals by averaging adjacent face normals.

    Args:
        verts: (V, 3)
        faces: (F, 3) int64

    Returns:
        normals: (V, 3) unit normals
    """
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)  # (F, 3)

    vertex_normals = torch.zeros_like(verts)
    vertex_normals.index_add_(0, faces[:, 0], face_normals)
    vertex_normals.index_add_(0, faces[:, 1], face_normals)
    vertex_normals.index_add_(0, faces[:, 2], face_normals)

    norms = vertex_normals.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return vertex_normals / norms
