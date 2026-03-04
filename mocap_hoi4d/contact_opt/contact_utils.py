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


def _one_way_penetration(
    query_pts: torch.Tensor,
    surface_verts: torch.Tensor,
    surface_faces: torch.Tensor,
    sample_count: int,
) -> torch.Tensor:
    """Penalise query points that penetrate the surface mesh.

    Uses face-normal dot-product test: if the vector from the nearest surface
    point to the query point is in the *opposite* direction of the surface
    normal, the query is inside the surface.
    """
    # Subsample query points
    if query_pts.shape[0] > sample_count:
        idx = torch.randperm(query_pts.shape[0], device=query_pts.device)[:sample_count]
        query_pts = query_pts[idx]

    if query_pts.shape[0] == 0 or surface_verts.shape[0] == 0:
        return torch.tensor(0.0, device=query_pts.device, dtype=query_pts.dtype)

    # Find nearest surface vertex for each query point
    # (N_q, N_s)
    dists = torch.cdist(query_pts.unsqueeze(0), surface_verts.unsqueeze(0)).squeeze(0)
    min_dists, nearest_idx = dists.min(dim=1)  # (N_q,), (N_q,)

    nearest_pts = surface_verts[nearest_idx]  # (N_q, 3)
    direction = query_pts - nearest_pts  # (N_q, 3)

    # Compute approximate vertex normals from face normals
    vertex_normals = _compute_vertex_normals(surface_verts, surface_faces)
    nearest_normals = vertex_normals[nearest_idx]  # (N_q, 3)

    # Dot product: negative means query is on the "inside"
    dots = (direction * nearest_normals).sum(dim=-1)  # (N_q,)
    inside_mask = dots < 0  # query is inside surface

    if inside_mask.sum() == 0:
        return torch.tensor(0.0, device=query_pts.device, dtype=query_pts.dtype)

    # Penalise by penetration depth (distance)
    penetration_depths = min_dists[inside_mask]
    return penetration_depths.mean()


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
) -> torch.Tensor:
    """Penalise hand vertices that penetrate inside the object mesh.

    Unlike the global penetration loss, this operates only on the hand vertices
    so the gradient goes directly to hand_pose parameters.  No subsampling is
    done since the hand vertex count (~780) is already small.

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


def _compute_vertex_normals(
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
