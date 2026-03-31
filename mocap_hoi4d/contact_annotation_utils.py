"""Utilities for matching colored object contact meshes to canonical topology."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass
class ContactAnnotationTransferStats:
    """Diagnostics for a topology-transfer run."""

    source_mesh: Path
    target_mesh: Path
    output_mesh: Path
    icp_fitness: float
    icp_rmse: float
    nn_mean: float
    nn_median: float
    nn_p95: float
    nn_max: float
    source_red: int
    source_green: int
    output_red: int
    output_green: int


@dataclass
class ContactMeshResolution:
    """Resolved contact mesh path for the pipeline."""

    resolved_mesh_path: Path
    topology_match: bool
    generated_now: bool = False
    reused_existing: bool = False
    stats: ContactAnnotationTransferStats | None = None


def _contact_counts(rgb: np.ndarray) -> tuple[int, int]:
    red = ((rgb[:, 0] > 180) & (rgb[:, 1] < 120) & (rgb[:, 2] < 120)).sum()
    green = ((rgb[:, 1] > 180) & (rgb[:, 0] < 120) & (rgb[:, 2] < 120)).sum()
    return int(red), int(green)


def _sorted_face_rows(mesh: trimesh.Trimesh) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Only triangular meshes are supported for topology checks.")
    faces = np.sort(faces, axis=1)
    order = np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))
    return faces[order]


def meshes_share_vertex_topology(
    source_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
) -> bool:
    """Return True when two meshes are vertex-index compatible."""

    if len(source_mesh.vertices) != len(target_mesh.vertices):
        return False
    if len(source_mesh.faces) != len(target_mesh.faces):
        return False
    return np.array_equal(_sorted_face_rows(source_mesh), _sorted_face_rows(target_mesh))


def default_contact_remap_output_path(
    source_contact_mesh: str | Path,
    output_root: str | Path,
    *,
    output_subdir: str = "contact_annotation",
    output_suffix: str = "-canonical-autogen",
) -> Path:
    """Build the default path for an auto-generated contact mesh."""

    source_path = Path(source_contact_mesh)
    out_dir = Path(output_subdir)
    if not out_dir.is_absolute():
        out_dir = Path(output_root) / out_dir

    stem = source_path.stem
    if output_suffix and not stem.endswith(output_suffix):
        stem = f"{stem}{output_suffix}"
    return out_dir / f"{stem}.ply"


def transfer_contact_annotation(
    source_contact_mesh: str | Path,
    target_canonical_mesh: str | Path,
    output_mesh: str | Path,
    *,
    icp_threshold: float = 0.15,
    icp_max_iter: int = 200,
) -> ContactAnnotationTransferStats:
    """Transfer contact colors from a source mesh onto a canonical mesh."""

    import open3d as o3d

    source_contact_mesh = Path(source_contact_mesh)
    target_canonical_mesh = Path(target_canonical_mesh)
    output_mesh = Path(output_mesh)

    src_mesh = trimesh.load(source_contact_mesh, force="mesh", process=False)
    dst_mesh = trimesh.load(target_canonical_mesh, force="mesh", process=False)

    if src_mesh.visual is None or not hasattr(src_mesh.visual, "vertex_colors"):
        raise ValueError(
            f"Source contact mesh '{source_contact_mesh}' has no vertex colors.",
        )

    src_verts = np.asarray(src_mesh.vertices, dtype=np.float64)
    dst_verts = np.asarray(dst_mesh.vertices, dtype=np.float64)
    src_colors = np.asarray(src_mesh.visual.vertex_colors, dtype=np.uint8)

    if src_colors.shape[0] != src_verts.shape[0]:
        raise ValueError(
            f"Source contact mesh '{source_contact_mesh}' has mismatched vertex colors.",
        )

    src_center = src_verts.mean(axis=0)
    dst_center = dst_verts.mean(axis=0)
    src_verts0 = src_verts - src_center
    dst_verts0 = dst_verts - dst_center

    src_scale = np.linalg.norm(src_verts0, axis=1).mean()
    dst_scale = np.linalg.norm(dst_verts0, axis=1).mean()
    scale = float(dst_scale / max(src_scale, 1e-12))

    src_init = src_verts0 * scale + dst_center

    src_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_init))
    dst_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(dst_verts))
    reg = o3d.pipelines.registration.registration_icp(
        src_pcd,
        dst_pcd,
        icp_threshold,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=icp_max_iter,
        ),
    )

    transform = reg.transformation
    src_aligned = (src_init @ transform[:3, :3].T) + transform[:3, 3]

    tree = cKDTree(src_aligned)
    dists, nn_idx = tree.query(dst_verts, workers=-1)
    dst_colors = src_colors[nn_idx]

    out_mesh = trimesh.Trimesh(
        vertices=dst_verts.copy(),
        faces=np.asarray(dst_mesh.faces).copy(),
        vertex_colors=dst_colors,
        process=False,
    )
    output_mesh.parent.mkdir(parents=True, exist_ok=True)
    out_mesh.export(output_mesh)

    src_red, src_green = _contact_counts(src_colors[:, :3])
    out_red, out_green = _contact_counts(dst_colors[:, :3])
    return ContactAnnotationTransferStats(
        source_mesh=source_contact_mesh,
        target_mesh=target_canonical_mesh,
        output_mesh=output_mesh,
        icp_fitness=float(reg.fitness),
        icp_rmse=float(reg.inlier_rmse),
        nn_mean=float(dists.mean()),
        nn_median=float(np.median(dists)),
        nn_p95=float(np.quantile(dists, 0.95)),
        nn_max=float(dists.max()),
        source_red=src_red,
        source_green=src_green,
        output_red=out_red,
        output_green=out_green,
    )


def resolve_object_contact_mesh(
    source_contact_mesh: str | Path,
    target_canonical_mesh: str | Path,
    output_mesh: str | Path,
    *,
    overwrite: bool = False,
    icp_threshold: float = 0.15,
    icp_max_iter: int = 200,
) -> ContactMeshResolution:
    """Return a topology-compatible object contact mesh for the canonical mesh."""

    source_contact_mesh = Path(source_contact_mesh)
    target_canonical_mesh = Path(target_canonical_mesh)
    output_mesh = Path(output_mesh)

    source_mesh = trimesh.load(source_contact_mesh, force="mesh", process=False)
    target_mesh = trimesh.load(target_canonical_mesh, force="mesh", process=False)

    if meshes_share_vertex_topology(source_mesh, target_mesh):
        return ContactMeshResolution(
            resolved_mesh_path=source_contact_mesh,
            topology_match=True,
        )

    if output_mesh.exists() and not overwrite:
        cached_mesh = trimesh.load(output_mesh, force="mesh", process=False)
        if meshes_share_vertex_topology(cached_mesh, target_mesh):
            return ContactMeshResolution(
                resolved_mesh_path=output_mesh,
                topology_match=False,
                reused_existing=True,
            )

    stats = transfer_contact_annotation(
        source_contact_mesh=source_contact_mesh,
        target_canonical_mesh=target_canonical_mesh,
        output_mesh=output_mesh,
        icp_threshold=icp_threshold,
        icp_max_iter=icp_max_iter,
    )
    return ContactMeshResolution(
        resolved_mesh_path=output_mesh,
        topology_match=False,
        generated_now=True,
        stats=stats,
    )
