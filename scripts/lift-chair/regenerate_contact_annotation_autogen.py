#!/usr/bin/env python3
"""Regenerate a canonical-mesh-matched contact annotation mesh.

This CLI is kept for one-off preprocessing, but it now reuses the same
topology-transfer implementation as the pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import trimesh
from mocap_hoi4d.contact_annotation_utils import (
    meshes_share_vertex_topology,
    transfer_contact_annotation,
)


def _print_transfer_stats(stats) -> None:
    print(f"source mesh: {stats.source_mesh}")
    print(f"target mesh: {stats.target_mesh}")
    print(f"output mesh: {stats.output_mesh}")
    print(f"icp fitness={stats.icp_fitness:.6f} rmse={stats.icp_rmse:.6f}")
    print(
        "nn dist mean={:.6f} median={:.6f} p95={:.6f} max={:.6f}".format(
            stats.nn_mean,
            stats.nn_median,
            stats.nn_p95,
            stats.nn_max,
        )
    )
    print(
        f"source contact verts: red={stats.source_red} green={stats.source_green}",
    )
    print(
        f"output contact verts: red={stats.output_red} green={stats.output_green}",
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Regenerate canonical-mesh-matched object contact annotation.",
    )
    ap.add_argument("--source-contact-mesh", required=True)
    ap.add_argument("--target-canonical-mesh", required=True)
    ap.add_argument("--output-mesh", required=True)
    ap.add_argument("--icp-threshold", type=float, default=0.15)
    ap.add_argument("--icp-max-iter", type=int, default=200)
    args = ap.parse_args()

    source_contact_mesh = Path(args.source_contact_mesh)
    target_canonical_mesh = Path(args.target_canonical_mesh)
    output_mesh = Path(args.output_mesh)

    src_mesh = trimesh.load(source_contact_mesh, force="mesh", process=False)
    dst_mesh = trimesh.load(target_canonical_mesh, force="mesh", process=False)
    if meshes_share_vertex_topology(src_mesh, dst_mesh):
        output_mesh.parent.mkdir(parents=True, exist_ok=True)
        src_mesh.export(output_mesh)
        print(f"source mesh: {source_contact_mesh}")
        print(f"target mesh: {target_canonical_mesh}")
        print(f"output mesh: {output_mesh}")
        print("topology already matches; copied source mesh to output path.")
        return

    stats = transfer_contact_annotation(
        source_contact_mesh=source_contact_mesh,
        target_canonical_mesh=target_canonical_mesh,
        output_mesh=output_mesh,
        icp_threshold=args.icp_threshold,
        icp_max_iter=args.icp_max_iter,
    )
    _print_transfer_stats(stats)


if __name__ == "__main__":
    main()
