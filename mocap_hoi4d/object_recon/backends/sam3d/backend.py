"""SAM3D-Objects backend for object reconstruction.

Pipeline steps
--------------
1. (Optional) Reconstruct canonical object mesh via SAM3D-Objects
2. (Optional) Center the reconstructed mesh at bounding-box center
3. (Optional) Scale an external mesh

This backend ONLY produces a canonical mesh.
Object pose tracking (FoundationPose) is handled by the coarse_align stage.
"""

from __future__ import annotations

import os
import shutil
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, clear_outputs, publish_file
from mocap_hoi4d.core.mesh_utils import center_mesh, scale_mesh
from mocap_hoi4d.object_recon.api import ObjectReconConfig, ObjectReconOutput, CANONICAL_MESH_FILE


@register("object_recon", "sam3d")
class Sam3dBackend:
    """Object reconstruction using SAM3D-Objects (mesh only, no pose tracking)."""

    def run(self, config: ObjectReconConfig) -> ObjectReconOutput:
        # Backend-specific params
        params = config.sam3d

        sam3d_dir = os.path.join(config.output_dir, "sam3d_objects")

        # Standard (backend-agnostic) output path
        std_mesh = os.path.join(config.output_dir, CANONICAL_MESH_FILE)

        # Determine expected output path
        scaled_mesh_path = os.path.join(config.output_dir, "scaled_mesh.ply")
        canon_mesh_path = os.path.join(sam3d_dir, "object.ply")
        expected_output = scaled_mesh_path if config.mesh_scale is not None else canon_mesh_path

        # ── Overwrite / skip logic ────────────────────────────────────
        # When an external mesh is provided it's cheap, skip check only
        # applies to SAM3D reconstruction.
        if not config.canonical_mesh_path:
            if has_file(expected_output) and not config.overwrite:
                warnings.warn(
                    f"[object_recon/sam3d] output already exists: '{expected_output}', skipping. "
                    "Set overwrite=true to re-run."
                )
                publish_file(expected_output, std_mesh)
                return ObjectReconOutput(canonical_mesh_path=std_mesh)

            if config.overwrite:
                clear_outputs(sam3d_dir, scaled_mesh_path)

        # Get canonical mesh
        if config.canonical_mesh_path:
            canon_mesh = config.canonical_mesh_path
            # Scale if needed
            if config.mesh_scale is not None:
                scaled_mesh = os.path.join(config.output_dir, "scaled_mesh.ply")
                scale_mesh(canon_mesh, scaled_mesh, config.mesh_scale)
                canon_mesh = scaled_mesh
        else:
            # Reconstruct via SAM3D-Objects
            self._run_sam3d_objects(
                video_path=config.video_path,
                masks_dir=config.object_masks_dir,
                depth_dir=config.depth_dir,
                output_dir=sam3d_dir,
                sam3d_objects_dir=os.path.expanduser(params.sam3d_objects_dir),
                frame_index=params.frame_index,
                object_id=params.object_id,
                config_path=os.path.expanduser(params.config_path),
            )
            # Center the reconstructed mesh
            raw_ply = os.path.join(
                sam3d_dir,
                f"frame_{params.frame_index:06d}_obj_{params.object_id:04d}.ply"
            )
            canon_mesh = os.path.join(sam3d_dir, "object.ply")
            basename = os.path.splitext(os.path.basename(raw_ply))[0]
            offset_npy = os.path.join(sam3d_dir, f"object-offset-{basename}.npy")
            center_mesh(raw_ply, canon_mesh, offset_npy)

        # Publish to standard (backend-agnostic) path
        publish_file(canon_mesh, std_mesh)
        return ObjectReconOutput(canonical_mesh_path=std_mesh)

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    @staticmethod
    def _run_sam3d_objects(
        video_path: str,
        masks_dir: str,
        depth_dir: str,
        output_dir: str,
        sam3d_objects_dir: str = "",
        frame_index: int = 0,
        object_id: int = 0,
        config_path: str = "",
        seed: int = 42,
    ) -> None:
        """Reconstruct object mesh via SAM3D-Objects.

        Imports ``inference_sam_3d_objects`` and ``sam3d_objects`` which must
        be installed or on ``sys.path``.
        """
        # Ensure sam3d_objects package is importable
        sam3d_objects_resolved = str(Path(sam3d_objects_dir).expanduser().resolve())
        if not Path(sam3d_objects_resolved).is_dir():
            raise FileNotFoundError(
                f"sam3d_objects_dir not found: {sam3d_objects_dir} "
                f"(resolved to {sam3d_objects_resolved})"
            )
        if sam3d_objects_resolved not in sys.path:
            sys.path.insert(0, sam3d_objects_resolved)

        from .inference_sam_3d_objects import Inference, load_mask
        from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix
        from sam3d_objects.pipeline.layout_post_optimization_utils import export_transformed_mesh_glb

        video_p = Path(video_path).expanduser().resolve()
        masks_p = Path(masks_dir).expanduser().resolve()
        depth_p = Path(depth_dir).expanduser().resolve()
        output_p = Path(output_dir).expanduser().resolve()
        output_p.mkdir(parents=True, exist_ok=True)

        if not config_path:
            config_path = os.path.expanduser(
                "~/work/hf-assets/sam-3d-objects/checkpoints/pipeline.yaml"
            )
        config_path = str(Path(config_path).expanduser().resolve())

        # Read video frame
        cap = cv2.VideoCapture(str(video_p))
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame_bgr = cap.read()
        cap.release()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from {video_p}")
        image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Resolve mask
        mask_candidates = [
            masks_p / f"frame_{frame_index:05d}_obj_{object_id:04d}.png",
            masks_p / f"frame_{frame_index:06d}_obj_{object_id:04d}.png",
            masks_p / f"frame_{frame_index:05d}.png",
            masks_p / f"frame_{frame_index:06d}.png",
        ]
        mask_path = None
        for c in mask_candidates:
            if c.exists():
                mask_path = c
                break
        if mask_path is None:
            auto = sorted(masks_p.glob(f"frame_{frame_index:05d}_obj_*.png")) + \
                   sorted(masks_p.glob(f"frame_{frame_index:06d}_obj_*.png"))
            if auto:
                mask_path = auto[0]
        if mask_path is None:
            raise FileNotFoundError(
                f"No mask found for frame {frame_index} in {masks_p}"
            )

        mask = load_mask(str(mask_path))
        if mask.shape[:2] != image.shape[:2]:
            raise ValueError(
                f"Mask shape {mask.shape[:2]} != frame shape {image.shape[:2]}"
            )

        # Resolve MoGe npz
        moge_candidates = [
            depth_p / f"frame_{frame_index:06d}.npz",
            depth_p / f"frame_{frame_index:05d}.npz",
        ]
        moge_path = None
        for c in moge_candidates:
            if c.exists():
                moge_path = c
                break
        if moge_path is None:
            raise FileNotFoundError(
                f"No MoGe npz for frame {frame_index} in {depth_p}"
            )

        moge_data = np.load(moge_path)
        if "points" not in moge_data:
            raise KeyError(f"Missing 'points' in {moge_path}")

        if "intrinsics" in moge_data:
            intrinsics = moge_data["intrinsics"]
        elif "intrinsics_denormalized" in moge_data:
            intrinsics = moge_data["intrinsics_denormalized"]
        else:
            raise KeyError("MoGe npz missing intrinsics")

        # Run inference
        inference = Inference(config_path, compile=False)
        output = inference(
            image,
            mask,
            seed=seed,
            pointmap_cv=torch.tensor(moge_data["points"]),
            intrinsics=torch.tensor(intrinsics),
        )

        # Save transformed mesh
        output_prefix = output_p / f"frame_{frame_index:06d}_obj_{object_id:04d}"
        glb = output["glb"]
        verts = torch.tensor(glb.vertices, dtype=torch.float32)
        p3d_to_gltf = torch.tensor(
            [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
            device=verts.device, dtype=verts.dtype,
        ).T
        verts = (p3d_to_gltf @ verts.T).T
        center = (verts.max(0).values + verts.min(0).values) / 2

        quat = output["rotation"].squeeze().to(device=verts.device)
        rotation_matrix = quaternion_to_matrix(quat.unsqueeze(0)).squeeze(0)
        rotation_matrix_p3d_to_gltf = p3d_to_gltf @ rotation_matrix @ p3d_to_gltf.T
        quat = matrix_to_quaternion(rotation_matrix_p3d_to_gltf.unsqueeze(0)).squeeze(0)

        translation = output["translation"].squeeze().to(device=verts.device)
        translation_fix = torch.tensor(
            [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
            device=verts.device, dtype=verts.dtype,
        ).T
        translation = translation_fix @ translation
        scale = output["scale"].squeeze().to(device=verts.device)
        glb.vertices = verts.cpu().numpy()
        glb.faces = glb.faces[:, [0, 2, 1]]

        export_dir = output_prefix
        export_dir.mkdir(parents=True, exist_ok=True)
        export_transformed_mesh_glb(
            verts.clone(), glb.copy(), center, quat, translation, scale,
            str(export_dir),
        )

        exported_glb = export_dir / "result.glb"
        target_glb = output_prefix.with_suffix(".glb")
        target_ply = output_prefix.with_suffix(".ply")
        if not exported_glb.exists():
            raise FileNotFoundError(f"SAM3D-Objects export missing: {exported_glb}")

        shutil.copyfile(exported_glb, target_glb)
        trimesh.load(str(exported_glb), force="mesh", process=False).export(str(target_ply))
