"""Hunyuan3D backend for object reconstruction.

Two modes of operation:
1. **External mesh** (``config.canonical_mesh_path`` is set):
   Use the provided mesh directly, optionally scaling it.
2. **Full pipeline** (no pre-existing mesh):
   Gemini API inpaints the object → rembg removes background →
   Hunyuan3D-2.1 generates a 3D mesh from the clean image.

This backend ONLY produces a canonical mesh.
Object pose tracking is handled by the coarse_align stage.
"""

from __future__ import annotations

import os
import warnings

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, clear_outputs, publish_file
from mocap_hoi4d.core.mesh_utils import scale_mesh
from mocap_hoi4d.object_recon.api import (
    ObjectReconConfig, ObjectReconOutput, CANONICAL_MESH_FILE,
)


@register("object_recon", "hy3d")
class Hy3dBackend:
    """Object reconstruction via Hunyuan3D-2.1.

    If ``config.canonical_mesh_path`` is set, uses that mesh directly.
    Otherwise, runs the full Gemini inpaint + rembg + Hunyuan3D pipeline.
    """

    def run(self, config: ObjectReconConfig) -> ObjectReconOutput:
        os.makedirs(config.output_dir, exist_ok=True)
        std_mesh = os.path.join(config.output_dir, CANONICAL_MESH_FILE)

        # ── Mode 1: Use externally-provided mesh ──────────────────────
        if config.canonical_mesh_path:
            return self._run_external_mesh(config, std_mesh)

        # ── Mode 2: Full Gemini + Hunyuan3D pipeline ──────────────────
        return self._run_full_pipeline(config, std_mesh)

    # ------------------------------------------------------------------
    # Mode 1: External mesh (original behavior)
    # ------------------------------------------------------------------

    def _run_external_mesh(
        self, config: ObjectReconConfig, std_mesh: str,
    ) -> ObjectReconOutput:
        canon_mesh = config.canonical_mesh_path
        scaled_mesh = os.path.join(config.output_dir, "scaled_mesh.ply")

        if config.mesh_scale is not None and has_file(scaled_mesh) and not config.overwrite:
            warnings.warn(
                f"[object_recon/hy3d] output already exists: '{scaled_mesh}', skipping. "
                "Set overwrite=true to re-run."
            )
            publish_file(scaled_mesh, std_mesh)
            return ObjectReconOutput(canonical_mesh_path=std_mesh)

        if config.overwrite:
            clear_outputs(scaled_mesh)

        if config.mesh_scale is not None:
            scale_mesh(canon_mesh, scaled_mesh, config.mesh_scale)
            canon_mesh = scaled_mesh

        publish_file(canon_mesh, std_mesh)
        return ObjectReconOutput(canonical_mesh_path=std_mesh)

    # ------------------------------------------------------------------
    # Mode 2: Full pipeline (Gemini inpaint → rembg → Hunyuan3D)
    # ------------------------------------------------------------------

    def _run_full_pipeline(
        self, config: ObjectReconConfig, std_mesh: str,
    ) -> ObjectReconOutput:
        params = config.hy3d

        # Check if already done
        if has_file(std_mesh) and not config.overwrite:
            warnings.warn(
                f"[object_recon/hy3d] output already exists: '{std_mesh}', skipping. "
                "Set overwrite=true to re-run."
            )
            return ObjectReconOutput(canonical_mesh_path=std_mesh)

        if config.overwrite:
            clear_outputs(std_mesh)

        # Locate the first frame + first object mask
        frame_path = self._get_frame_path(config.frames_dir, params.frame_index)
        mask_path = self._get_mask_path(config.object_masks_dir, params.frame_index)

        if not frame_path:
            raise FileNotFoundError(
                f"No frame found at index {params.frame_index} in '{config.frames_dir}'. "
                "Ensure preprocessing has run first."
            )

        # Step 1: Gemini inpainting
        obj_full_path = os.path.join(config.output_dir, "obj_full.png")
        if not has_file(obj_full_path) or config.overwrite:
            if not mask_path:
                raise FileNotFoundError(
                    f"Object mask not found at index {params.frame_index} in "
                    f"'{config.object_masks_dir}'. Run preprocessing first."
                )
            self._inpaint_object(frame_path, mask_path, obj_full_path, params)
        else:
            print(f"[hy3d] Inpainted object already exists: {obj_full_path}")

        # Step 2: rembg + Hunyuan3D mesh generation
        self._reconstruct_mesh(obj_full_path, std_mesh, params)

        return ObjectReconOutput(canonical_mesh_path=std_mesh)

    @staticmethod
    def _inpaint_object(
        image_path: str,
        mask_path: str,
        output_path: str,
        params,
    ) -> None:
        """Use Gemini API to inpaint the object onto a clean background."""
        from PIL import Image
        from google import genai

        image = Image.open(image_path).convert("RGBA")
        mask = Image.open(mask_path).convert("L")
        image.putalpha(mask)

        obj_only_path = os.path.join(os.path.dirname(output_path), "obj_only.png")
        image.save(obj_only_path)
        print(f"[hy3d] Saved masked object: {obj_only_path}")

        api_key = params.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError(
                "Gemini API key required for object inpainting. "
                "Set hy3d.gemini_api_key or $GEMINI_API_KEY env var."
            )

        client = genai.Client(api_key=api_key)

        prompt = params.inpaint_prompt or (
            "Inpaint the occluded/missing parts of the object and reconstruct "
            "a complete version of the same object. "
            "Return the result as an isolated object on a black background."
        )

        print("[hy3d] Calling Gemini API for inpainting...")
        response = client.models.generate_content(
            model=params.gemini_model,
            contents=[prompt, image],
        )

        saved = False
        for part in response.parts:
            if part.text is not None:
                print(f"[hy3d] Gemini text: {part.text[:200]}")
            elif part.inline_data is not None:
                result_image = part.as_image()
                result_image.save(output_path)
                saved = True
                print(f"[hy3d] Saved inpainted object: {output_path}")

        if not saved:
            raise RuntimeError("Gemini API did not return an image.")

    @staticmethod
    def _reconstruct_mesh(
        obj_image_path: str,
        output_ply_path: str,
        params,
    ) -> None:
        """Remove background with rembg and generate 3D mesh with Hunyuan3D-2.1."""
        from PIL import Image
        from rembg import remove
        from rembg.session_factory import new_session

        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        obj_image = Image.open(obj_image_path).convert("RGBA")

        print("[hy3d] Removing background with rembg...")
        obj_image = remove(obj_image, session=new_session(params.rembg_session))

        rembg_path = os.path.join(os.path.dirname(output_ply_path), "obj_rembg.png")
        obj_image.save(rembg_path)
        print(f"[hy3d] Saved rembg result: {rembg_path}")

        print("[hy3d] Loading Hunyuan3D-2.1 pipeline...")
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(params.hunyuan3d_model)

        print("[hy3d] Running Hunyuan3D shape generation...")
        mesh = pipeline(image=obj_image)[0]

        # Center the mesh
        import numpy as np
        verts = np.asarray(mesh.vertices)
        center = (verts.max(axis=0) + verts.min(axis=0)) / 2.0
        mesh.vertices = verts - center

        mesh.export(output_ply_path)
        print(f"[hy3d] Saved object mesh: {output_ply_path}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_frame_path(frames_dir: str, index: int) -> str | None:
        """Find the frame file at the given index."""
        if not frames_dir or not os.path.isdir(frames_dir):
            return None
        candidates = sorted(
            f for f in os.listdir(frames_dir) if f.endswith((".png", ".jpg"))
        )
        if index < len(candidates):
            return os.path.join(frames_dir, candidates[index])
        return None

    @staticmethod
    def _get_mask_path(masks_dir: str, index: int) -> str | None:
        """Find the mask file at the given index."""
        if not masks_dir or not os.path.isdir(masks_dir):
            return None
        candidates = sorted(
            f for f in os.listdir(masks_dir) if f.endswith(".png")
        )
        if index < len(candidates):
            return os.path.join(masks_dir, candidates[index])
        return None
