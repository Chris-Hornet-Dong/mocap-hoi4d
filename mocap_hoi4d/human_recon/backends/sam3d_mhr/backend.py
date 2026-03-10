"""SAM3D-Body + MHR → SMPL + HaMeR hand pose backend.

Pipeline steps
--------------
1. SAM3D-Body: reconstruct per-frame human meshes from frames + masks + depth
2. MHR → SMPL: convert mesh topology to SMPL-X parameters
3. HaMeR: estimate hand pose parameters and merge into SMPL-X
"""

from __future__ import annotations

import glob
import os
import re
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, clear_outputs
from mocap_hoi4d.core.types import CoordSys, SmplParams
from mocap_hoi4d.core.io import load_smpl_params, save_smpl_params
from mocap_hoi4d.human_recon.api import HumanReconConfig, HumanReconOutput


@register("human_recon", "sam3d_mhr")
class Sam3dMhrBackend:
    """Human reconstruction using SAM3D-Body + MHR + HaMeR."""

    def run(self, config: HumanReconConfig) -> HumanReconOutput:
        # Backend-specific params
        params = config.sam3d_mhr

        sam3d_dir = os.path.join(config.output_dir, "sam3d_body")
        mhr_params_file = os.path.join(sam3d_dir, "to_smpl.npz")
        mhr_meshes_dir = os.path.join(sam3d_dir, "to_smpl_meshes")
        hamer_hand_file = os.path.join(config.output_dir, "hamer_hand.npz")

        # ── Overwrite / skip logic ────────────────────────────────────
        if has_file(mhr_params_file) and has_file(hamer_hand_file) and not config.overwrite:
            warnings.warn(
                f"[human_recon/sam3d_mhr] output already exists: '{mhr_params_file}', skipping. "
                "Set overwrite=true to re-run."
            )
            smpl_params = load_smpl_params(mhr_params_file)
            smpl_params.coord_sys = CoordSys.OPENGL
            return HumanReconOutput(
                smpl_params=smpl_params,
                smpl_params_file=mhr_params_file,
                meshes_dir=mhr_meshes_dir if os.path.isdir(mhr_meshes_dir) else None,
                hamer_hand_file=hamer_hand_file if os.path.isfile(hamer_hand_file) else None,
            )

        if config.overwrite:
            clear_outputs(mhr_params_file, mhr_meshes_dir, hamer_hand_file)

        # Step 1: SAM3D-Body reconstruction
        from .sam3d_body import run_sam3d_body

        # NOTE: The sam3d output meshes in OPENGL coordinate.
        run_sam3d_body(
            frames_dir=config.frames_dir,
            masks_dir=config.human_masks_dir,
            depth_dir=config.depth_dir,
            output_dir=sam3d_dir,
            model_path=os.path.expanduser(params.model_path),
            sam_3d_body_dir=os.path.expanduser(params.sam_3d_body_dir),
            save_preview=params.save_preview,
        )

        # Step 2: MHR → SMPL conversion
        self._run_mhr_to_smpl(
            input_meshes_dir=os.path.join(sam3d_dir, "frames"),
            output_params_file=mhr_params_file,
            output_meshes_dir=mhr_meshes_dir,
            smpl_model_path=config.smpl_model_path,
            smpl_model_type=config.smpl_model_type,
            gender=config.gender,
            batch_size=params.batch_size,
            device=config.device,
        )

        # Step 2b: Visualize to_smpl SMPL fitting result
        if params.save_preview:
            self._visualize_to_smpl(
                smpl_params_file=mhr_params_file,
                frames_dir=config.frames_dir,
                depth_dir=config.depth_dir,
                output_dir=os.path.join(sam3d_dir, "to_smpl_preview"),
                smpl_model_path=config.smpl_model_path,
                smpl_model_type=config.smpl_model_type,
                gender=config.gender,
                device=config.device,
            )

        # Step 3: HaMeR hand pose estimation (if configured)
        assert params.hamer_dir, "[human_recon/sam3d_mhr] hamer_dir is required for HaMeR hand pose estimation"
        assert config.video_path, "[human_recon/sam3d_mhr] video_path is required for HaMeR hand pose estimation"
        hamer_vis_dir = os.path.join(config.output_dir, "hamer_preview") if params.save_preview else ""

        from .hamer_hand import extract_hamer_hand_params

        extract_hamer_hand_params(
            video_path=config.video_path,
            output_path=hamer_hand_file,
            hamer_dir=os.path.expanduser(params.hamer_dir),
            smpl_params_file=mhr_params_file,
            smpl_model_path=os.path.expanduser(config.smpl_model_path),
            smpl_model_type=config.smpl_model_type,
            gender=config.gender,
            depth_dir=config.depth_dir,
            device=config.device,
            vis_dir=hamer_vis_dir,
        )

        # Load SMPL params and tag with coordinate system
        smpl_params = load_smpl_params(mhr_params_file)
        # SAM3D-Body + MHR outputs are in OPENCV convention
        smpl_params.coord_sys = CoordSys.OPENGL

        return HumanReconOutput(
            smpl_params=smpl_params,
            smpl_params_file=mhr_params_file,
            meshes_dir=mhr_meshes_dir,
            hamer_hand_file=hamer_hand_file,
        )

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    @staticmethod
    def _run_mhr_to_smpl(
        input_meshes_dir: str,
        output_params_file: str,
        output_meshes_dir: str,
        smpl_model_path: str,
        smpl_model_type: str = "smplx",
        gender: str = "neutral",
        batch_size: int = 256,
        device: str = "cuda",
    ) -> None:
        """Convert MHR mesh topology to SMPL-X parameters.

        Imports and runs the MHR2SMPL pipeline from the local ``mhr_smpl``
        sub-package (migrated from ``_legacy/mhr_smpl/mhr_to_smpl.py``).
        """
        import re
        import fnmatch
        from pathlib import Path

        import smplx
        import torch
        import trimesh

        from .mhr_smpl.mhr_to_smpl import MHR2SMPL

        meshes_dir = Path(input_meshes_dir).expanduser().resolve()
        if not meshes_dir.exists():
            raise FileNotFoundError(f"Input meshes dir not found: {meshes_dir}")

        # Collect mesh paths (same logic as the legacy CLI)
        dir_re = re.compile(r"^frame_(\d+)$")
        file_re = re.compile(r"^frame_(\d+)_mesh_000\.ply$")
        structured: list[tuple[int, Path]] = []
        for p in meshes_dir.rglob("frame_*_mesh_000.ply"):
            if not p.is_file():
                continue
            dm = dir_re.match(p.parent.name)
            fm = file_re.match(p.name)
            if dm and fm and int(dm.group(1)) == int(fm.group(1)):
                structured.append((int(dm.group(1)), p))
        if structured:
            structured.sort(key=lambda x: x[0])
            mesh_paths = [p for _, p in structured]
        else:
            exts = (".ply", ".obj", ".stl", ".glb")
            mesh_paths = [p for p in sorted(meshes_dir.rglob("*"))
                          if p.is_file() and p.suffix.lower() in exts]
        if not mesh_paths:
            raise FileNotFoundError(f"No meshes found in {meshes_dir}")

        # Load vertices
        verts_list: list[np.ndarray] = []
        for mp in mesh_paths:
            mesh = trimesh.load(str(mp), force="mesh", process=False)
            verts_list.append(np.asarray(mesh.vertices, dtype=np.float32))
        mhr_vertices = np.stack(verts_list, axis=0)

        # Create SMPL model
        smpl_model = smplx.create(
            model_path=str(Path(smpl_model_path).expanduser().resolve()),
            model_type=smpl_model_type,
            gender=gender,
            ext="npz",
            num_betas=10,
            use_pca=False,
            flat_hand_mean=False,
        )

        # Run conversion
        # SAM3D-Body outputs metric meshes in metres (from MoGe depth),
        # so mhr_in_cm must be False to avoid an extra ÷100 scaling.
        converter = MHR2SMPL(
            smpl_model=smpl_model,
            mhr_in_cm=False,
            batch_size=batch_size,
            device=device,
        )

        result = converter(
            mhr_vertices=mhr_vertices,
            single_identity=True,
            is_tracking=True,
            return_smpl_meshes=False,
            return_smpl_parameters=True,
            return_smpl_vertices=False,
            return_fitting_errors=False,
            batch_size=batch_size,
        )

        if result.result_parameters is None:
            raise RuntimeError("MHR2SMPL conversion returned no parameters")

        # Save parameters as .npz
        out_path = Path(output_params_file).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, np.ndarray] = {}
        for key, val in result.result_parameters.items():
            if isinstance(val, torch.Tensor):
                save_dict[key] = val.detach().cpu().numpy()
            else:
                save_dict[key] = np.asarray(val)
        frame_names = np.array([p.stem for p in mesh_paths], dtype=object)
        np.savez(str(out_path), frame_names=frame_names, **save_dict)

        # Optionally export fitted meshes
        if output_meshes_dir:
            meshes_out = Path(output_meshes_dir).expanduser().resolve()
            meshes_out.mkdir(parents=True, exist_ok=True)
            num_frames = len(mesh_paths)
            for bs in range(0, num_frames, batch_size):
                be = min(bs + batch_size, num_frames)
                batched: dict[str, torch.Tensor] = {}
                for key, val in result.result_parameters.items():
                    if isinstance(val, torch.Tensor):
                        batched[key] = val[bs:be].to(device)
                    else:
                        batched[key] = torch.as_tensor(val[bs:be], device=device)
                # Add SMPL-X specific defaults
                cur_bs = be - bs
                if smpl_model_type == "smplx":
                    for extra_key, shape in [
                        ("jaw_pose", (cur_bs, 1, 3)),
                        ("leye_pose", (cur_bs, 1, 3)),
                        ("reye_pose", (cur_bs, 1, 3)),
                        ("expression", (cur_bs, 10)),
                    ]:
                        if extra_key not in batched:
                            batched[extra_key] = torch.zeros(shape, device=device)
                    if "left_hand_pose" not in batched:
                        batched["left_hand_pose"] = torch.zeros((cur_bs, 45), device=device)
                    if "right_hand_pose" not in batched:
                        batched["right_hand_pose"] = torch.zeros((cur_bs, 45), device=device)

                # batched = {k: torch.zeros_like(v) for k, v in batched.items()}
                with torch.no_grad():
                    out = smpl_model.to(device)(**batched)
                    batch_verts = out.vertices.detach().cpu().numpy()
                for j in range(be - bs):
                    stem = mesh_paths[bs + j].stem
                    m = trimesh.Trimesh(vertices=batch_verts[j],
                                        faces=smpl_model.faces, process=False)
                    m.export(str(meshes_out / f"{stem}_smpl.ply"), file_type="ply")

    @staticmethod
    def _visualize_to_smpl(
        smpl_params_file: str,
        frames_dir: str,
        depth_dir: str,
        output_dir: str,
        smpl_model_path: str,
        smpl_model_type: str = "smplx",
        gender: str = "neutral",
        device: str = "cuda",
    ) -> None:
        """Render to_smpl SMPL mesh overlaid on RGB frames and export preview.

        Produces per-frame overlay images and an mp4 video in *output_dir*.
        Camera intrinsics are read from MoGe depth ``.npz`` files.
        """
        import smplx
        import torch
        import trimesh
        from tqdm import tqdm

        output_p = Path(output_dir).expanduser().resolve()
        output_p.mkdir(parents=True, exist_ok=True)

        frames_p = Path(frames_dir).expanduser().resolve()
        depth_p = Path(depth_dir).expanduser().resolve()

        # Load SMPL params
        loaded = np.load(smpl_params_file, allow_pickle=True)
        params = {k: loaded[k] for k in loaded}

        # Parse frame indices
        _frame_re = re.compile(r"(\d+)")
        if "frame_indices" in params:
            frame_indices = params["frame_indices"].astype(np.int32)
        elif "frame_names" in params:
            frame_indices = np.array([
                int(_frame_re.search(str(fn)).group(1))
                for fn in params["frame_names"]
            ], dtype=np.int32)
        else:
            n = next(v.shape[0] for v in params.values()
                     if hasattr(v, "shape") and len(v.shape) >= 1)
            frame_indices = np.arange(n, dtype=np.int32)

        # Map frame_idx -> depth npz
        depth_files: dict[int, Path] = {}
        for p in sorted(depth_p.glob("frame_*.npz")):
            m = re.search(r"(\d+)", p.stem)
            if m:
                depth_files[int(m.group(1))] = p

        # Create SMPL model
        smpl_model = smplx.create(
            model_path=str(Path(smpl_model_path).expanduser().resolve()),
            model_type=smpl_model_type,
            gender=gender,
            ext="npz",
            num_betas=10,
            use_pca=False,
            flat_hand_mean=False,
            batch_size=1,
        ).to(device)
        faces = np.asarray(smpl_model.faces, dtype=np.int32)

        # Try to import sam-3d-body Renderer (used in legacy viz),
        # fall back to core/viz pyrender overlay.
        RendererClass = None
        try:
            from sam_3d_body.visualization.renderer import Renderer
            RendererClass = Renderer
        except ImportError:
            pass

        preview_paths: list[Path] = []
        num_params = len(frame_indices)

        for i in tqdm(range(num_params), desc="[to_smpl preview]"):
            fidx = int(frame_indices[i])

            # Find frame image
            frame_path = None
            for fmt in ("frame_{:06d}", "frame_{:05d}", "{:06d}", "{:05d}"):
                for ext in (".png", ".jpg"):
                    cand = frames_p / (fmt.format(fidx) + ext)
                    if cand.exists():
                        frame_path = cand
                        break
                if frame_path:
                    break
            if frame_path is None:
                continue

            frame_bgr = cv2.imread(str(frame_path))
            if frame_bgr is None:
                continue
            h, w = frame_bgr.shape[:2]

            # Get camera intrinsics from depth file
            if fidx not in depth_files:
                continue
            depth_data = np.load(str(depth_files[fidx]))
            if "intrinsics_denormalized" in depth_data:
                K = depth_data["intrinsics_denormalized"].reshape(3, 3)
            elif "intrinsics" in depth_data:
                k_norm = depth_data["intrinsics"].reshape(3, 3).astype(np.float64)
                dh, dw = depth_data["depth"].shape[:2]
                K = np.array([
                    [k_norm[0, 0] * dw, 0, k_norm[0, 2] * dw],
                    [0, k_norm[1, 1] * dh, k_norm[1, 2] * dh],
                    [0, 0, 1],
                ], dtype=np.float64)
            else:
                continue
            focal = float(0.5 * (K[0, 0] + K[1, 1]))

            # SMPL forward pass
            feed: dict[str, torch.Tensor] = {}
            for key in ("global_orient", "transl", "body_pose", "betas",
                        "left_hand_pose", "right_hand_pose"):
                if key in params:
                    val = params[key]
                    idx = min(i, val.shape[0] - 1)
                    feed[key] = torch.as_tensor(
                        val[idx:idx + 1], device=device, dtype=torch.float32,
                    )
            # SMPL-X defaults
            if smpl_model_type == "smplx":
                for extra_key, shape in [
                    ("jaw_pose", (1, 1, 3)),
                    ("leye_pose", (1, 1, 3)),
                    ("reye_pose", (1, 1, 3)),
                    ("expression", (1, 10)),
                ]:
                    if extra_key not in feed:
                        feed[extra_key] = torch.zeros(shape, device=device)
                if "left_hand_pose" not in feed:
                    feed["left_hand_pose"] = torch.zeros((1, 45), device=device)
                if "right_hand_pose" not in feed:
                    feed["right_hand_pose"] = torch.zeros((1, 45), device=device)

            # feed = {k: torch.zeros_like(v) for k, v in feed.items()}
            with torch.no_grad():
                verts = smpl_model(**feed).vertices[0].cpu().numpy()

            # MHR2SMPL fits in the same coord-sys as the SAM3D target
            # vertices, which are already in OPENCV (Y-down, Z-forward).
            # No coordinate flip needed.

            # Render overlay
            if RendererClass is not None:
                # Use sam-3d-body Renderer (expects BGR input)
                renderer = RendererClass(
                    focal_length=focal, faces=faces,
                )
                rendered = renderer(
                    verts.astype(np.float32),
                    np.zeros(3, dtype=np.float32),
                    frame_bgr.copy(),
                    mesh_base_color=(0.65, 0.74, 0.86),
                    scene_bg_color=(1, 1, 1),
                )
                overlay = np.clip(rendered * 255.0, 0, 255).astype(np.uint8)
            else:
                # Fallback: pyrender overlay via core/viz
                from mocap_hoi4d.core.types import CameraIntrinsics
                from mocap_hoi4d.core.viz import render_mesh_overlay

                camera = CameraIntrinsics.from_matrix(K, width=w, height=h)
                mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                overlay_rgb = render_mesh_overlay(
                    mesh, frame_rgb, camera,
                    mesh_coord_sys=CoordSys.OPENGL,
                    mesh_color=(0.65, 0.74, 0.86, 0.8),
                )
                overlay = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

            out_path = output_p / f"frame_{fidx:06d}.jpg"
            cv2.imwrite(str(out_path), overlay)
            preview_paths.append(out_path)

        # Export preview video
        if preview_paths:
            video_path = output_p / "to_smpl_preview.mp4"
            _export_preview_mp4(preview_paths, video_path, fps=30.0)
            print(f"✓ to_smpl preview: {len(preview_paths)} frames → {video_path}")
        else:
            print("⚠ to_smpl preview: no frames rendered")


def _export_preview_mp4(
    frame_paths: list[Path], out_path: Path, fps: float,
) -> None:
    """Write a list of image paths to an mp4 video via ffmpeg concat."""
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = out_path.parent / "_preview_frames.txt"
    with open(concat_list, "w") as f:
        for fp in frame_paths:
            f.write(f"file '{fp.resolve()}'\n")
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-r", str(fps), "-i", str(concat_list),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    concat_list.unlink(missing_ok=True)
