"""SAM3D-Body + MHR → SMPL + HaMeR hand pose backend.

Pipeline steps
--------------
1. SAM3D-Body: reconstruct per-frame human meshes from frames + masks + depth
2. MHR → SMPL: convert mesh topology to SMPL-X parameters
3. HaMeR: estimate hand pose parameters and merge into SMPL-X
"""

from __future__ import annotations

import os
import sys

import numpy as np

from mocap_hoi4d.core.registry import register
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
        hand_kp_file = os.path.join(config.output_dir, "hand_keypoints_hamer.npz")

        # Step 1: SAM3D-Body reconstruction
        from .sam3d_body import run_sam3d_body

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

        # Step 3: HaMeR hand pose estimation (if configured)
        if params.hamer_dir and config.video_path:
            from .hamer_keypoints import extract_hand_keypoints_hamer

            extract_hand_keypoints_hamer(
                video_path=config.video_path,
                output_path=hand_kp_file,
                hamer_dir=os.path.expanduser(params.hamer_dir),
                smpl_params_file=mhr_params_file,
                smpl_model_path=os.path.expanduser(config.smpl_model_path),
                smpl_model_type=config.smpl_model_type,
                gender=config.gender,
                depth_dir=config.depth_dir,
                device=config.device,
            )
        else:
            hand_kp_file = None

        # Load SMPL params and tag with coordinate system
        smpl_params = load_smpl_params(mhr_params_file)
        # SAM3D-Body + MHR outputs are in OPENCV convention
        smpl_params.coord_sys = CoordSys.OPENCV

        return HumanReconOutput(
            smpl_params=smpl_params,
            smpl_params_file=mhr_params_file,
            meshes_dir=mhr_meshes_dir,
            hand_keypoints_file=hand_kp_file,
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
        converter = MHR2SMPL(
            smpl_model=smpl_model,
            mhr_in_cm=True,
            batch_size=batch_size,
            device=device,
        )

        result = converter(
            mhr_vertices=mhr_vertices,
            single_identity=False,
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

                with torch.no_grad():
                    out = smpl_model.to(device)(**batched)
                    batch_verts = out.vertices.detach().cpu().numpy()
                for j in range(be - bs):
                    stem = mesh_paths[bs + j].stem
                    m = trimesh.Trimesh(vertices=batch_verts[j],
                                        faces=smpl_model.faces, process=False)
                    m.export(str(meshes_out / f"{stem}_smpl.ply"), file_type="ply")
