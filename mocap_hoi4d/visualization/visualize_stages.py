"""Compare multiple pipeline stages side by side.

Output: one row of panels —
  Input RGB | Stage-1 overlay | Stage-2 overlay | …

Each stage can contain any combination of meshes. A stage is defined by a
JSON object with optional fields for human body and/or object meshes.

Usage example (CLI):

    python -m mocap_hoi4d.visualization.visualize_stages \\
        --frames-dir  .../frames \\
        --output-path .../compare.mp4 \\
        --stage '{
            "label": "SMPL init",
            "smpl_params": ".../to_smpl.npz",
            "smpl_model_path": "~/work/assets/smpl-models"
        }' \\
        --stage '{
            "label": "SMPL aligned + object",
            "smpl_params": ".../smpl_params_aligned.npz",
            "smpl_model_path": "~/work/assets/smpl-models",
            "object_meshes_dir": ".../posed_meshes_flipped",
            "object_flip_yz": true
        }' \\
        --stage '{
            "label": "Contact opt",
            "human_meshes_dir": ".../human_meshes",
            "object_mesh": ".../object.ply",
            "object_poses_dir": ".../object_poses"
        }'

Stage JSON fields:
  label              – optional display label (unused now, for future annotation)
  smpl_params        – SMPL/SMPL-X .npz (mutually exclusive with human_meshes_dir)
  smpl_model_path    – required with smpl_params
  smpl_model_type    – "smpl" or "smplx" (default "smplx")
  gender             – "neutral"/"male"/"female" (default "neutral")
  num_betas          – int (default 10)
  flat_hand_mean     – bool (default false)
  human_meshes_dir   – per-frame posed human meshes
  human_flip_yz      – bool (default false)
  zero_toe           – bool, zero out L_Toe & R_Toe joint pose (default false)
  human_color        – "r,g,b" (default "0.65,0.74,0.86")
  object_mesh        – canonical object mesh (with object_poses_dir)
  object_poses_dir   – per-frame 4x4 .txt poses
  object_meshes_dir  – per-frame posed object meshes
  object_flip_yz     – bool (default false)
  object_color       – "r,g,b" (default "0.8,0.55,0.35")
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm

from mocap_hoi4d.visualization.utils import export_gif, export_video
from mocap_hoi4d.visualization.visualize_human_object import (
    _build_smpl_kwargs,
    _list_mesh_paths,
    _list_pose_paths,
    _load_pose_matrix,
    _load_smpl_params,
    _apply_pose,
    render_overlay,
    resize_to_height,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r"(frame_)?(\d+)")


def _parse_frame_idx(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    return int(m.group(2)) if m else None


def _find_frame_image(frames_dir: Path, frame_idx: int) -> Path | None:
    for fmt in ("{:05d}", "frame_{:05d}", "{:06d}", "frame_{:06d}"):
        for ext in (".jpg", ".png"):
            p = frames_dir / (fmt.format(frame_idx) + ext)
            if p.exists():
                return p
    return None


def _list_depth_paths(depth_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(depth_dir.glob("frame_*.npz")):
        idx = _parse_frame_idx(p.name)
        if idx is not None and idx not in out:
            out[idx] = p
    return out


def _parse_color(text: str) -> tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in text.split(","))
    assert len(vals) == 3 and all(0 <= v <= 1 for v in vals)
    return vals  # type: ignore[return-value]


def _smpl_vertices(model: Any, params: dict, seq_idx: int,
                   model_type: str, device: str,
                   zero_toe: bool = False) -> tuple[np.ndarray, np.ndarray]:
    import torch
    kw = _build_smpl_kwargs(params, seq_idx, model_type, model, device)
    if zero_toe and "body_pose" in kw:
        # L_Toe=index 9, R_Toe=index 10 in SMPLX body_pose (21 joints × 3)
        bp = kw["body_pose"].clone()
        bp[0, 9*3:10*3] = 0.0   # L_Toe
        bp[0, 10*3:11*3] = 0.0  # R_Toe
        kw["body_pose"] = bp
    with torch.no_grad():
        verts = model(**kw).vertices[0].cpu().numpy().astype(np.float64)
    verts[:, 1] *= -1.0
    verts[:, 2] *= -1.0
    faces = np.asarray(model.faces, dtype=np.int32)
    return verts, faces


# ---------------------------------------------------------------------------
# Stage definition
# ---------------------------------------------------------------------------

class Stage:
    """Holds preloaded data for one pipeline stage."""

    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.label = cfg.get("label", "")

        # Human colors
        self.human_color = _parse_color(cfg.get("human_color", "0.65,0.74,0.86"))
        self.object_color = _parse_color(cfg.get("object_color", "0.8,0.55,0.35"))

        # --- Human ---
        self.use_smpl = "smpl_params" in cfg
        self.use_human_meshes = "human_meshes_dir" in cfg
        self.has_human = self.use_smpl or self.use_human_meshes

        self.smpl_model = None
        self.smpl_params: dict[str, np.ndarray] | None = None
        self.smpl_frame_map: dict[int, int] | None = None
        self.human_mesh_map: dict[int, Path] | None = None
        self.human_flip_yz = bool(cfg.get("human_flip_yz", False))
        self.zero_toe = bool(cfg.get("zero_toe", False))

        if self.use_smpl:
            import smplx
            smpl_path = Path(cfg["smpl_params"]).expanduser().resolve()
            model_path = Path(cfg["smpl_model_path"]).expanduser().resolve()
            params, indices = _load_smpl_params(smpl_path)
            self.smpl_params = params
            self.smpl_frame_map = {int(fi): si for si, fi in enumerate(indices)}
            self.smpl_model = smplx.create(
                model_path=str(model_path),
                model_type=cfg.get("smpl_model_type", "smplx"),
                gender=cfg.get("gender", "neutral"),
                ext="npz",
                num_betas=int(cfg.get("num_betas", 10)),
                use_pca=False,
                flat_hand_mean=bool(cfg.get("flat_hand_mean", False)),
            ).to(device)
        elif self.use_human_meshes:
            hdir = Path(cfg["human_meshes_dir"]).expanduser().resolve()
            self.human_mesh_map = _list_mesh_paths(hdir)
            if not self.human_mesh_map:
                raise RuntimeError(f"No mesh files in {hdir}")

        # --- Object ---
        self.use_obj_posed = "object_meshes_dir" in cfg
        self.use_obj_canonical = "object_mesh" in cfg or "object_poses_dir" in cfg
        self.has_object = self.use_obj_posed or self.use_obj_canonical
        self.object_flip_yz = bool(cfg.get("object_flip_yz", False))

        self.obj_verts_canonical: np.ndarray | None = None
        self.obj_faces_canonical: np.ndarray | None = None
        self.obj_pose_map: dict[int, Path] | None = None
        self.obj_mesh_map: dict[int, Path] | None = None

        if self.use_obj_posed:
            odir = Path(cfg["object_meshes_dir"]).expanduser().resolve()
            self.obj_mesh_map = _list_mesh_paths(odir)
            if not self.obj_mesh_map:
                raise RuntimeError(f"No mesh files in {odir}")
        elif self.use_obj_canonical:
            obj_tm = trimesh.load(
                str(Path(cfg["object_mesh"]).expanduser().resolve()),
                force="mesh", process=False,
            )
            self.obj_verts_canonical = np.asarray(obj_tm.vertices, dtype=np.float64)
            self.obj_faces_canonical = np.asarray(obj_tm.faces, dtype=np.int32)
            pdir = Path(cfg["object_poses_dir"]).expanduser().resolve()
            self.obj_pose_map = _list_pose_paths(pdir)
            if not self.obj_pose_map:
                raise RuntimeError(f"No pose files in {pdir}")

    @property
    def frame_set(self) -> set[int]:
        sets: list[set[int]] = []
        if self.use_smpl:
            sets.append(set(self.smpl_frame_map.keys()))
        elif self.use_human_meshes:
            sets.append(set(self.human_mesh_map.keys()))
        if self.use_obj_posed:
            sets.append(set(self.obj_mesh_map.keys()))
        elif self.use_obj_canonical:
            sets.append(set(self.obj_pose_map.keys()))
        if not sets:
            return set()
        return set.intersection(*sets)

    def get_meshes(
        self, frame_idx: int,
    ) -> list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]]:
        """Return list of (vertices, faces, color) for this frame."""
        meshes = []

        # Object first (rendered behind human)
        if self.has_object:
            if self.use_obj_posed:
                pm = trimesh.load(
                    str(self.obj_mesh_map[frame_idx]), force="mesh", process=False,
                )
                verts = np.asarray(pm.vertices, dtype=np.float64)
                if self.object_flip_yz:
                    verts[:, 1] = -verts[:, 1]
                    verts[:, 2] = -verts[:, 2]
                faces = np.asarray(pm.faces, dtype=np.int32)
            else:
                pose = _load_pose_matrix(self.obj_pose_map[frame_idx])
                verts = _apply_pose(self.obj_verts_canonical, pose)
                faces = self.obj_faces_canonical
            meshes.append((verts, faces, self.object_color))

        # Human
        if self.has_human:
            if self.use_smpl:
                seq_idx = self.smpl_frame_map[frame_idx]
                verts, faces = _smpl_vertices(
                    self.smpl_model, self.smpl_params, seq_idx,
                    self.cfg.get("smpl_model_type", "smplx"), self.device,
                    zero_toe=self.zero_toe,
                )
            else:
                pm = trimesh.load(
                    str(self.human_mesh_map[frame_idx]), force="mesh", process=False,
                )
                verts = np.asarray(pm.vertices, dtype=np.float64)
                if self.human_flip_yz:
                    verts[:, 1] = -verts[:, 1]
                    verts[:, 2] = -verts[:, 2]
                faces = np.asarray(pm.faces, dtype=np.int32)
            meshes.append((verts, faces, self.human_color))

        return meshes


# ---------------------------------------------------------------------------
# White-background rendering
# ---------------------------------------------------------------------------

def render_white_bg(
    meshes: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    focal_length: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Render meshes on a white background using pyrender.

    Returns:
        RGB uint8 image (h, w, 3).
    """
    import pyrender
    import trimesh as tm

    rot = tm.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    scene = pyrender.Scene(
        bg_color=[255, 255, 255, 255],
        ambient_light=(0.3, 0.3, 0.3),
    )

    for verts, faces, color_rgb in meshes:
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode="OPAQUE",
            baseColorFactor=(*color_rgb, 1.0),
        )
        mesh = tm.Trimesh(verts.copy(), faces.copy())
        mesh.apply_transform(rot)
        scene.add(pyrender.Mesh.from_trimesh(mesh, material=material))

    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length,
        cx=w / 2.0, cy=h / 2.0,
        zfar=1e12,
    )
    scene.add(camera, pose=np.eye(4))

    try:
        from mocap_hoi4d.tools.renderer import create_raymond_lights
    except ImportError:
        create_raymond_lights = None
    if create_raymond_lights is not None:
        for node in create_raymond_lights():
            scene.add_node(node)
    else:
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
        scene.add(light, pose=np.eye(4))

    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    return color[:, :, :3].copy()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-stage pipeline comparison (side-by-side overlays)."
    )
    parser.add_argument(
        "--stage", action="append", required=True,
        help="Stage config as JSON string. Can be repeated for multiple stages.",
    )
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--depth-dir", default=None,
                        help="Depth npz dir (for reading focal length / intrinsics).")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--output-mode", default="overlay",
                        choices=("overlay", "white-bg"),
                        help="'overlay' renders on input RGB; 'white-bg' renders on white background.")
    parser.add_argument("--max-height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-input-panel", action="store_true",
                        help="Omit the input RGB panel on the left.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    frames_dir = Path(args.frames_dir).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Parse stages
    stages: list[Stage] = []
    for s_json in args.stage:
        cfg = json.loads(s_json)
        stages.append(Stage(cfg, device=args.device))
    if not stages:
        raise RuntimeError("At least one --stage is required.")

    # Common frames across all stages
    frame_sets = [s.frame_set for s in stages]
    common_frames = sorted(set.intersection(*frame_sets))
    if not common_frames:
        raise RuntimeError("No common frame indices across stages.")
    if args.max_frames > 0:
        common_frames = common_frames[:args.max_frames]

    # Depth map for focal length
    depth_map: dict[int, Path] = {}
    if args.depth_dir is not None:
        depth_map = _list_depth_paths(Path(args.depth_dir).expanduser().resolve())

    panel_h = args.max_height if args.max_height > 0 else 0
    show_input = not args.no_input_panel
    use_white_bg = args.output_mode == "white-bg"

    combined_frames: list[np.ndarray] = []
    n_stages = len(stages)

    for frame_idx in tqdm(common_frames, desc=f"rendering {n_stages} stages"):
        frame_path = _find_frame_image(frames_dir, frame_idx)
        if frame_path is None:
            continue
        frame_rgb = np.array(Image.open(str(frame_path)).convert("RGB"))
        h, w = frame_rgb.shape[:2]

        # Focal length
        focal = float(max(h, w))
        depth_path = depth_map.get(frame_idx)
        if depth_path is not None:
            data = np.load(str(depth_path), allow_pickle=False)
            K = None
            if "intrinsics_denormalized" in data:
                K = np.asarray(data["intrinsics_denormalized"], dtype=np.float64).reshape(3, 3)
            elif "intrinsics" in data:
                K = np.asarray(data["intrinsics"], dtype=np.float64).reshape(3, 3)
            if K is not None:
                focal = float(0.5 * (K[0, 0] + K[1, 1]))

        panels: list[np.ndarray] = []

        # Input panel
        if show_input:
            p = frame_rgb
            if panel_h > 0:
                p = resize_to_height(p, panel_h)
            panels.append(p)

        # Stage panels
        for stage in stages:
            mesh_list = stage.get_meshes(frame_idx)
            if mesh_list:
                if use_white_bg:
                    panel = render_white_bg(mesh_list, focal, h, w)
                else:
                    panel = render_overlay(frame_rgb, mesh_list, focal)
            else:
                if use_white_bg:
                    panel = np.full((h, w, 3), 255, dtype=np.uint8)
                else:
                    panel = frame_rgb.copy()
            if panel_h > 0:
                panel = resize_to_height(panel, panel_h)
            panels.append(panel)

        # Ensure uniform size
        target_h = panels[0].shape[0]
        target_w = panels[0].shape[1]

        def _ensure_size(img: np.ndarray) -> np.ndarray:
            if img.shape[0] != target_h or img.shape[1] != target_w:
                return np.array(
                    Image.fromarray(img).resize((target_w, target_h), Image.BILINEAR)
                )
            return img

        panels = [panels[0]] + [_ensure_size(p) for p in panels[1:]]
        row = np.concatenate(panels, axis=1)
        combined_frames.append(row)

    if not combined_frames:
        raise RuntimeError("No frames rendered.")

    print(f"Rendered {len(combined_frames)} frames, {len(stages)} stages")
    export_video(combined_frames, output_path, fps=args.fps)
    export_gif(combined_frames, output_path.with_suffix(".gif"), fps=args.fps, num_rows=1)


if __name__ == "__main__":
    main()
