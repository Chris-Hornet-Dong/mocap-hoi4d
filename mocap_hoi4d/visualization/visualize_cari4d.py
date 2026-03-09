"""Render CARI4D export results (human + object meshes).

Loads per-frame human and object posed meshes, applies optional Y-flip,
reads camera intrinsics from a JSON file, and renders each frame on a
white background using pyrender.

Usage example:
    python -m mocap_hoi4d.visualization.visualize_cari4d \
        --export-dir /path/to/cari4d/export \
        --flip-y \
        --output-path output.mp4
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm

from mocap_hoi4d.visualization.utils import export_gif, export_video


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render CARI4D export (human + object meshes)."
    )
    parser.add_argument("--export-dir", required=True,
                        help="CARI4D export directory containing human_meshes/, "
                             "object_meshes/, and camera_params.json.")
    parser.add_argument("--human-meshes-dir", default=None,
                        help="Override human meshes directory (default: <export-dir>/human_meshes).")
    parser.add_argument("--object-meshes-dir", default=None,
                        help="Override object meshes directory (default: <export-dir>/object_meshes).")
    parser.add_argument("--camera-params", default=None,
                        help="Override camera params JSON (default: <export-dir>/camera_params.json).")

    parser.add_argument("--flip-y", action="store_true",
                        help="Flip Y axis (negate Y) on both human and object meshes.")

    parser.add_argument("--output-path", required=True,
                        help="Output video path (.mp4)")
    parser.add_argument("--max-height", type=int, default=0,
                        help="Max output height (resize after rendering). 0 = keep render resolution.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames")

    parser.add_argument("--human-color", type=str, default="0.65,0.74,0.86",
                        help="Human mesh color r,g,b in [0,1]")
    parser.add_argument("--object-color", type=str, default="0.8,0.55,0.35",
                        help="Object mesh color r,g,b in [0,1]")
    parser.add_argument("--resolution", type=str, default=None,
                        help="Render resolution as WxH, e.g. '2048x1536'. "
                             "Overrides --image-width/--image-height.")
    parser.add_argument("--image-width", type=int, default=2048,
                        help="Render image width (default 2048, from CARI4D camera).")
    parser.add_argument("--image-height", type=int, default=1536,
                        help="Render image height (default 1536, from CARI4D camera).")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r"(\d+)")


def _parse_frame_idx(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    return int(m.group(1)) if m else None


def _parse_color(text: str) -> tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in text.split(","))
    assert len(vals) == 3 and all(0 <= v <= 1 for v in vals)
    return vals  # type: ignore[return-value]


def _list_mesh_paths(meshes_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(meshes_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".ply", ".obj", ".stl", ".off"):
            continue
        idx = _parse_frame_idx(p.stem)
        if idx is not None and idx not in out:
            out[idx] = p
    return out


def _load_camera_params(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    scale = target_h / h
    new_w = int(round(w * scale))
    resample = Image.LANCZOS if scale < 1 else Image.BILINEAR
    return np.array(Image.fromarray(img).resize((new_w, target_h), resample))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_meshes_white_bg(
    meshes: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Render meshes on a white background using pyrender.

    Args:
        meshes: list of (vertices, faces, color_rgb) tuples.
        fx, fy, cx, cy: camera intrinsics.
        h, w: image dimensions.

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
        fx=fx, fy=fy, cx=cx, cy=cy, zfar=1e12,
    )
    scene.add(camera, pose=np.eye(4))

    # Lighting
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
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    export_dir = Path(args.export_dir).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    human_color = _parse_color(args.human_color)
    object_color = _parse_color(args.object_color)

    # Resolve directories
    human_dir = Path(args.human_meshes_dir).expanduser().resolve() \
        if args.human_meshes_dir else export_dir / "human_meshes"
    object_dir = Path(args.object_meshes_dir).expanduser().resolve() \
        if args.object_meshes_dir else export_dir / "object_meshes"
    camera_path = Path(args.camera_params).expanduser().resolve() \
        if args.camera_params else export_dir / "camera_params.json"

    # Load camera
    cam = _load_camera_params(camera_path)
    fx, fy = float(cam["fx"]), float(cam["fy"])
    cx, cy = float(cam["cx"]), float(cam["cy"])

    # Render dimensions
    if args.resolution:
        parts = args.resolution.lower().split("x")
        assert len(parts) == 2, f"--resolution must be WxH, got '{args.resolution}'"
        img_w, img_h = int(parts[0]), int(parts[1])
    else:
        img_w = args.image_width
        img_h = args.image_height

    # List meshes
    human_map = _list_mesh_paths(human_dir)
    object_map = _list_mesh_paths(object_dir)
    if not human_map:
        raise RuntimeError(f"No human meshes found in {human_dir}")
    if not object_map:
        raise RuntimeError(f"No object meshes found in {object_dir}")

    common_frames = sorted(set(human_map.keys()) & set(object_map.keys()))
    if not common_frames:
        raise RuntimeError("No common frame indices between human and object meshes.")
    if args.max_frames > 0:
        common_frames = common_frames[: args.max_frames]

    panel_h = args.max_height if args.max_height > 0 else 0

    rendered_frames: list[np.ndarray] = []

    for frame_idx in tqdm(common_frames, desc="rendering CARI4D"):
        # Load human mesh
        hm = trimesh.load(str(human_map[frame_idx]), force="mesh", process=False)
        h_verts = np.asarray(hm.vertices, dtype=np.float64)
        h_faces = np.asarray(hm.faces, dtype=np.int32)

        # Load object mesh
        om = trimesh.load(str(object_map[frame_idx]), force="mesh", process=False)
        o_verts = np.asarray(om.vertices, dtype=np.float64)
        o_faces = np.asarray(om.faces, dtype=np.int32)

        # Flip Y
        if args.flip_y:
            h_verts[:, 1] = -h_verts[:, 1]
            o_verts[:, 1] = -o_verts[:, 1]

        mesh_list = [
            (o_verts, o_faces, object_color),
            (h_verts, h_faces, human_color),
        ]

        frame = render_meshes_white_bg(
            mesh_list, fx, fy, cx, cy, img_h, img_w,
        )

        if panel_h > 0:
            frame = resize_to_height(frame, panel_h)
        rendered_frames.append(frame)

    if not rendered_frames:
        raise RuntimeError("No frames rendered.")

    print(f"Rendered {len(rendered_frames)} frames")
    export_video(rendered_frames, output_path, fps=args.fps)
    export_gif(rendered_frames, output_path.with_suffix(".gif"), fps=args.fps, num_rows=1)


if __name__ == "__main__":
    main()
