"""SAM3 video segmentation – mask extraction.

Migrated from ``_legacy/tools/get_video_masks.py``.
Core logic for running SAM3 video predictor with text/point/box prompts.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image


# ── Frame I/O ────────────────────────────────────────────────────────────

def get_video_frame_shape(video_path: Path) -> tuple[int, int]:
    """Return (height, width) of the first frame."""
    if video_path.is_dir():
        frame_files = sorted(video_path.glob("*.jpg"))
        if not frame_files:
            raise ValueError(f"No .jpg frames in directory: {video_path}")
        with Image.open(frame_files[0]) as img:
            width, height = img.size
        return height, width

    if video_path.suffix.lower() == ".mp4":
        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise ValueError(f"Failed to read first frame: {video_path}")
        return frame.shape[:2]

    raise ValueError(f"Unsupported video path: {video_path}")


def export_frames(video_path: Path, output_dir: Path) -> int:
    """Export video frames as JPEG images. Returns frame count."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_path.is_dir():
        frame_files = sorted(video_path.glob("*.jpg"))
        if not frame_files:
            raise ValueError(f"No .jpg frames in directory: {video_path}")
        for idx, ff in enumerate(frame_files):
            with Image.open(ff) as img:
                img.convert("RGB").save(output_dir / f"{idx:05d}.jpg")
        return len(frame_files)

    if video_path.suffix.lower() == ".mp4":
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(frame_rgb).save(output_dir / f"{idx:05d}.jpg")
            idx += 1
        cap.release()
        if idx == 0:
            raise ValueError(f"Failed to decode frames from video: {video_path}")
        return idx

    raise ValueError(f"Unsupported video path: {video_path}")


def get_video_fps(video_path: Path) -> float:
    if video_path.suffix.lower() != ".mp4":
        return 30.0
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 30.0


# ── Prompt parsing ───────────────────────────────────────────────────────

def parse_points_and_labels(
    points_str: str,
    labels_str: str,
    img_width: int,
    img_height: int,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    points_str = points_str.strip()
    labels_str = labels_str.strip()

    if not points_str:
        return None, None

    points_abs: list[list[float]] = []
    for item in points_str.split(";"):
        item = item.strip()
        if not item:
            continue
        values = [v.strip() for v in item.split(",")]
        if len(values) != 2:
            raise ValueError(f"Invalid point '{item}': expected x,y")
        points_abs.append([float(values[0]), float(values[1])])

    if not points_abs:
        return None, None

    if labels_str:
        labels = [int(v.strip()) for v in labels_str.split(",") if v.strip()]
        if len(labels) != len(points_abs):
            raise ValueError(f"Labels count {len(labels)} != points count {len(points_abs)}")
    else:
        labels = [1] * len(points_abs)

    points_rel = [[x / img_width, y / img_height] for x, y in points_abs]
    return (
        torch.tensor(points_rel, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.int32),
    )


def parse_box_xywh(
    box_str: str,
    img_width: int,
    img_height: int,
) -> Optional[torch.Tensor]:
    box_str = box_str.strip()
    if not box_str:
        return None

    values = [v.strip() for v in box_str.split(",") if v.strip()]
    if len(values) != 4:
        raise ValueError(f"Invalid box '{box_str}': expected x,y,w,h")

    x, y, w, h = [float(v) for v in values]
    if w <= 0 or h <= 0:
        raise ValueError(f"Box w/h must be > 0: {box_str}")

    box_rel = [x / img_width, y / img_height, w / img_width, h / img_height]
    return torch.tensor([box_rel], dtype=torch.float32)


# ── SAM3 predictor interaction ───────────────────────────────────────────

def propagate_in_video(predictor, session_id: str) -> dict[int, dict]:
    outputs: dict[int, dict] = {}
    for response in predictor.handle_stream_request(
        request={"type": "propagate_in_video", "session_id": session_id}
    ):
        outputs[response["frame_index"]] = response["outputs"]
    return outputs


def run_prompt(
    predictor,
    session_id: str,
    prompt_text: str,
    points_tensor: Optional[torch.Tensor] = None,
    labels_tensor: Optional[torch.Tensor] = None,
    box_tensor: Optional[torch.Tensor] = None,
) -> dict[int, dict]:
    predictor.handle_request(
        request={"type": "reset_session", "session_id": session_id}
    )

    if points_tensor is not None:
        predictor.handle_request(
            request={
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": "visual",
            }
        )
        propagate_in_video(predictor, session_id)

    add_prompt_request: dict = {
        "type": "add_prompt",
        "session_id": session_id,
        "frame_index": 0,
    }
    if prompt_text.strip():
        add_prompt_request["text"] = prompt_text
    if points_tensor is not None:
        add_prompt_request["points"] = points_tensor
        add_prompt_request["point_labels"] = labels_tensor
        add_prompt_request["obj_id"] = 1
    if box_tensor is not None:
        add_prompt_request["bounding_boxes"] = box_tensor
        add_prompt_request["bounding_box_labels"] = torch.tensor([1], dtype=torch.int64)

    predictor.handle_request(request=add_prompt_request)
    return propagate_in_video(predictor, session_id)


# ── Mask writing ─────────────────────────────────────────────────────────

def _to_numpy_mask(mask) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    return mask


def write_masks(
    outputs_per_frame: dict[int, dict],
    out_dir: Path,
    default_shape: tuple[int, int],
) -> list[tuple[int, int, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[tuple[int, int, Path]] = []

    max_idx = max(outputs_per_frame.keys()) if outputs_per_frame else -1

    for fidx in range(max_idx + 1):
        frame_outputs = outputs_per_frame.get(fidx, {})
        out_masks = frame_outputs.get("out_binary_masks")
        out_obj_ids = frame_outputs.get("out_obj_ids")

        if out_masks is None or len(out_masks) == 0:
            continue

        if out_obj_ids is None:
            obj_ids = list(range(len(out_masks)))
        elif isinstance(out_obj_ids, torch.Tensor):
            obj_ids = [int(v) for v in out_obj_ids.detach().cpu().tolist()]
        elif isinstance(out_obj_ids, np.ndarray):
            obj_ids = [int(v) for v in out_obj_ids.tolist()]
        else:
            obj_ids = [int(v) for v in out_obj_ids]

        for midx, mask in enumerate(out_masks):
            mask_np = _to_numpy_mask(mask)
            if mask_np.shape != default_shape:
                mask_np = cv2.resize(
                    mask_np.astype(np.float32),
                    (default_shape[1], default_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask_bin = (np.asarray(mask_np) > 0).astype(np.uint8) * 255
            if not mask_bin.any():
                continue

            obj_id = obj_ids[midx] if midx < len(obj_ids) else midx
            mask_path = out_dir / f"frame_{fidx:05d}_obj_{int(obj_id):04d}.png"
            Image.fromarray(mask_bin).save(mask_path)
            written.append((fidx, int(obj_id), mask_path))

    return written


# ── Preview helpers ──────────────────────────────────────────────────────

def export_per_frame_masked_preview(
    frames_dir: Path,
    mask_items: list[tuple[int, int, Path]],
    output_dir: Path,
    num_frames: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_to_masks: dict[int, list[Path]] = {}
    for fidx, _, mpath in mask_items:
        frame_to_masks.setdefault(fidx, []).append(mpath)

    for fidx in range(num_frames):
        fp = frames_dir / f"{fidx:05d}.jpg"
        if not fp.exists():
            continue
        frame = np.array(Image.open(fp).convert("RGB"), dtype=np.uint8)
        merged = np.zeros(frame.shape[:2], dtype=np.uint8)
        for mp in frame_to_masks.get(fidx, []):
            if mp.exists():
                m = np.array(Image.open(mp).convert("L"), dtype=np.uint8)
                merged = np.maximum(merged, (m > 0).astype(np.uint8) * 255)
        masked = frame * ((merged > 0).astype(np.uint8)[..., None])
        Image.fromarray(masked).save(output_dir / f"{fidx:05d}.png")


def create_preview_video(
    frames_dir: Path,
    human_preview_dir: Path,
    object_preview_dir: Path,
    output_video_path: Path,
    fps: float,
) -> None:
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "%05d.jpg"),
        "-framerate", str(fps),
        "-i", str(human_preview_dir / "%05d.png"),
        "-framerate", str(fps),
        "-i", str(object_preview_dir / "%05d.png"),
        "-filter_complex", "[0:v][1:v][2:v]hstack=inputs=3[v]",
        "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True)


# ── Top-level mask extraction function ────────────────────────────────────

def run_sam3_masks(
    checkpoint: str | None,
    video_path: str,
    output_dir: str,
    human_prompt: str,
    object_prompt: str,
    human_points: str = "",
    human_point_labels: str = "",
    object_points: str = "",
    object_point_labels: str = "",
    human_box_xywh: str = "",
    object_box_xywh: str = "",
) -> None:
    """Run SAM3 video predictor to extract human and object masks.

    Parameters match the legacy CLI arguments.
    """
    from sam3.model_builder import build_sam3_video_predictor

    video_p = Path(video_path).expanduser().resolve()
    output_p = Path(output_dir).expanduser().resolve()

    if not video_p.exists():
        raise FileNotFoundError(f"Video not found: {video_p}")

    video_fps = get_video_fps(video_p)
    exported_count = export_frames(video_p, output_p / "frames")
    print(f"Exported {exported_count} frames to {output_p / 'frames'}")

    if torch.cuda.device_count() == 0:
        raise RuntimeError("SAM3 requires CUDA but no devices found.")

    predictor = build_sam3_video_predictor(
        checkpoint_path=checkpoint,
        gpus_to_use=[torch.cuda.current_device()],
    )
    session_id = None

    try:
        response = predictor.handle_request(
            request={"type": "start_session", "resource_path": str(video_p)}
        )
        session_id = response["session_id"]

        frame_shape = get_video_frame_shape(video_p)
        fh, fw = frame_shape

        human_pts, human_lbls = parse_points_and_labels(
            human_points, human_point_labels, fw, fh)
        object_pts, object_lbls = parse_points_and_labels(
            object_points, object_point_labels, fw, fh)
        human_box = parse_box_xywh(human_box_xywh, fw, fh)
        object_box = parse_box_xywh(object_box_xywh, fw, fh)

        # Human masks
        human_outputs = run_prompt(
            predictor, session_id, human_prompt,
            points_tensor=human_pts, labels_tensor=human_lbls,
            box_tensor=human_box,
        )
        human_mask_dir = output_p / "human"
        human_items = write_masks(human_outputs, human_mask_dir, frame_shape)
        export_per_frame_masked_preview(
            output_p / "frames", human_items,
            output_p / "human_preview", exported_count,
        )

        # Object masks
        object_outputs = run_prompt(
            predictor, session_id, object_prompt,
            points_tensor=object_pts, labels_tensor=object_lbls,
            box_tensor=object_box,
        )
        object_mask_dir = output_p / "object"
        object_items = write_masks(object_outputs, object_mask_dir, frame_shape)
        export_per_frame_masked_preview(
            output_p / "frames", object_items,
            output_p / "object_preview", exported_count,
        )

        # Preview video
        create_preview_video(
            output_p / "frames",
            output_p / "human_preview",
            output_p / "object_preview",
            output_p / "merged_horizontal.mp4",
            fps=video_fps,
        )
    finally:
        if session_id is not None:
            predictor.handle_request(
                request={"type": "close_session", "session_id": session_id}
            )
        predictor.shutdown()
