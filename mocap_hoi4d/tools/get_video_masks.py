import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_video_predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-frame human/object masks from a video using SAM 3 prompts."
    )
    parser.add_argument(
        "--checkpoint-path",
        required=True,
        help="Path to the SAM 3 video predictor checkpoint file (e.g. .pth).",
    )
    parser.add_argument(
        "--video-path",
        required=True,
        help="Path to an MP4 video file or a directory of JPEG frames.",
    )
    parser.add_argument(
        "--human-prompt",
        default="",
        help='Optional human text prompt (for example: "person").',
    )
    parser.add_argument(
        "--object-prompt",
        default="",
        help='Optional object text prompt (for example: "shoe").',
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory where masks will be written.",
    )
    parser.add_argument(
        "--human-points",
        default="",
        help='Optional human point prompt coordinates in absolute pixels: "x1,y1;x2,y2".',
    )
    parser.add_argument(
        "--human-point-labels",
        default="",
        help='Optional labels for --human-points: "1,0" (1=positive, 0=negative). Defaults to all 1s.',
    )
    parser.add_argument(
        "--object-points",
        default="",
        help='Optional object point prompt coordinates in absolute pixels: "x1,y1;x2,y2".',
    )
    parser.add_argument(
        "--object-point-labels",
        default="",
        help='Optional labels for --object-points: "1,0" (1=positive, 0=negative). Defaults to all 1s.',
    )
    parser.add_argument(
        "--human-box-xywh",
        default="",
        help='Optional human box prompt in absolute pixels: "x,y,w,h".',
    )
    parser.add_argument(
        "--object-box-xywh",
        default="",
        help='Optional object box prompt in absolute pixels: "x,y,w,h".',
    )
    return parser.parse_args()


def get_video_frame_shape(video_path: Path) -> tuple[int, int]:
    if video_path.is_dir():
        frame_files = sorted(video_path.glob("*.jpg"))
        if not frame_files:
            raise ValueError(f"No .jpg frames found in directory: {video_path}")
        with Image.open(frame_files[0]) as img:
            width, height = img.size
        return height, width

    if video_path.suffix.lower() == ".mp4":
        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise ValueError(f"Failed to read first frame from video: {video_path}")
        height, width = frame.shape[:2]
        return height, width

    raise ValueError(
        f"Unsupported --video-path: {video_path}. Use an MP4 file or a directory of JPEG frames."
    )


def export_frames(video_path: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_path.is_dir():
        frame_files = sorted(video_path.glob("*.jpg"))
        if not frame_files:
            raise ValueError(f"No .jpg frames found in directory: {video_path}")

        for frame_idx, frame_file in enumerate(frame_files):
            with Image.open(frame_file) as img:
                rgb_img = img.convert("RGB")
                rgb_img.save(output_dir / f"{frame_idx:05d}.jpg")
        return len(frame_files)

    if video_path.suffix.lower() == ".mp4":
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(frame_rgb).save(output_dir / f"{frame_idx:05d}.jpg")
            frame_idx += 1
        cap.release()

        if frame_idx == 0:
            raise ValueError(f"Failed to decode any frames from video: {video_path}")
        return frame_idx

    raise ValueError(
        f"Unsupported --video-path: {video_path}. Use an MP4 file or a directory of JPEG frames."
    )


def get_video_fps(video_path: Path) -> float:
    if video_path.suffix.lower() != ".mp4":
        return 30.0

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps is None or fps <= 0:
        return 30.0
    return float(fps)


def propagate_in_video(predictor, session_id: str) -> dict[int, dict]:
    outputs_per_frame: dict[int, dict] = {}
    for response in predictor.handle_stream_request(
        request={
            "type": "propagate_in_video",
            "session_id": session_id,
        }
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]
    return outputs_per_frame


def parse_points_and_labels(
    points_str: str,
    labels_str: str,
    img_width: int,
    img_height: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    points_str = points_str.strip()
    labels_str = labels_str.strip()

    if not points_str:
        if labels_str:
            raise ValueError("Point labels were provided but no point coordinates were provided.")
        return None, None

    points_abs: list[list[float]] = []
    for item in points_str.split(";"):
        item = item.strip()
        if not item:
            continue
        values = [value.strip() for value in item.split(",")]
        if len(values) != 2:
            raise ValueError(
                f"Invalid point '{item}'. Expected format x,y and points separated by ';'."
            )
        x, y = float(values[0]), float(values[1])
        points_abs.append([x, y])

    if not points_abs:
        return None, None

    if labels_str:
        labels = [int(v.strip()) for v in labels_str.split(",") if v.strip() != ""]
        if len(labels) != len(points_abs):
            raise ValueError(
                "Number of point labels must match number of points. "
                f"Got {len(labels)} labels for {len(points_abs)} points."
            )
        if any(label not in (0, 1) for label in labels):
            raise ValueError("Point labels must be 0 (negative) or 1 (positive).")
    else:
        labels = [1] * len(points_abs)

    points_rel = [[x / img_width, y / img_height] for x, y in points_abs]
    points_tensor = torch.tensor(points_rel, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.int32)
    return points_tensor, labels_tensor


def parse_box_xywh(
    box_str: str,
    img_width: int,
    img_height: int,
) -> torch.Tensor | None:
    box_str = box_str.strip()
    if not box_str:
        return None

    values = [value.strip() for value in box_str.split(",") if value.strip() != ""]
    if len(values) != 4:
        raise ValueError(
            f"Invalid box '{box_str}'. Expected format x,y,w,h in absolute pixels."
        )

    x, y, w, h = [float(v) for v in values]
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid box '{box_str}'. Width and height must be > 0.")

    box_rel = [x / img_width, y / img_height, w / img_width, h / img_height]
    return torch.tensor([box_rel], dtype=torch.float32)


def validate_prompt_mode(
    target_name: str,
    text_prompt: str,
    points_tensor: torch.Tensor | None,
    box_tensor: torch.Tensor | None,
) -> None:
    has_text = bool(text_prompt.strip())
    has_points = points_tensor is not None
    has_box = box_tensor is not None
    selected = int(has_text) + int(has_points) + int(has_box)

    if selected != 1:
        raise ValueError(
            f"{target_name}: exactly one prompt type must be provided: "
            "text OR points OR box."
        )


def _to_numpy_mask(mask) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    return mask


def write_masks(outputs_per_frame: dict[int, dict], out_dir: Path, default_shape: tuple[int, int]) -> list[tuple[int, int, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written_masks: list[tuple[int, int, Path]] = []

    if outputs_per_frame:
        max_frame_index = max(outputs_per_frame.keys())
    else:
        max_frame_index = -1

    for frame_idx in range(max_frame_index + 1):
        frame_outputs = outputs_per_frame.get(frame_idx, {})
        out_binary_masks = frame_outputs.get("out_binary_masks")
        out_obj_ids = frame_outputs.get("out_obj_ids")

        if out_binary_masks is None or len(out_binary_masks) == 0:
            continue

        if out_obj_ids is None:
            obj_ids = list(range(len(out_binary_masks)))
        elif isinstance(out_obj_ids, torch.Tensor):
            obj_ids = [int(v) for v in out_obj_ids.detach().cpu().tolist()]
        elif isinstance(out_obj_ids, np.ndarray):
            obj_ids = [int(v) for v in out_obj_ids.tolist()]
        else:
            obj_ids = [int(v) for v in out_obj_ids]

        for mask_idx, mask in enumerate(out_binary_masks):
            mask_np = _to_numpy_mask(mask)
            if mask_np.shape != default_shape:
                mask_np = cv2.resize(
                    mask_np.astype(np.float32),
                    (default_shape[1], default_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask_np = np.asarray(mask_np)

            mask_bin = np.greater(mask_np, 0).astype(np.uint8) * 255
            if not mask_bin.any():
                continue

            obj_id = obj_ids[mask_idx] if mask_idx < len(obj_ids) else mask_idx
            mask_path = out_dir / f"frame_{frame_idx:05d}_obj_{int(obj_id):04d}.png"
            Image.fromarray(mask_bin).save(mask_path)
            written_masks.append((frame_idx, int(obj_id), mask_path))

    return written_masks


def export_masked_images(frames_dir: Path, mask_items: list[tuple[int, int, Path]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for frame_idx, obj_id, mask_path in mask_items:
        frame_path = frames_dir / f"{frame_idx:05d}.jpg"
        if not frame_path.exists() or not mask_path.exists():
            continue

        frame = np.array(Image.open(frame_path).convert("RGB"), dtype=np.uint8)
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
        mask_binary = (mask > 0).astype(np.uint8)

        masked = frame * mask_binary[..., None]
        Image.fromarray(masked).save(output_dir / f"frame_{frame_idx:05d}_obj_{obj_id:04d}.png")


def export_per_frame_masked_preview(
    frames_dir: Path,
    mask_items: list[tuple[int, int, Path]],
    output_dir: Path,
    num_frames: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_to_masks: dict[int, list[Path]] = {}
    for frame_idx, _, mask_path in mask_items:
        frame_to_masks.setdefault(frame_idx, []).append(mask_path)

    for frame_idx in range(num_frames):
        frame_path = frames_dir / f"{frame_idx:05d}.jpg"
        if not frame_path.exists():
            continue

        frame = np.array(Image.open(frame_path).convert("RGB"), dtype=np.uint8)
        merged_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        for mask_path in frame_to_masks.get(frame_idx, []):
            if not mask_path.exists():
                continue
            mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
            merged_mask = np.maximum(merged_mask, (mask > 0).astype(np.uint8) * 255)

        masked = frame * ((merged_mask > 0).astype(np.uint8)[..., None])
        Image.fromarray(masked).save(output_dir / f"{frame_idx:05d}.png")


def create_horizontal_triptych_video(
    frames_dir: Path,
    human_preview_dir: Path,
    object_preview_dir: Path,
    output_video_path: Path,
    fps: float,
) -> None:
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "%05d.jpg"),
        "-framerate",
        str(fps),
        "-i",
        str(human_preview_dir / "%05d.png"),
        "-framerate",
        str(fps),
        "-i",
        str(object_preview_dir / "%05d.png"),
        "-filter_complex",
        "[0:v][1:v][2:v]hstack=inputs=3[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True)


def run_prompt(
    predictor,
    session_id: str,
    prompt_text: str,
    points_tensor: torch.Tensor | None = None,
    labels_tensor: torch.Tensor | None = None,
    box_tensor: torch.Tensor | None = None,
) -> dict[int, dict]:
    _ = predictor.handle_request(
        request={
            "type": "reset_session",
            "session_id": session_id,
        }
    )

    if points_tensor is not None:
        _ = predictor.handle_request(
            request={
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": "visual",
            }
        )
        _ = propagate_in_video(predictor, session_id)

    add_prompt_request = {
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

    _ = predictor.handle_request(request=add_prompt_request)

    return propagate_in_video(predictor, session_id)


def main() -> None:
    args = parse_args()
    video_path = Path(args.video_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"--video-path does not exist: {video_path}")

    video_fps = get_video_fps(video_path)
    exported_frames_count = export_frames(video_path, output_dir / "frames")
    print(f"Exported {exported_frames_count} frames to {output_dir / 'frames'}")

    if torch.cuda.device_count() == 0:
        raise RuntimeError("No CUDA devices found. This SAM 3 video predictor setup requires GPU.")

    predictor = build_sam3_video_predictor(checkpoint_path=args.checkpoint_path, gpus_to_use=[torch.cuda.current_device()])
    session_id = None

    try:
        response = predictor.handle_request(
            request={
                "type": "start_session",
                "resource_path": str(video_path),
            }
        )
        session_id = response["session_id"]

        frame_shape = get_video_frame_shape(video_path)
        frame_height, frame_width = frame_shape[0], frame_shape[1]

        human_points_tensor, human_labels_tensor = parse_points_and_labels(
            args.human_points,
            args.human_point_labels,
            img_width=frame_width,
            img_height=frame_height,
        )
        object_points_tensor, object_labels_tensor = parse_points_and_labels(
            args.object_points,
            args.object_point_labels,
            img_width=frame_width,
            img_height=frame_height,
        )
        human_box_tensor = parse_box_xywh(
            args.human_box_xywh,
            img_width=frame_width,
            img_height=frame_height,
        )
        object_box_tensor = parse_box_xywh(
            args.object_box_xywh,
            img_width=frame_width,
            img_height=frame_height,
        )

        validate_prompt_mode(
            "human",
            args.human_prompt,
            human_points_tensor,
            human_box_tensor,
        )
        validate_prompt_mode(
            "object",
            args.object_prompt,
            object_points_tensor,
            object_box_tensor,
        )

        human_outputs = run_prompt(
            predictor,
            session_id,
            args.human_prompt,
            points_tensor=human_points_tensor,
            labels_tensor=human_labels_tensor,
            box_tensor=human_box_tensor,
        )
        human_mask_dir = output_dir / "human"
        human_mask_items = write_masks(human_outputs, human_mask_dir, frame_shape)
        export_masked_images(output_dir / "frames", human_mask_items, output_dir / "human_masked")
        export_per_frame_masked_preview(
            output_dir / "frames",
            human_mask_items,
            output_dir / "human_preview",
            exported_frames_count,
        )

        object_outputs = run_prompt(
            predictor,
            session_id,
            args.object_prompt,
            points_tensor=object_points_tensor,
            labels_tensor=object_labels_tensor,
            box_tensor=object_box_tensor,
        )
        object_mask_dir = output_dir / "object"
        object_mask_items = write_masks(object_outputs, object_mask_dir, frame_shape)
        export_masked_images(output_dir / "frames", object_mask_items, output_dir / "object_masked")
        export_per_frame_masked_preview(
            output_dir / "frames",
            object_mask_items,
            output_dir / "object_preview",
            exported_frames_count,
        )

        merged_video_path = output_dir / "merged_horizontal.mp4"
        create_horizontal_triptych_video(
            output_dir / "frames",
            output_dir / "human_preview",
            output_dir / "object_preview",
            merged_video_path,
            fps=video_fps,
        )
        print(f"Saved merged preview video to {merged_video_path}")

    finally:
        if session_id is not None:
            _ = predictor.handle_request(
                request={
                    "type": "close_session",
                    "session_id": session_id,
                }
            )
        predictor.shutdown()


if __name__ == "__main__":
    main()
