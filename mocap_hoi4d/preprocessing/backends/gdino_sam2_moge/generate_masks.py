#!/usr/bin/env python3
"""Standalone mask generation script using GroundingDINO + SAM2.

Designed to run inside the ``track4world`` conda environment via subprocess.
Produces per-frame human and object masks plus a combined dynamic mask
directory for Track4World consumption.

Usage (called by the gdino_sam2_moge backend):
    conda run -n track4world python generate_masks.py \
        --frames-dir /path/to/frames \
        --output-dir /path/to/output \
        --human-prompt "person." \
        --object-prompt "chair."
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def generate_masks(
    frames_dir: str,
    output_dir: str,
    human_prompt: str = "person.",
    object_prompt: str = "chair.",
    sam2_checkpoint: str = "",
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
    grounding_model_name: str = "IDEA-Research/grounding-dino-base",
):
    """Generate per-frame masks: detect on frame 0, then track with SAM2 video.

    Phase 1: GroundingDINO + SAM2 image predictor on frame 0 only.
    Phase 2: SAM2 video predictor propagates masks through all frames.
    """
    from PIL import Image as PILImage

    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    device = "cuda" if torch.cuda.is_available() else "cpu"

    human_mask_dir = os.path.join(output_dir, "masks", "human")
    object_mask_dir = os.path.join(output_dir, "masks", "object")
    dynamic_mask_dir = os.path.join(output_dir, "masks", "dynamic")
    os.makedirs(human_mask_dir, exist_ok=True)
    os.makedirs(object_mask_dir, exist_ok=True)
    os.makedirs(dynamic_mask_dir, exist_ok=True)

    frame_files = sorted(
        [f for f in os.listdir(frames_dir) if f.endswith((".png", ".jpg"))]
    )
    num_frames = len(frame_files)
    print(f"Mask generation: {num_frames} frames")

    # Read frame 0 dimensions
    frame0_path = os.path.join(frames_dir, frame_files[0])
    image_bgr = cv2.imread(frame0_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    H, W = image_rgb.shape[:2]

    # ==================================================================
    # Phase 1: Detect on frame 0 with GroundingDINO + SAM2 image predictor
    # ==================================================================
    print("Phase 1: Detecting human and object on frame 0...")

    sam2_img_model = build_sam2(sam2_config, sam2_checkpoint, device=device)
    sam2_img_predictor = SAM2ImagePredictor(sam2_img_model)

    # Try local cache first
    grounding_model_path = Path(
        "~/.cache/huggingface/hub/models--IDEA-Research--grounding-dino-base"
        "/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
    ).expanduser().resolve()
    if grounding_model_path.exists():
        processor = AutoProcessor.from_pretrained(grounding_model_path, local_files_only=True)
        grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            grounding_model_path, local_files_only=True
        ).to(device)
    else:
        processor = AutoProcessor.from_pretrained(grounding_model_name)
        grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            grounding_model_name
        ).to(device)

    text_prompt = f"{human_prompt} {object_prompt}"
    human_label = human_prompt.rstrip(".").strip().lower()
    object_label = object_prompt.rstrip(".").strip().lower()
    print(f"  Prompts: human='{human_label}', object='{object_label}'")

    image_pil = PILImage.fromarray(image_rgb)
    sam2_img_predictor.set_image(image_rgb)

    inputs = processor(
        images=image_pil, text=text_prompt, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image_pil.size[::-1]],
    )

    human_mask_0 = np.zeros((H, W), dtype=bool)
    object_mask_0 = np.zeros((H, W), dtype=bool)

    if results[0]["boxes"].shape[0] > 0:
        boxes = results[0]["boxes"].cpu().numpy()
        labels = results[0]["labels"]

        masks, _, _ = sam2_img_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes,
            multimask_output=False,
        )
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        for idx, label in enumerate(labels):
            label_clean = label.lower().strip()
            if human_label in label_clean:
                human_mask_0 |= masks[idx] > 0
            elif object_label in label_clean:
                object_mask_0 |= masks[idx] > 0

    print(f"  Frame 0: human={human_mask_0.sum()} px, object={object_mask_0.sum()} px")
    if not human_mask_0.any():
        print("  WARNING: No human detected on frame 0")
    if not object_mask_0.any():
        print("  WARNING: No object detected on frame 0")

    del sam2_img_model, sam2_img_predictor, grounding_model, processor
    torch.cuda.empty_cache()

    # ==================================================================
    # Phase 2: Convert frames to JPEG for SAM2 video predictor
    # ==================================================================
    jpeg_dir = os.path.join(output_dir, "_tmp_jpeg_frames")
    os.makedirs(jpeg_dir, exist_ok=True)
    print("Phase 2: Preparing JPEG frames for SAM2 video tracker...")
    for fi, fname in enumerate(frame_files):
        dst = os.path.join(jpeg_dir, f"{fi:05d}.jpg")
        if not os.path.exists(dst):
            img = cv2.imread(os.path.join(frames_dir, fname))
            cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # ==================================================================
    # Phase 3: Track masks with SAM2 video predictor
    # ==================================================================
    print("Phase 3: Tracking masks through video with SAM2...")

    video_predictor = build_sam2_video_predictor(
        sam2_config, sam2_checkpoint, device=device
    )

    inference_state = video_predictor.init_state(
        video_path=jpeg_dir,
        offload_video_to_cpu=True,
    )

    HUMAN_OBJ_ID = 1
    OBJECT_OBJ_ID = 2

    if human_mask_0.any():
        video_predictor.add_new_mask(
            inference_state, frame_idx=0, obj_id=HUMAN_OBJ_ID, mask=human_mask_0
        )
    if object_mask_0.any():
        video_predictor.add_new_mask(
            inference_state, frame_idx=0, obj_id=OBJECT_OBJ_ID, mask=object_mask_0
        )

    print(f"  Propagating across {num_frames} frames...")
    tracked_human: dict[int, np.ndarray] = {}
    tracked_object: dict[int, np.ndarray] = {}

    for frame_idx, obj_ids, mask_logits in video_predictor.propagate_in_video(
        inference_state
    ):
        masks_np = (mask_logits > 0.0).cpu().numpy()

        for oi, oid in enumerate(obj_ids):
            mask_small = masks_np[oi, 0]
            mask_full = cv2.resize(
                mask_small.astype(np.uint8), (W, H),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

            if oid == HUMAN_OBJ_ID:
                tracked_human[frame_idx] = mask_full
            elif oid == OBJECT_OBJ_ID:
                tracked_object[frame_idx] = mask_full

        if (frame_idx + 1) % 20 == 0:
            print(f"    Frame {frame_idx + 1}/{num_frames}")

    del video_predictor
    torch.cuda.empty_cache()

    # ==================================================================
    # Phase 4: Save all masks
    # ==================================================================
    print("Phase 4: Saving masks...")
    for fi, fname in enumerate(frame_files):
        stem = Path(fname).stem

        h_mask = tracked_human.get(fi, np.zeros((H, W), dtype=bool))
        o_mask = tracked_object.get(fi, np.zeros((H, W), dtype=bool))

        cv2.imwrite(
            os.path.join(human_mask_dir, f"{stem}.png"),
            (h_mask.astype(np.uint8) * 255),
        )
        cv2.imwrite(
            os.path.join(object_mask_dir, f"{stem}.png"),
            (o_mask.astype(np.uint8) * 255),
        )

        # Combined dynamic mask for Track4World
        dynamic = np.zeros((H, W, 3), dtype=np.uint8)
        dynamic[h_mask] = [255, 255, 255]
        dynamic[o_mask] = [255, 255, 255]
        cv2.imwrite(os.path.join(dynamic_mask_dir, f"{stem}.png"), dynamic)

    shutil.rmtree(jpeg_dir, ignore_errors=True)
    print(f"Mask generation complete: {num_frames} frames -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate masks with GroundingDINO + SAM2"
    )
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--human-prompt", default="person.")
    parser.add_argument("--object-prompt", default="chair.")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--sam2-checkpoint", default="")
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--grounding-model-name", default="IDEA-Research/grounding-dino-base")
    args = parser.parse_args()

    generate_masks(
        frames_dir=args.frames_dir,
        output_dir=args.output_dir,
        human_prompt=args.human_prompt,
        object_prompt=args.object_prompt,
        sam2_checkpoint=args.sam2_checkpoint,
        sam2_config=args.sam2_config,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        grounding_model_name=args.grounding_model_name,
    )


if __name__ == "__main__":
    main()
