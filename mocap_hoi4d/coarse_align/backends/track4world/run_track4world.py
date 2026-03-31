#!/usr/bin/env python3
"""Standalone Track4World inference script.

Designed to run inside the ``track4world`` conda environment via subprocess.
Produces dense per-frame point maps (T, H, W, 3) for downstream alignment.

Usage (called by the track4world backend):
    conda run -n track4world python run_track4world.py \
        --video /path/to/video.mp4 \
        --data-dir /path/to/output \
        --mask-dir /path/to/dynamic_masks \
        --track4world-dir ~/work/Track4World
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def run_track4world_inference(
    video_path: str,
    data_dir: str,
    mask_dir: str,
    track4world_dir: str,
    ckpt_path: str = "",
    mode: str = "3d_efep",
    coordinate: str = "world_depthanythingv3",
    image_size: int = 640,
    max_frames: int = 1000,
    inference_iters: int = 4,
):
    """Run Track4World and save dense per-frame point maps."""

    t4w_dir = Path(track4world_dir)
    sys.path.insert(0, str(t4w_dir))
    sys.path.insert(0, str(t4w_dir / "submodules"))

    import track4world.utils.basic
    import track4world.utils.improc
    import utils3d

    from demo import (
        read_mp4,
        load_model,
        forward_video3d_pair,
        save_efep,
    )

    config_path = str(t4w_dir / "track4world" / "config" / "eval" / "v1.json")
    with open(config_path) as f:
        config = json.load(f)

    if not ckpt_path:
        ckpt_path = str(t4w_dir / "checkpoints" / "track4world_da3.pth")

    class Args:
        pass

    args = Args()
    args.ckpt_init = ckpt_path
    args.mp4_path = video_path
    args.config_path = config_path
    args.save_base_dir = os.path.join(data_dir, "track4world")
    args.mode = mode
    args.vis_mode = "geometry"
    args.coordinate = coordinate
    args.use_original_backbone = False
    args.image_size = image_size
    args.max_frames = max_frames
    args.inference_iters = inference_iters
    args.Ts = -1
    args.query_frame = 0
    args.rate = 4
    args.conf_thr = 0.5
    args.bkg_opacity = 0.5
    args.vstack = False
    args.hstack = True

    os.makedirs(args.save_base_dir, exist_ok=True)

    # Load video
    rgbs, framerate = read_mp4(video_path)
    H_orig, W_orig = rgbs[0].shape[:2]

    if max_frames and len(rgbs) > max_frames:
        rgbs = rgbs[:max_frames]

    # Load dynamic masks
    mask_files = sorted(Path(mask_dir).glob("*.png"))

    scale = min(image_size / H_orig, image_size / W_orig)
    H, W = int(H_orig * scale), int(W_orig * scale)
    H, W = (H // 64) * 64, (W // 64) * 64
    print(f"Track4World inference: ({H_orig}x{W_orig}) -> ({H}x{W})")

    rgbs_resized = [
        cv2.resize(rgb, dsize=(W, H), interpolation=cv2.INTER_LINEAR)
        for rgb in rgbs
    ]

    masks_processed = []
    for m_path in mask_files[:len(rgbs)]:
        mask_img = cv2.imread(str(m_path))
        if mask_img is None:
            masks_processed.append(np.zeros((H, W), dtype=np.float32))
            continue
        mask_resized = cv2.resize(mask_img, (W, H), interpolation=cv2.INTER_NEAREST)
        is_dynamic = np.any(mask_resized > 0, axis=-1).astype(np.float32)
        masks_processed.append(is_dynamic)

    while len(masks_processed) < len(rgbs):
        masks_processed.append(np.zeros((H, W), dtype=np.float32))

    masks_tensor = torch.stack([torch.from_numpy(m) for m in masks_processed])
    rgbs_tensor = torch.stack(
        [torch.from_numpy(rgb).permute(2, 0, 1) for rgb in rgbs_resized]
    ).unsqueeze(0).float()

    # Load model and run inference
    model = load_model(args, config)

    print(f"Running Track4World {mode} inference...")
    t0 = time.time()
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            results, select_views = forward_video3d_pair(rgbs_tensor.cuda(), model, args)
    elapsed = time.time() - t0
    print(f"Track4World inference: {elapsed:.1f}s for {len(select_views)} frames")

    masks_tensor = masks_tensor[select_views]

    # Save standard Track4World outputs
    save_dir = os.path.join(args.save_base_dir, f"{mode}_output")
    save_efep(results, masks_tensor.cuda(), save_dir, W, H, args.vis_mode, args.coordinate)

    # Save dense point maps (T, H, W, 3) for alignment
    pointmaps = results["points"].cpu().numpy()
    pointmaps_path = os.path.join(args.save_base_dir, "all_pointmaps.npy")
    np.save(pointmaps_path, pointmaps)
    print(f"Saved dense pointmaps: {pointmaps_path} shape={pointmaps.shape}")

    # Save inference metadata
    meta = {
        "H_orig": H_orig,
        "W_orig": W_orig,
        "H_inf": H,
        "W_inf": W,
        "num_frames": len(select_views),
        "select_views": select_views,
        "scale_factor": scale,
        "coordinate": coordinate,
    }
    meta_path = os.path.join(args.save_base_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved metadata: {meta_path}")

    del model
    torch.cuda.empty_cache()
    print(f"Track4World complete: pointmaps={pointmaps.shape}")


def main():
    parser = argparse.ArgumentParser(description="Track4World inference")
    parser.add_argument("--video", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--track4world-dir", required=True)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--mode", default="3d_efep")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=1000)
    args = parser.parse_args()

    run_track4world_inference(
        video_path=args.video,
        data_dir=args.data_dir,
        mask_dir=args.mask_dir,
        track4world_dir=args.track4world_dir,
        ckpt_path=args.ckpt,
        mode=args.mode,
        image_size=args.image_size,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
