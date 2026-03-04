#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import numpy as np
from pathlib import Path

try:
    from .io_utils import load_frames, load_mesh, parse_camera, render_points_debug
    from .optimizer import AlignObjectConfig, AlignObjectOptimizer
except ImportError:
    import sys

    _CUR = Path(__file__).resolve().parent
    _PARENT = _CUR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from align_object.io_utils import load_frames, load_mesh, parse_camera, render_points_debug
    from align_object.optimizer import AlignObjectConfig, AlignObjectOptimizer


def _parse_run_stages(raw: str) -> tuple[str, ...]:
    items = [s.strip() for s in str(raw).split(",") if s.strip()]
    if len(items) == 0:
        raise ValueError("--run-stages 不能为空")

    valid = {"1", "2", "3", "4"}
    dedup: list[str] = []
    for s in items:
        if s not in valid:
            raise ValueError(f"非法stage: {s}，仅支持 1,2,3,4")
        if s not in dedup:
            dedup.append(s)
    return tuple(dedup)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="四阶段优化物体姿态（scale 与逐帧 pose 联合）")
    parser.add_argument("--rgb-dir", required=True, type=str, help="原始图片目录")
    parser.add_argument("--mask-dir", required=True, type=str, help="object mask目录")
    parser.add_argument("--depth-dir", required=True, type=str, help="深度图目录（支持 get_video_depths 导出的 .npz）")
    parser.add_argument("--mesh", required=False, type=str, default=None, help="object mesh路径（debug-points 时可不传）")
    parser.add_argument("--center-offset-npy", type=str, default=None, help="可选：center_sam3d_ply.py 导出的中心位移npy，用于stage1平移初始化")
    parser.add_argument("--output-dir", required=True, type=str, help="输出目录")

    parser.add_argument("--intrinsics-json", type=str, default=None, help="可选：相机内参json (K或fx/fy/cx/cy)")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--depth-scale", type=float, default=1e-3, help="仅对图片深度有效，默认mm->m")

    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--stage1-num-frames", type=int, default=5)
    parser.add_argument("--stage1-iters", type=int, default=180)
    parser.add_argument("--stage1-lr", type=float, default=1e-2)

    parser.add_argument("--stage2-iters", type=int, default=80)
    parser.add_argument("--stage2-lr", type=float, default=8e-3)
    parser.add_argument("--stage2-icp-only", action="store_true", help="stage2 仅使用ICP(+时序平滑)优化，不使用可微渲染损失")
    parser.add_argument("--icp-resample-interval", type=int, default=20, help="所有stage中，ICP点采样更新间隔（迭代步）")

    parser.add_argument("--stage3-num-frames", type=int, default=5)
    parser.add_argument("--stage3-iters", type=int, default=120)
    parser.add_argument("--stage3-lr", type=float, default=7e-3)

    parser.add_argument("--stage1-frame-index", type=int, default=-1, help="单帧scale优化锚点帧，-1表示中间帧")
    parser.add_argument("--run-stages", type=str, default="1,2,3,4", help="指定执行的stage，例如 1,2 或 1,2,3,4")

    parser.add_argument("--mesh-surface-samples", type=int, default=3500)
    parser.add_argument("--icp-max-obs-points", type=int, default=2500)
    parser.add_argument("--render-mesh-max-vertices", type=int, default=3000, help="可微渲染使用的简化mesh最大顶点数；<=0表示不简化")

    parser.add_argument("--w-icp", type=float, default=1.0)
    parser.add_argument("--w-icp-visible-to-obs", type=float, default=1.0, help="可见表面点到观测点云的ICP损失权重")
    parser.add_argument("--w-rgb", type=float, default=0.25)
    parser.add_argument("--w-sil", type=float, default=0.8)
    parser.add_argument("--w-smooth-trans", type=float, default=4.0)
    parser.add_argument("--w-smooth-rot", type=float, default=2.0)

    parser.add_argument("--overwrite", action="store_true", help="忽略已有阶段npz缓存，强制重新优化")

    parser.add_argument("--debug-points", action="store_true", help="仅渲染mask点云与输入图横向对比，不做优化")
    parser.add_argument("--debug", action="store_true", help="优化调试模式：stage1/stage3 每次迭代保存预览图")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rgb_dir = Path(args.rgb_dir).expanduser().resolve()
    mask_dir = Path(args.mask_dir).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    mesh_path = Path(args.mesh).expanduser().resolve() if args.mesh else None
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    has_external_intr = bool(args.intrinsics_json) or any(v is not None for v in (args.fx, args.fy, args.cx, args.cy))
    K_default = None
    if has_external_intr:
        intr_json = Path(args.intrinsics_json).expanduser().resolve() if args.intrinsics_json else None
        cam = parse_camera(intrinsics_json=intr_json, fx=args.fx, fy=args.fy, cx=args.cx, cy=args.cy)
        K_default = cam.K

    frames = load_frames(
        rgb_dir=rgb_dir,
        mask_dir=mask_dir,
        depth_dir=depth_dir,
        K_default=K_default,
        depth_scale=float(args.depth_scale),
        max_frames=args.max_frames,
    )

    if args.debug_points:
        summary = render_points_debug(frames=frames, output_dir=output_dir / "debug_points", device=args.device)
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if mesh_path is None:
        raise ValueError("未提供 --mesh；优化模式下必须提供 mesh 路径")

    mesh = load_mesh(mesh_path)
    run_stages = _parse_run_stages(args.run_stages)

    initial_translation_offset_obj = None
    if args.center_offset_npy:
        center_offset_path = Path(args.center_offset_npy).expanduser().resolve()
        if not center_offset_path.exists():
            raise FileNotFoundError(f"center offset npy 不存在: {center_offset_path}")
        offset = np.load(str(center_offset_path), allow_pickle=False)
        offset = np.asarray(offset, dtype=np.float32).reshape(-1)
        if offset.shape[0] != 3:
            raise ValueError(f"center offset npy 形状非法，期望3个值，实际: {offset.shape}")
        initial_translation_offset_obj = offset

    cfg = AlignObjectConfig(
        output_dir=output_dir,
        device=args.device,
        seed=int(args.seed),
        stage1_num_frames=int(args.stage1_num_frames),
        stage1_iters=int(args.stage1_iters),
        stage1_lr=float(args.stage1_lr),
        stage2_iters=int(args.stage2_iters),
        stage2_lr=float(args.stage2_lr),
        stage2_icp_only=bool(args.stage2_icp_only),
        icp_resample_interval=max(1, int(args.icp_resample_interval)),
        stage3_num_frames=int(args.stage3_num_frames),
        stage3_iters=int(args.stage3_iters),
        stage3_lr=float(args.stage3_lr),
        stage1_frame_index=int(args.stage1_frame_index),
        initial_translation_offset_obj=initial_translation_offset_obj,
        run_stages=run_stages,
        mesh_surface_samples=int(args.mesh_surface_samples),
        icp_max_obs_points=int(args.icp_max_obs_points),
        render_mesh_max_vertices=int(args.render_mesh_max_vertices),
        w_icp=float(args.w_icp),
        w_icp_visible_to_obs=float(args.w_icp_visible_to_obs),
        w_rgb=float(args.w_rgb),
        w_sil=float(args.w_sil),
        w_smooth_trans=float(args.w_smooth_trans),
        w_smooth_rot=float(args.w_smooth_rot),
        debug=bool(args.debug),
        overwrite=bool(args.overwrite),
    )

    optimizer = AlignObjectOptimizer(cfg=cfg, mesh=mesh, frames=frames)
    scale, poses = optimizer.optimize()

    summary = {
        "mode": "optimize",
        "run_stages": list(run_stages),
        "scale": float(scale),
        "num_frames": len(poses),
        "pose_json": str((output_dir / "poses_wxyz.json").resolve()),
        "posed_mesh_dir": str((output_dir / "posed_mesh").resolve()),
        "overlay_dir": str((output_dir / "overlay").resolve()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
