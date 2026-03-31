"""Run GVHMR to reconstruct SMPL parameters from an input video.

This script wraps the GVHMR demo pipeline to:
  1. Run preprocessing (tracking, vitpose, vit features, visual odometry).
  2. Run the GVHMR model to predict SMPL parameters.
  3. Save the SMPL parameters as an .npz file compatible with the downstream
     ``align_smpl_to_depths.py`` pipeline.

Usage:
    conda activate ~/work/envs/gvhmr
    python mocap_hoi4d/tools/run_gvhmr.py \
        --video assets/lift-chair.mp4 \
        --output-dir outputs/lift-chair/gvhmr \
        [--static-cam] [--use-dpvo] [--f-mm 24]

Outputs (written to --output-dir):
    - smpl_params_incam.npz   (camera-space SMPL params for downstream alignment)
    - smpl_params_global.npz  (world-space SMPL params)
    - hmr4d_results.pt        (raw GVHMR prediction, including net_outputs)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# human_recon/backends/gvhmr/ → backends → human_recon → mocap_hoi4d → project_root
GVHMR_ROOT = Path(__file__).resolve().parents[4] / "GVHMR"


def _ensure_gvhmr_on_path():
    """Make sure the GVHMR package (``hmr4d``) is importable."""
    gvhmr_str = str(GVHMR_ROOT)
    if gvhmr_str not in sys.path:
        sys.path.insert(0, gvhmr_str)


def _save_smpl_npz(smpl_params: dict[str, torch.Tensor], out_path: Path, num_frames: int):
    """Convert a GVHMR smpl_params dict to a NumPy .npz compatible with
    ``align_smpl_to_depths.py``.

    GVHMR outputs SMPL-X params with:
        body_pose   : (F, 63)  – 21 joints × 3 axis-angle
        betas       : (F, 10)
        global_orient: (F, 3)  – root rotation axis-angle
        transl      : (F, 3)
    """
    save_dict: dict[str, np.ndarray] = {}
    for key, val in smpl_params.items():
        if isinstance(val, torch.Tensor):
            arr = val.detach().cpu().numpy()
        else:
            arr = np.asarray(val)
        save_dict[key] = arr.astype(np.float32)

    # Add frame_indices so downstream knows the mapping.
    save_dict["frame_indices"] = np.arange(num_frames, dtype=np.int32)
    np.savez_compressed(str(out_path), **save_dict)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run GVHMR on a video to get SMPL params.")
    ap.add_argument("--video", type=str, required=True, help="Path to the input video")
    ap.add_argument("--output-dir", type=str, required=True, help="Directory to write output files")
    ap.add_argument("-s", "--static-cam", action="store_true",
                    help="Skip visual odometry (for static cameras)")
    ap.add_argument("--use-dpvo", action="store_true",
                    help="Use DPVO instead of SimpleVO for visual odometry")
    ap.add_argument("--f-mm", type=int, default=None,
                    help="Focal length of full-frame camera in mm (None = auto)")
    ap.add_argument("--verbose", action="store_true",
                    help="Save intermediate visualisation videos")
    ap.add_argument("--render", action="store_true",
                    help="Render in-camera and global overlay videos")
    return ap.parse_args()


def run_gvhmr(args: argparse.Namespace):
    _ensure_gvhmr_on_path()

    # Change cwd to GVHMR root so that relative checkpoint paths resolve.
    prev_cwd = os.getcwd()
    os.chdir(GVHMR_ROOT)

    # -- Hydra config ------------------------------------------------------- #
    from hydra import initialize_config_module, compose
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.utils.pylogger import Log
    from hmr4d.utils.video_io_utils import (
        get_video_lwh,
        get_video_reader,
        get_writer,
    )
    from tqdm import tqdm

    # Import DemoPL early: its module-level MainStore.store() call registers
    # the "gvhmr_pl_demo" config node that demo.yaml references.
    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # noqa: F811

    video_path = Path(args.video).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    assert video_path.exists(), f"Video not found: {video_path}"
    length, width, height = get_video_lwh(str(video_path))
    Log.info(f"[Input] {video_path}  (L={length}, W={width}, H={height})")

    # Build Hydra config for GVHMR demo.
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        overrides = [
            f"video_name={video_path.stem}",
            f"static_cam={args.static_cam}",
            f"verbose={args.verbose}",
            f"use_dpvo={args.use_dpvo}",
            f"output_root={output_dir / '_gvhmr_internal'}",
        ]
        if args.f_mm is not None:
            overrides.append(f"f_mm={args.f_mm}")
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)
    Log.info(f"[GVHMR internal dir] {cfg.output_dir}")

    # Copy / re-encode input video to the expected location at 30 fps.
    if not Path(cfg.video_path).exists() or get_video_lwh(video_path)[0] != get_video_lwh(cfg.video_path)[0]:
        Log.info(f"[Copy Video] {video_path} -> {cfg.video_path}")
        reader = get_video_reader(str(video_path))
        writer = get_writer(cfg.video_path, fps=30, crf=23)
        for img in tqdm(reader, total=length, desc="Copy video"):
            writer.write_frame(img)
        writer.close()
        reader.close()

    # -- Preprocessing ------------------------------------------------------ #
    from hmr4d.utils.preproc import Tracker, Extractor, VitPoseExtractor, SimpleVO
    from hmr4d.utils.geo.hmr_cam import (
        get_bbx_xys_from_xyxy,
        estimate_K,
        convert_K_to_K4,
        create_camera_sensor,
    )
    from hmr4d.utils.geo_transform import compute_cam_angvel
    from pytorch3d.transforms import quaternion_to_matrix

    paths = cfg.paths

    # Bounding-box tracking.
    if not Path(paths.bbx).exists():
        Log.info("[Preprocess] Running tracker …")
        tracker = Tracker()
        bbx_xyxy = tracker.get_one_track(cfg.video_path).float()
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, paths.bbx)
        del tracker
    else:
        Log.info(f"[Preprocess] bbx from cache: {paths.bbx}")
    bbx_xys = torch.load(paths.bbx)["bbx_xys"]

    # VitPose.
    if not Path(paths.vitpose).exists():
        Log.info("[Preprocess] Running VitPose …")
        extractor = VitPoseExtractor()
        vitpose = extractor.extract(cfg.video_path, bbx_xys)
        torch.save(vitpose, paths.vitpose)
        del extractor
    else:
        Log.info(f"[Preprocess] vitpose from cache: {paths.vitpose}")

    # ViT image features.
    if not Path(paths.vit_features).exists():
        Log.info("[Preprocess] Extracting ViT features …")
        extractor = Extractor()
        vit_features = extractor.extract_video_features(cfg.video_path, bbx_xys)
        torch.save(vit_features, paths.vit_features)
        del extractor
    else:
        Log.info(f"[Preprocess] vit_features from cache: {paths.vit_features}")

    # Visual odometry.
    if not cfg.static_cam:
        if not Path(paths.slam).exists():
            if not cfg.use_dpvo:
                Log.info("[Preprocess] Running SimpleVO …")
                simple_vo = SimpleVO(cfg.video_path, scale=0.5, step=8, method="sift", f_mm=cfg.f_mm)
                vo_results = simple_vo.compute()
                torch.save(vo_results, paths.slam)
            else:
                Log.info("[Preprocess] Running DPVO …")
                from hmr4d.utils.preproc.slam import SLAMModel
                length_v, width_v, height_v = get_video_lwh(cfg.video_path)
                K_full = estimate_K(width_v, height_v)
                intrinsics = convert_K_to_K4(K_full)
                slam = SLAMModel(cfg.video_path, width_v, height_v, intrinsics, buffer=4000, resize=0.5)
                bar = tqdm(total=length_v, desc="DPVO")
                while True:
                    ret = slam.track()
                    if ret:
                        bar.update()
                    else:
                        break
                slam_results = slam.process()
                torch.save(slam_results, paths.slam)
        else:
            Log.info(f"[Preprocess] slam from cache: {paths.slam}")

    # -- Build data dict ---------------------------------------------------- #
    length_v, width_v, height_v = get_video_lwh(cfg.video_path)
    if cfg.static_cam:
        R_w2c = torch.eye(3).repeat(length_v, 1, 1)
    else:
        traj = torch.load(paths.slam)
        if cfg.use_dpvo:
            traj_quat = torch.from_numpy(traj[:, [6, 3, 4, 5]])
            R_w2c = quaternion_to_matrix(traj_quat).mT
        else:
            R_w2c = torch.from_numpy(traj[:, :3, :3])

    if cfg.f_mm is not None:
        K_fullimg = create_camera_sensor(width_v, height_v, cfg.f_mm)[2].repeat(length_v, 1, 1)
    else:
        K_fullimg = estimate_K(width_v, height_v).repeat(length_v, 1, 1)

    data = {
        "length": torch.tensor(length_v),
        "bbx_xys": torch.load(paths.bbx)["bbx_xys"],
        "kp2d": torch.load(paths.vitpose),
        "K_fullimg": K_fullimg,
        "cam_angvel": compute_cam_angvel(R_w2c),
        "f_imgseq": torch.load(paths.vit_features),
    }

    # -- GVHMR inference ---------------------------------------------------- #
    import hydra as _hydra
    from hmr4d.utils.net_utils import detach_to_cpu, to_cuda

    if not Path(paths.hmr4d_results).exists():
        Log.info("[GVHMR] Loading model & predicting …")
        model: DemoPL = _hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        tic = Log.sync_time()
        pred = model.predict(data, static_cam=cfg.static_cam)
        pred = detach_to_cpu(pred)
        elapsed = Log.sync_time() - tic
        data_time = data["length"].item() / 30
        Log.info(f"[GVHMR] Elapsed: {elapsed:.2f}s for data-length={data_time:.1f}s")
        torch.save(pred, paths.hmr4d_results)
        del model
        torch.cuda.empty_cache()
    else:
        Log.info(f"[GVHMR] Loading cached results: {paths.hmr4d_results}")
        pred = torch.load(paths.hmr4d_results)

    # -- Optional rendering ------------------------------------------------- #
    if args.render:
        from hmr4d.utils.video_io_utils import merge_videos_horizontal, save_video, read_video_np
        from hmr4d.utils.smplx_utils import make_smplx
        from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points
        from hmr4d.utils.geo.hmr_cam import create_camera_sensor as _create_camera_sensor
        from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
        from einops import einsum

        smplx_model = make_smplx("supermotion").cuda()
        smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
        faces_smpl = make_smplx("smpl").faces

        # In-camera render
        incam_video_path = Path(cfg.paths.incam_video)
        if not incam_video_path.exists():
            smplx_out = smplx_model(**to_cuda(pred["smpl_params_incam"]))
            pred_c_verts = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_out.vertices])
            K = pred["K_fullimg"][0]
            renderer = Renderer(width_v, height_v, device="cuda", faces=faces_smpl, K=K)
            reader = get_video_reader(cfg.video_path)
            writer = get_writer(str(incam_video_path), fps=30, crf=23)
            for i, img_raw in tqdm(enumerate(reader), total=length_v, desc="Rendering Incam"):
                img = renderer.render_mesh(pred_c_verts[i].cuda(), img_raw, [0.8, 0.8, 0.8])
                writer.write_frame(img)
            writer.close()
            reader.close()

        # Global render
        global_video_path = Path(cfg.paths.global_video)
        if not global_video_path.exists():
            J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").cuda()
            smplx_out = smplx_model(**to_cuda(pred["smpl_params_global"]))
            pred_ay_verts = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_out.vertices])

            def _move_to_start(verts):
                verts = verts.clone()
                offset = einsum(J_regressor, verts[0], "j v, v i -> j i")[0]
                offset[1] = verts[:, :, [1]].min()
                verts = verts - offset
                T = compute_T_ayfz2ay(einsum(J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
                verts = apply_T_on_points(verts, T)
                return verts

            verts_glob = _move_to_start(pred_ay_verts)
            joints_glob = einsum(J_regressor, verts_glob, "j v, l v i -> l j i")
            global_R, global_T, global_lights = get_global_cameras_static(
                verts_glob.cpu(), beta=2.0, cam_height_degree=20, target_center_height=1.0,
            )
            _, _, K_render = _create_camera_sensor(width_v, height_v, 24)
            renderer = Renderer(width_v, height_v, device="cuda", faces=faces_smpl, K=K_render)
            scale, cx, cz = get_ground_params_from_points(joints_glob[:, 0], verts_glob)
            renderer.set_ground(scale * 1.5, cx, cz)
            color = torch.ones(3).float().cuda() * 0.8
            writer = get_writer(str(global_video_path), fps=30, crf=23)
            for i in tqdm(range(length_v), desc="Rendering Global"):
                cameras = renderer.create_camera(global_R[i], global_T[i])
                img = renderer.render_with_ground(verts_glob[[i]], color[None], cameras, global_lights)
                writer.write_frame(img)
            writer.close()

        # Merge
        merged_path = Path(cfg.paths.incam_global_horiz_video)
        if not merged_path.exists() and incam_video_path.exists() and global_video_path.exists():
            merge_videos_horizontal(
                [str(incam_video_path), str(global_video_path)], str(merged_path)
            )

    # -- Save SMPL params as .npz ------------------------------------------ #
    num_frames = pred["smpl_params_incam"]["body_pose"].shape[0]

    incam_npz = output_dir / "smpl_params_incam.npz"
    _save_smpl_npz(pred["smpl_params_incam"], incam_npz, num_frames)
    Log.info(f"[Output] In-camera SMPL params: {incam_npz}")

    global_npz = output_dir / "smpl_params_global.npz"
    _save_smpl_npz(pred["smpl_params_global"], global_npz, num_frames)
    Log.info(f"[Output] Global SMPL params: {global_npz}")

    # Also copy the raw .pt results.
    raw_pt = output_dir / "hmr4d_results.pt"
    if not raw_pt.exists():
        import shutil
        shutil.copy2(paths.hmr4d_results, str(raw_pt))
    Log.info(f"[Output] Raw results: {raw_pt}")

    Log.info(f"[Done] All outputs in {output_dir}")

    # Restore cwd.
    os.chdir(prev_cwd)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    run_gvhmr(args)
