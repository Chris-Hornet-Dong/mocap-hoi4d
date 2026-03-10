import glob
import os
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from depth_anything_3.api import DepthAnything3


def _as_homogeneous44(ext: np.ndarray) -> np.ndarray:
    """
    Accept (4,4) or (3,4) extrinsic parameters, return (4,4) homogeneous matrix.
    """
    if ext.shape == (4, 4):
        return ext
    if ext.shape == (3, 4):
        H = np.eye(4, dtype=ext.dtype)
        H[:3, :4] = ext
        return H
    raise ValueError(f"extrinsic must be (4,4) or (3,4), got {ext.shape}")


def _depths_to_world_points_with_colors(
    depth: np.ndarray,
    K: np.ndarray,
    ext_w2c: np.ndarray,
    images_u8: np.ndarray,
    conf: np.ndarray | None,
    conf_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each frame, transform (u,v,1) through K^{-1} to get rays,
    multiply by depth to camera frame, then use (w2c)^{-1} to transform to world frame.
    Simultaneously extract colors.
    """
    N, H, W = depth.shape
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    ones = np.ones_like(us)
    pix = np.stack([us, vs, ones], axis=-1).reshape(-1, 3)  # (H*W,3)

    pts_all, col_all = [], []

    for i in range(N):
        d = depth[i]  # (H,W)
        valid = np.isfinite(d) & (d > 0)
        if conf is not None:
            valid &= conf[i] >= conf_thr
        if not np.any(valid):
            continue

        d_flat = d.reshape(-1)
        vidx = np.flatnonzero(valid.reshape(-1))

        K_inv = np.linalg.inv(K[i])  # (3,3)
        c2w = np.linalg.inv(_as_homogeneous44(ext_w2c[i]))  # (4,4)

        rays = K_inv @ pix[vidx].T  # (3,M)
        Xc = rays * d_flat[vidx][None, :]  # (3,M)
        Xc_h = np.vstack([Xc, np.ones((1, Xc.shape[1]))])
        Xw = (c2w @ Xc_h)[:3].T.astype(np.float32)  # (M,3)

        cols = images_u8[i].reshape(-1, 3)[vidx].astype(np.uint8)  # (M,3)
        cols = cols.astype(np.float32) / 255.0  # ply requires float32.

        pts_all.append(Xw)
        col_all.append(cols)

    if len(pts_all) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    return np.concatenate(pts_all, 0), np.concatenate(col_all, 0)


def export_ply(path, points, colors):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(path, pcd)


device = torch.device("cuda")
model = DepthAnything3.from_pretrained(os.path.expanduser("~/work/hf-assets/depth-anything/DA3METRIC-LARGE"))
# model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
model = model.to(device=device)
# example_path = "assets/examples/SOH"
# images = sorted(glob.glob(os.path.join(example_path, "*.png")))

output_dir = Path("outputs/tablesquare/depths-da3")

intrinsics, extrinsics = None, None

extrinsics = np.array([
    [ 9.9999988e-01, -1.6267190e-04,  4.4989388e-04, -2.8162107e-03],
    [ 1.6270534e-04,  1.0000000e+00, -7.4295473e-05,  1.7632992e-04],
    [-4.4988180e-04,  7.4368669e-05,  9.9999988e-01,  8.0948928e-04]
], dtype=np.float32)[None]
intrinsics = np.array([
    [287.79095,   0.     , 252.     ],
    [  0.     , 288.29468, 189.     ],
    [  0.     ,   0.     ,   1.     ],
], dtype=np.float32)[None]

for i in range(342):
    images = [
        f"outputs/tablesquare/masks/frames/{i:05d}.jpg",
    ]

    prediction = model.inference(images, intrinsics=intrinsics) #, extrinsics=extrinsics)

    image_path = images[0]

    points, colors = _depths_to_world_points_with_colors(
        prediction.depth,
        # prediction.intrinsics,
        # prediction.extrinsics,  # w2c
        intrinsics,
        extrinsics,
        prediction.processed_images,
        conf=None, # prediction.conf,
        conf_thr=0,
    )

    # K = prediction.intrinsics[0]
    # fx, fy = K[0, 0], K[1, 1]  # focal lengths
    # print(f"focal length: {fx}, {fy}")
    # print(f"extrinsics", prediction.extrinsics[0])
    # print(prediction.intrinsics[0])

    image_path_obj = Path(image_path)
    out_ply = output_dir / f"{image_path_obj.stem}_da3_depth.ply"
    export_ply(str(out_ply), points, colors)
    print(f"Saved: {out_ply}")

    # if intrinsics is None:
    #     intrinsics = prediction.intrinsics
    #     print("intr", intrinsics.shape)
    # if extrinsics is None:
    #     extrinsics = _as_homogeneous44(prediction.extrinsics[0])[None]
    #     print("extr", extrinsics.shape)
