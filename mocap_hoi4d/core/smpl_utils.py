"""SMPL / SMPL-X helper utilities.

Thin wrappers around ``smplx`` that work with our ``SmplParams`` dataclass.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import trimesh

from .types import CoordSys, SmplParams


def load_smpl_model(
    model_path: str,
    model_type: str = "smplx",
    gender: str = "neutral",
    num_betas: int = 10,
    use_pca: bool = False,
    flat_hand_mean: bool = True,
    batch_size: int = 1,
    device: str = "cuda",
    ext: str = "npz",
):
    """Load a SMPL / SMPL-X model using the ``smplx`` library.

    Returns
    -------
    model : smplx body model on the requested device.
    """
    import smplx

    model_path = os.path.expanduser(model_path)

    create_fn = {
        "smpl": smplx.create,
        "smplx": smplx.create,
    }[model_type]

    model = create_fn(
        model_path,
        model_type=model_type,
        gender=gender,
        num_betas=num_betas,
        use_pca=use_pca,
        flat_hand_mean=flat_hand_mean,
        batch_size=batch_size,
        ext=ext,
    ).to(device)

    return model


def forward_smpl(
    model,
    params: SmplParams,
    device: str = "cuda",
    return_vertices: bool = True,
    return_joints: bool = False,
):
    """Run SMPL forward pass for an entire sequence.

    Parameters
    ----------
    model : smplx body model (already on device).
    params : SmplParams with numpy arrays.
    device : torch device string.
    return_vertices : include output vertices.
    return_joints : include output joints.

    Returns
    -------
    dict with keys ``"vertices"`` (T, V, 3) and/or ``"joints"`` (T, J, 3)
    as numpy arrays in the same coord_sys as ``params``.
    """
    T = params.num_frames

    def _to_tensor(arr: Optional[np.ndarray], expand: bool = False) -> Optional[torch.Tensor]:
        if arr is None:
            return None
        t = torch.from_numpy(arr.astype(np.float32)).to(device)
        if expand and t.ndim == 1:
            t = t.unsqueeze(0).expand(T, -1)
        return t

    result = {}
    outputs = model(
        transl=_to_tensor(params.transl),
        global_orient=_to_tensor(params.global_orient),
        body_pose=_to_tensor(params.body_pose),
        betas=_to_tensor(params.betas, expand=True),
        left_hand_pose=_to_tensor(params.left_hand_pose),
        right_hand_pose=_to_tensor(params.right_hand_pose),
        return_verts=return_vertices,
    )

    if return_vertices:
        result["vertices"] = outputs.vertices.detach().cpu().numpy()
    if return_joints:
        result["joints"] = outputs.joints.detach().cpu().numpy()

    return result


def smpl_params_to_meshes(
    model,
    params: SmplParams,
    device: str = "cuda",
) -> list[trimesh.Trimesh]:
    """Generate per-frame trimesh meshes from SMPL parameters."""
    out = forward_smpl(model, params, device=device, return_vertices=True)
    verts = out["vertices"]
    faces = model.faces
    meshes = []
    for t in range(verts.shape[0]):
        mesh = trimesh.Trimesh(vertices=verts[t], faces=faces, process=False)
        meshes.append(mesh)
    return meshes
