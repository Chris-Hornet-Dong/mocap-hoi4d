"""End-to-end HOI motion capture pipeline.

Orchestrates all six stages:
  preprocessing → human_recon + object_recon (parallel) → coarse_align → contact_opt → physical_sim

Configuration
-------------
The pipeline is configured via a single ``DictConfig`` (omegaconf) that is
typically loaded from a YAML file and optionally overridden from the CLI.

Usage
-----
>>> from mocap_hoi4d.pipeline import run_pipeline, load_config
>>> cfg = load_config(overrides=["video_path=in.mp4"])
>>> result = run_pipeline(cfg)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from omegaconf import DictConfig, OmegaConf

from .contact_annotation_utils import (
    default_contact_remap_output_path,
    resolve_object_contact_mesh,
)


# ---------------------------------------------------------------------------
# Config loading helpers
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG = str(Path(__file__).resolve().parent / "default.yaml")


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[list[str]] = None,
) -> DictConfig:
    """Load a pipeline config from YAML, then merge CLI overrides.

    Parameters
    ----------
    config_path : Path to a user YAML config.  If *None*, only the default
                  config is loaded.
    overrides : List of ``key=value`` strings (omegaconf dotlist format).

    Returns
    -------
    Merged ``DictConfig``.
    """
    # 1) Load built-in defaults
    base = OmegaConf.load(_DEFAULT_CONFIG)

    # 2) Merge user YAML (if provided)
    if config_path:
        user = OmegaConf.load(config_path)
        base = OmegaConf.merge(base, user)

    # 3) Merge CLI key=value overrides
    if overrides:
        cli = OmegaConf.from_dotlist(overrides)
        base = OmegaConf.merge(base, cli)

    assert isinstance(base, DictConfig)
    return base


# ---------------------------------------------------------------------------
# Pipeline result
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Result of the full pipeline run."""

    preprocessing_output: Optional[object] = None
    human_recon_output: Optional[object] = None
    object_recon_output: Optional[object] = None
    coarse_align_output: Optional[object] = None
    contact_opt_output: Optional[object] = None
    physical_sim_output: Optional[object] = None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_pipeline(cfg: DictConfig) -> PipelineResult:
    """Run the complete HOI motion capture pipeline.

    Parameters
    ----------
    cfg : Merged omegaconf ``DictConfig``.

    Returns
    -------
    PipelineResult containing outputs from each stage.
    """
    _import_all_backends()

    result = PipelineResult()
    all_stages = [
        "preprocessing", "human_recon", "object_recon",
        "coarse_align", "contact_opt", "physical_sim",
    ]
    stages = cfg.get("stages") or all_stages

    output_root = cfg.output_root
    os.makedirs(output_root, exist_ok=True)

    # ── Stage 1: Preprocessing ──────────────────────────────────────
    if "preprocessing" in stages:
        from .preprocessing.api import PreprocessingConfig, Sam3MogeParams, GdinoSam2MogeParams, run as run_preproc

        stage_cfg = cfg.preprocessing
        backend_name = stage_cfg.backend

        preproc_output_dir = os.path.join(output_root, "preprocessed")
        preproc_cfg = PreprocessingConfig(
            video_path=cfg.video_path,
            output_dir=preproc_output_dir,
            fps=cfg.fps,
            device=cfg.device,
            overwrite=cfg.get("overwrite", False),
            backend=backend_name,
            sam3_moge=Sam3MogeParams(
                **OmegaConf.to_container(stage_cfg.get("sam3_moge", {}), resolve=True),
            ),
            gdino_sam2_moge=GdinoSam2MogeParams(
                **OmegaConf.to_container(stage_cfg.get("gdino_sam2_moge", {}), resolve=True),
            ),
        )
        result.preprocessing_output = run_preproc(preproc_cfg)
        print(f"✓ Preprocessing complete → {preproc_output_dir}")

    # ── Stage 2a: Human Reconstruction ──────────────────────────────
    if "human_recon" in stages:
        from .human_recon.api import (
            HumanReconConfig, Sam3dMhrParams, GvhmrParams, run as run_human,
        )

        stage_cfg = cfg.human_recon
        backend_name = stage_cfg.backend
        preproc = result.preprocessing_output

        preproc_dir = os.path.join(output_root, "preprocessed")
        human_cfg = HumanReconConfig(
            frames_dir=preproc.frames.frames_dir if preproc else os.path.join(preproc_dir, "frames"),
            human_masks_dir=preproc.human_masks.masks_dir if preproc else os.path.join(preproc_dir, "masks", "human"),
            depth_dir=preproc.depth_maps.depth_dir if preproc else os.path.join(preproc_dir, "depths"),
            output_dir=os.path.join(output_root, "human_recon"),
            video_path=cfg.video_path,
            smpl_model_path=cfg.smpl_model_path,
            smpl_model_type=cfg.smpl_model_type,
            gender=cfg.gender,
            device=cfg.device,
            overwrite=cfg.get("overwrite", False),
            backend=backend_name,
            sam3d_mhr=Sam3dMhrParams(
                **OmegaConf.to_container(stage_cfg.get("sam3d_mhr", {}), resolve=True),
            ),
            gvhmr=GvhmrParams(
                **OmegaConf.to_container(stage_cfg.get("gvhmr", {}), resolve=True),
            ),
        )
        result.human_recon_output = run_human(human_cfg)
        print(f"✓ Human reconstruction complete → {human_cfg.output_dir}")

    # ── Stage 2b: Object Reconstruction ─────────────────────────────
    if "object_recon" in stages:
        from .object_recon.api import (
            ObjectReconConfig, Sam3dObjParams, Hy3dParams, run as run_object,
        )

        stage_cfg = cfg.object_recon
        backend_name = stage_cfg.backend
        preproc = result.preprocessing_output

        preproc_dir = os.path.join(output_root, "preprocessed")
        obj_cfg = ObjectReconConfig(
            frames_dir=preproc.frames.frames_dir if preproc else os.path.join(preproc_dir, "frames"),
            object_masks_dir=preproc.object_masks.masks_dir if preproc else os.path.join(preproc_dir, "masks", "object"),
            depth_dir=preproc.depth_maps.depth_dir if preproc else os.path.join(preproc_dir, "depths"),
            output_dir=os.path.join(output_root, "object_recon"),
            video_path=cfg.video_path,
            device=cfg.device,
            overwrite=cfg.get("overwrite", False),
            canonical_mesh_path=stage_cfg.get("canonical_mesh_path"),
            mesh_scale=stage_cfg.get("mesh_scale"),
            backend=backend_name,
            sam3d=Sam3dObjParams(
                **OmegaConf.to_container(stage_cfg.get("sam3d", {}), resolve=True),
            ),
            hy3d=Hy3dParams(
                **OmegaConf.to_container(stage_cfg.get("hy3d", {}), resolve=True),
            ),
        )
        result.object_recon_output = run_object(obj_cfg)
        print(f"✓ Object reconstruction complete → {obj_cfg.output_dir}")

    # ── Stage 3: Coarse Alignment ───────────────────────────────────
    if "coarse_align" in stages:
        from .coarse_align.api import (
            CoarseAlignConfig, DepthAlignParams, Track4WorldParams, run as run_align,
        )

        stage_cfg = cfg.coarse_align
        backend_name = stage_cfg.backend
        human = result.human_recon_output
        obj = result.object_recon_output
        preproc = result.preprocessing_output

        smpl_params_file = (
            human.smpl_params_file if human
            else _infer_smpl_params_file(output_root)
        )
        canonical_mesh = (
            obj.canonical_mesh_path if obj
            else (cfg.object_recon.get("canonical_mesh_path") or _infer_canonical_mesh(output_root))
        )

        preproc_dir = os.path.join(output_root, "preprocessed")
        align_cfg = CoarseAlignConfig(
            smpl_params_file=smpl_params_file,
            smpl_model_path=cfg.smpl_model_path,
            smpl_model_type=cfg.smpl_model_type,
            gender=cfg.gender,
            depth_dir=preproc.depth_maps.depth_dir if preproc else os.path.join(preproc_dir, "depths"),
            human_mask_dir=preproc.human_masks.masks_dir if preproc else os.path.join(preproc_dir, "masks", "human"),
            frames_dir=preproc.frames.frames_dir if preproc else os.path.join(preproc_dir, "frames"),
            canonical_mesh_path=canonical_mesh or "",
            object_masks_dir=preproc.object_masks.masks_dir if preproc else os.path.join(preproc_dir, "masks", "object"),
            video_path=cfg.video_path,
            output_dir=os.path.join(output_root, "coarse_align"),
            device=cfg.device,
            overwrite=cfg.get("overwrite", False),
            backend=backend_name,
            depth_align=DepthAlignParams(
                **OmegaConf.to_container(stage_cfg.get("depth_align", {}), resolve=True),
            ),
            track4world=Track4WorldParams(
                **OmegaConf.to_container(stage_cfg.get("track4world", {}), resolve=True),
            ),
        )
        result.coarse_align_output = run_align(align_cfg)
        print(f"✓ Coarse alignment complete → {align_cfg.output_dir}")

    # ── Stage 4: Contact Optimization ───────────────────────────────
    if "contact_opt" in stages:
        from .contact_opt.api import (
            ContactOptConfig, DefaultContactOptParams, run as run_contact,
        )

        stage_cfg = cfg.contact_opt
        backend_name = stage_cfg.backend
        align = result.coarse_align_output
        obj = result.object_recon_output
        human = result.human_recon_output
        preproc = result.preprocessing_output

        aligned_smpl = (
            align.smpl_params_file if align
            else _infer_aligned_smpl_file(output_root)
        )
        object_pose_dir = (
            align.object_pose_dir if align and align.object_pose_dir
            else _infer_object_pose_dir(output_root)
        )
        canonical_mesh = (
            align.canonical_mesh_path if align and align.canonical_mesh_path
            else obj.canonical_mesh_path if obj
            else (cfg.object_recon.get("canonical_mesh_path") or _infer_canonical_mesh(output_root))
        )
        hamer_hand_file = (
            human.hamer_hand_file if human and human.hamer_hand_file
            else _infer_hamer_hand_file(output_root)
        )
        object_contact_mesh = _resolve_object_contact_mesh_for_contact_opt(
            stage_cfg=stage_cfg,
            output_root=output_root,
            canonical_mesh=canonical_mesh or "",
            overwrite=cfg.get("overwrite", False),
        )

        preproc_dir = os.path.join(output_root, "preprocessed")
        co_cfg = ContactOptConfig(
            smpl_params_file=aligned_smpl,
            smpl_model_path=cfg.smpl_model_path,
            smpl_model_type=cfg.smpl_model_type,
            gender=cfg.gender,
            object_pose_dir=object_pose_dir,
            object_mesh_file=canonical_mesh or "",
            human_contact_mesh=stage_cfg.get("human_contact_mesh", ""),
            object_contact_mesh=object_contact_mesh,
            depth_dir=preproc.depth_maps.depth_dir if preproc else os.path.join(preproc_dir, "depths"),
            human_mask_dir=preproc.human_masks.masks_dir if preproc else os.path.join(preproc_dir, "masks", "human"),
            object_mask_dir=preproc.object_masks.masks_dir if preproc else os.path.join(preproc_dir, "masks", "object"),
            human_obj_id=preproc.human_masks.obj_id if preproc else stage_cfg.get("human_obj_id", None),
            object_obj_id=preproc.object_masks.obj_id if preproc else stage_cfg.get("object_obj_id", None),
            frames_dir=preproc.frames.frames_dir if preproc else os.path.join(preproc_dir, "frames"),
            hamer_hand_file=hamer_hand_file,
            output_dir=os.path.join(output_root, "contact_opt"),
            device=cfg.device,
            overwrite=cfg.get("overwrite", False),
            backend=backend_name,
            default=DefaultContactOptParams(
                **OmegaConf.to_container(stage_cfg.get("default", {}), resolve=True),
            ),
        )
        result.contact_opt_output = run_contact(co_cfg)
        print(f"✓ Contact optimization complete → {co_cfg.output_dir}")

    # ── Stage 5: Physical Simulation ────────────────────────────────
    if "physical_sim" in stages:
        from .physical_sim.api import (
            PhysicalSimConfig, IsaacGymParams, run as run_phys,
        )

        stage_cfg = cfg.physical_sim
        backend_name = stage_cfg.backend
        contact = result.contact_opt_output
        align = result.coarse_align_output
        obj = result.object_recon_output

        optimized_smpl = (
            contact.smpl_params_file if contact
            else _infer_optimized_smpl_file(output_root)
        )
        canonical_mesh = (
            align.canonical_mesh_path if align and align.canonical_mesh_path
            else obj.canonical_mesh_path if obj
            else (cfg.object_recon.get("canonical_mesh_path") or _infer_canonical_mesh(output_root))
        )
        opt_pose_dir = (
            contact.object_pose_dir if contact
            else _infer_optimized_pose_dir(output_root)
        )

        ps_cfg = PhysicalSimConfig(
            smpl_params_file=optimized_smpl,
            smpl_model_path=cfg.smpl_model_path,
            object_mesh=canonical_mesh or "",
            object_poses_dir=opt_pose_dir,
            output_dir=os.path.join(output_root, "physical_sim"),
            device=0,  # GPU device index
            overwrite=cfg.get("overwrite", False),
            backend=backend_name,
            isaacgym=IsaacGymParams(
                **OmegaConf.to_container(stage_cfg.get("isaacgym", {}), resolve=True),
            ),
        )
        result.physical_sim_output = run_phys(ps_cfg)
        print(f"✓ Physical simulation complete → {ps_cfg.output_dir}")

    return result


# ---------------------------------------------------------------------------
# Disk-based path inference helpers
# ---------------------------------------------------------------------------
# When running stages individually (stages=[coarse_align]), the pipeline
# has no in-memory result from the previous stages.  These helpers look for
# well-known output files on disk so that later stages can discover them.
#
# Each helper first checks the **standard** (backend-agnostic) path defined
# by the constants in the corresponding ``api`` module.  Legacy / backend-
# specific paths are kept as fallbacks for backward compatibility.

def _first_existing(*candidates: str) -> str:
    """Return the first candidate path that exists, or ``""``."""
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return ""


def _resolve_object_contact_mesh_for_contact_opt(
    *,
    stage_cfg: DictConfig,
    output_root: str,
    canonical_mesh: str,
    overwrite: bool,
) -> str:
    """Resolve a topology-compatible object contact mesh for contact_opt."""

    source_contact_mesh = stage_cfg.get("object_contact_mesh", "")
    if not source_contact_mesh:
        return ""

    auto_cfg = stage_cfg.get("auto_object_contact_mesh") or {}
    if not auto_cfg.get("enabled", True):
        return source_contact_mesh

    if not canonical_mesh:
        print(
            "[contact_opt] Canonical mesh not found before contact optimization; "
            "using configured object_contact_mesh without topology check.",
        )
        return source_contact_mesh

    output_mesh = default_contact_remap_output_path(
        source_contact_mesh=source_contact_mesh,
        output_root=output_root,
        output_subdir=auto_cfg.get("output_subdir", "contact_annotation"),
        output_suffix=auto_cfg.get("output_suffix", "-canonical-autogen"),
    )
    resolution = resolve_object_contact_mesh(
        source_contact_mesh=source_contact_mesh,
        target_canonical_mesh=canonical_mesh,
        output_mesh=output_mesh,
        overwrite=overwrite,
        icp_threshold=float(auto_cfg.get("icp_threshold", 0.15)),
        icp_max_iter=int(auto_cfg.get("icp_max_iter", 200)),
    )

    if resolution.topology_match:
        print(
            "[contact_opt] Object contact mesh topology matches canonical mesh; "
            f"using '{resolution.resolved_mesh_path}'.",
        )
    elif resolution.reused_existing:
        print(
            "[contact_opt] Object contact mesh topology mismatch detected; "
            f"using cached remapped mesh '{resolution.resolved_mesh_path}'.",
        )
    elif resolution.generated_now and resolution.stats is not None:
        stats = resolution.stats
        print(
            "[contact_opt] Object contact mesh topology mismatch detected; "
            f"generated remapped mesh '{resolution.resolved_mesh_path}'.",
        )
        print(
            "[contact_opt]   transfer stats: "
            f"fitness={stats.icp_fitness:.6f}, rmse={stats.icp_rmse:.6f}, "
            f"nn_mean={stats.nn_mean:.6f}, output_red={stats.output_red}, "
            f"output_green={stats.output_green}",
        )

    return str(resolution.resolved_mesh_path)


def _infer_smpl_params_file(output_root: str) -> str:
    """Locate the SMPL params .npz produced by human_recon."""
    from .human_recon.api import SMPL_PARAMS_FILE
    return _first_existing(
        # Standard path (backend-agnostic)
        os.path.join(output_root, "human_recon", SMPL_PARAMS_FILE),
        # Legacy / backend-specific fallbacks
        os.path.join(output_root, "human_recon", "sam3d_body", "to_smpl.npz"),
        os.path.join(output_root, "human_recon", "gvhmr", "smpl_params.npz"),
    )


def _infer_canonical_mesh(output_root: str) -> str:
    """Locate the canonical object mesh produced by object_recon."""
    from .object_recon.api import CANONICAL_MESH_FILE
    return _first_existing(
        # Standard path (backend-agnostic)
        os.path.join(output_root, "object_recon", CANONICAL_MESH_FILE),
        # Legacy / backend-specific fallbacks
        os.path.join(output_root, "object_recon", "scaled_mesh.ply"),
        os.path.join(output_root, "object_recon", "sam3d_objects", "object.ply"),
    )


def _infer_aligned_smpl_file(output_root: str) -> str:
    """Locate the aligned SMPL params .npz produced by coarse_align."""
    from .coarse_align.api import SMPL_ALIGNED_FILE
    return _first_existing(
        os.path.join(output_root, "coarse_align", SMPL_ALIGNED_FILE),
    )


def _infer_object_pose_dir(output_root: str) -> str:
    """Locate the object pose directory from coarse_align."""
    from .coarse_align.api import OBJECT_POSES_DIR
    return _first_existing(
        # Standard path (backend-agnostic)
        os.path.join(output_root, "coarse_align", OBJECT_POSES_DIR),
        # Legacy FoundationPose internal paths
        os.path.join(output_root, "coarse_align", "foundationpose_pose", "debug", "ob_in_cam_gl_smoothed"),
        os.path.join(output_root, "coarse_align", "foundationpose_pose", "debug", "ob_in_cam_gl"),
        os.path.join(output_root, "coarse_align", "foundationpose_pose", "debug", "ob_in_cam_smoothed"),
        os.path.join(output_root, "coarse_align", "foundationpose_pose", "debug", "ob_in_cam"),
        os.path.join(output_root, "coarse_align", "foundationpose_pose"),
    )


def _infer_hamer_hand_file(output_root: str) -> str:
    """Locate HaMeR hand parameters file from human_recon."""
    from .human_recon.api import HAMER_HAND_FILE
    return _first_existing(
        # Standard path (backend-agnostic)
        os.path.join(output_root, "human_recon", HAMER_HAND_FILE),
        # Legacy fallback paths
        os.path.join(output_root, "human_recon", "hand_keypoints_hamer.npz"),
        os.path.join(output_root, "human_recon", "hamer_keypoints.json"),
        os.path.join(output_root, "human_recon", "hand_keypoints.json"),
    )


def _infer_optimized_smpl_file(output_root: str) -> str:
    """Locate the optimized SMPL params .npz from contact_opt."""
    from .contact_opt.api import SMPL_OPTIMIZED_FILE
    return _first_existing(
        os.path.join(output_root, "contact_opt", SMPL_OPTIMIZED_FILE),
    )


def _infer_optimized_pose_dir(output_root: str) -> str:
    """Locate the optimized object pose dir from contact_opt."""
    from .contact_opt.api import OBJECT_POSES_DIR as CO_OBJECT_POSES_DIR
    return _first_existing(
        os.path.join(output_root, "contact_opt", CO_OBJECT_POSES_DIR),
        os.path.join(output_root, "contact_opt", "optimized_poses"),
    )


def _import_all_backends() -> None:
    """Import all backend modules to trigger @register decorators."""
    # Preprocessing
    import mocap_hoi4d.preprocessing.backends.sam3_moge  # noqa: F401
    import mocap_hoi4d.preprocessing.backends.gdino_sam2_moge  # noqa: F401

    # Human reconstruction
    import mocap_hoi4d.human_recon.backends.sam3d_mhr  # noqa: F401
    import mocap_hoi4d.human_recon.backends.gvhmr  # noqa: F401

    # Object reconstruction
    import mocap_hoi4d.object_recon.backends.sam3d  # noqa: F401
    import mocap_hoi4d.object_recon.backends.hy3d  # noqa: F401

    # Coarse alignment
    import mocap_hoi4d.coarse_align.backends.depth_align  # noqa: F401
    import mocap_hoi4d.coarse_align.backends.track4world  # noqa: F401

    # Contact optimization
    import mocap_hoi4d.contact_opt.backends.default  # noqa: F401

    # Physical simulation
    import mocap_hoi4d.physical_sim.backends.isaacgym  # noqa: F401
