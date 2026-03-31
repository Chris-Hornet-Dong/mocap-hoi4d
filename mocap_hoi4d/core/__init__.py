"""Core utilities shared across all pipeline stages."""

from .types import (
    CoordSys,
    CameraIntrinsics,
    SmplParams,
    ObjectPoseSequence,
    ContactAnnotation,
    FrameSequence,
    DepthMaps,
    MaskSet,
)
from .coord import opencv_to_opengl, opengl_to_opencv, ensure_coord_sys
from .registry import register, get_impl, list_impls

__all__ = [
    "CoordSys",
    "CameraIntrinsics",
    "SmplParams",
    "ObjectPoseSequence",
    "ContactAnnotation",
    "FrameSequence",
    "DepthMaps",
    "MaskSet",
    "opencv_to_opengl",
    "opengl_to_opencv",
    "ensure_coord_sys",
    "register",
    "get_impl",
    "list_impls",
]
