"""Coarse alignment stage: SMPL depth alignment + temporal smoothing.

Default backend: ``depth_align``.
"""

from .api import CoarseAlignConfig, CoarseAlignOutput, run

__all__ = ["CoarseAlignConfig", "CoarseAlignOutput", "run"]
