"""Preprocessing stage: video → frames + masks + depth maps.

Default backend: ``sam3_moge`` (SAM3 segmentation + MoGe depth).
"""

from .api import PreprocessingConfig, PreprocessingOutput, run

__all__ = ["PreprocessingConfig", "PreprocessingOutput", "run"]
