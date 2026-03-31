"""Object reconstruction stage: frames + masks + depth → object poses.

Default backend: ``sam3d_fp`` (SAM3D-Objects + FoundationPose).
"""

from .api import ObjectReconConfig, ObjectReconOutput, run

__all__ = ["ObjectReconConfig", "ObjectReconOutput", "run"]
