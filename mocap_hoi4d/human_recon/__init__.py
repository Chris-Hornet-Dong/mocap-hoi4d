"""Human reconstruction stage: frames + masks + depth → SMPL params.

Default backend: ``sam3d_mhr`` (SAM3D-Body + MHR + HaMeR hand pose).
"""

from .api import HumanReconConfig, HumanReconOutput, run

__all__ = ["HumanReconConfig", "HumanReconOutput", "run"]
