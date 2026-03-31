"""Physical simulation stage: IsaacGym physics-based motion tracking.

Default backend: ``isaacgym``.
"""

from .api import PhysicalSimConfig, PhysicalSimOutput, run

__all__ = ["PhysicalSimConfig", "PhysicalSimOutput", "run"]
