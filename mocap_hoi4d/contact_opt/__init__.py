"""Contact optimization stage: joint SMPL + object optimization with contact constraints.

Default backend: ``default``.
"""

from .api import ContactOptConfig, ContactOptOutput, run

__all__ = ["ContactOptConfig", "ContactOptOutput", "run"]
