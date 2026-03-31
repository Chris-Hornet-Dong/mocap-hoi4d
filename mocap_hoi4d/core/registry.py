"""Stage implementation registry.

Each pipeline stage can have multiple *backend* implementations.  Backends
register themselves with the ``@register`` decorator and are retrieved at
runtime via ``get_impl``.

Example
-------
>>> from mocap_hoi4d.core.registry import register, get_impl
>>>
>>> @register("human_recon", "sam3d_mhr")
... class Sam3dMhrBackend:
...     ...
>>>
>>> cls = get_impl("human_recon", "sam3d_mhr")
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# stage_name -> {backend_name -> implementation}
_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register(stage: str, name: str):
    """Class / function decorator that registers an implementation.

    Parameters
    ----------
    stage : Pipeline stage (e.g. ``"human_recon"``).
    name : Backend name (e.g. ``"sam3d_mhr"``).
    """

    def decorator(cls_or_fn):
        _REGISTRY.setdefault(stage, {})[name] = cls_or_fn
        # Store metadata on the object for introspection
        cls_or_fn._registry_stage = stage
        cls_or_fn._registry_name = name
        return cls_or_fn

    return decorator


def get_impl(stage: str, name: Optional[str] = None) -> Any:
    """Look up a registered implementation.

    Parameters
    ----------
    stage : Pipeline stage.
    name : Backend name.  If *None*, return the **first** registered backend
           for the stage (useful when there is only one).

    Returns
    -------
    The registered class or function.

    Raises
    ------
    KeyError : If the stage or backend is not registered.
    """
    if stage not in _REGISTRY or not _REGISTRY[stage]:
        raise KeyError(
            f"No backends registered for stage {stage!r}. "
            f"Available stages: {list(_REGISTRY.keys())}"
        )

    backends = _REGISTRY[stage]

    if name is None:
        # Return the first registered backend
        return next(iter(backends.values()))

    if name not in backends:
        raise KeyError(
            f"Backend {name!r} not found for stage {stage!r}. "
            f"Available: {list(backends.keys())}"
        )
    return backends[name]


def list_impls(stage: Optional[str] = None) -> Dict[str, list]:
    """List registered implementations.

    Parameters
    ----------
    stage : If given, list backends for that stage only.

    Returns
    -------
    ``{stage: [backend_names]}`` dict.
    """
    if stage is not None:
        return {stage: list(_REGISTRY.get(stage, {}).keys())}
    return {s: list(bs.keys()) for s, bs in _REGISTRY.items()}
