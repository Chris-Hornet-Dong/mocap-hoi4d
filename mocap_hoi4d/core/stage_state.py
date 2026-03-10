"""Helpers for stage output reuse and overwrite handling."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence


def _normalize(path: str) -> str:
    return os.path.expanduser(path)


def has_file(path: str) -> bool:
    """Return True when path exists and is a regular file."""
    return bool(path) and os.path.isfile(_normalize(path))


def has_nonempty_dir(path: str, suffixes: Sequence[str] | None = None) -> bool:
    """Return True when a directory contains at least one matching file."""
    if not path:
        return False

    dir_path = _normalize(path)
    if not os.path.isdir(dir_path):
        return False

    normalized_suffixes = None
    if suffixes is not None:
        normalized_suffixes = tuple(s.lower() for s in suffixes)

    for root, _, files in os.walk(dir_path):
        for name in files:
            if normalized_suffixes is None or name.lower().endswith(normalized_suffixes):
                return True
    return False


def first_existing_path(*candidates: str) -> str:
    """Return the first existing file or directory path, else an empty string."""
    for candidate in candidates:
        if not candidate:
            continue
        normalized = _normalize(candidate)
        if os.path.exists(normalized):
            return normalized
    return ""


def first_nonempty_dir(*candidates: str, suffixes: Sequence[str] | None = None) -> str:
    """Return the first directory that exists and contains matching files."""
    for candidate in candidates:
        if has_nonempty_dir(candidate, suffixes=suffixes):
            return _normalize(candidate)
    return ""


def remove_path(path: str) -> None:
    """Remove an existing file or directory recursively."""
    if not path:
        return

    normalized = _normalize(path)
    if os.path.isdir(normalized) and not os.path.islink(normalized):
        shutil.rmtree(normalized)
    elif os.path.exists(normalized):
        os.remove(normalized)


def clear_outputs(*paths: str) -> None:
    """Remove a list of output paths if they exist."""
    for path in paths:
        remove_path(path)
