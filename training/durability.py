"""Best-effort fsync helpers for durable atomic writes.

The atomic-write protocol used across training (temp sibling -> flush +
fsync -> verify -> ``os.replace``) makes a write atomic, but not durable
across a power loss: the file's directory entry can still be lost unless
the directory itself is fsynced after the rename. These helpers close
that gap where the platform supports it.
"""
from __future__ import annotations

import os
from pathlib import Path

__all__ = ["fsync_directory", "fsync_file"]


def fsync_file(path: str | os.PathLike[str]) -> None:
    """Flush a file's data and metadata to stable storage.

    Opened read/write because Windows rejects ``fsync`` on a read-only
    descriptor (``OSError: Bad file descriptor``).
    """

    with Path(path).open("rb+") as handle:
        os.fsync(handle.fileno())


def fsync_directory(path: str | os.PathLike[str]) -> None:
    """Flush a directory entry to stable storage, if supported.

    POSIX allows fsync on directory descriptors; Windows does not, so an
    ``OSError`` opening or syncing the directory is treated as "not
    supported" rather than a failure. The atomic rename itself is still
    correct on those platforms.
    """

    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)