"""Deterministic, domain-separated random streams for the training engine.

All child seeds are derived with SHA-256.  Python's randomized ``hash()`` is
never used, so stream identities are stable across processes and machines.
"""

import random
from hashlib import sha256

_DOMAIN = b"fools-gambit/training-engine/rng/v1"


def _add_part(digest, part: bytes) -> None:
    """Length-prefix a part so concatenated inputs cannot be ambiguous."""

    digest.update(len(part).to_bytes(8, "big"))
    digest.update(part)


def _int_part(value: int) -> bytes:
    """Encode any integer without going through decimal string conversion."""

    if value == 0:
        return b"\x00"
    magnitude = abs(value)
    raw = magnitude.to_bytes((magnitude.bit_length() + 7) // 8, "big")
    return (b"\x01" if value > 0 else b"\x02") + raw


class DeterministicStreams:
    """A root seed from which independent named and indexed streams are derived."""

    __slots__ = ("_seed",)

    def __init__(self, root_seed: int = 0, *, seed: int | None = None) -> None:
        if seed is not None:
            if root_seed != 0 and root_seed != seed:
                raise ValueError("pass only one of root_seed and seed")
            root_seed = seed
        if isinstance(root_seed, bool) or not isinstance(root_seed, int):
            raise TypeError("root seed must be an integer")
        self._seed = root_seed

    @property
    def root_seed(self) -> int:
        return self._seed

    @property
    def seed(self) -> int:
        """Alias for ``root_seed``."""

        return self._seed

    def _derive(self, kind: bytes, value: bytes) -> random.Random:
        digest = sha256()
        _add_part(digest, _DOMAIN)
        _add_part(digest, b"root-seed")
        _add_part(digest, _int_part(self._seed))
        _add_part(digest, kind)
        _add_part(digest, value)
        return random.Random(int.from_bytes(digest.digest(), "big"))

    def for_name(self, name: str) -> random.Random:
        """Return the reproducible stream identified by ``name``."""

        if not isinstance(name, str):
            raise TypeError("stream name must be a string")
        return self._derive(b"name", name.encode("utf-8"))

    def for_index(self, index: int) -> random.Random:
        """Return the reproducible stream identified by ``index``."""

        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("stream index must be an integer")
        return self._derive(b"index", _int_part(index))

    def child(self, name: str) -> random.Random:
        """Alias for :meth:`for_name`."""

        return self.for_name(name)

    def __repr__(self) -> str:
        return f"DeterministicStreams(root_seed={self._seed!r})"