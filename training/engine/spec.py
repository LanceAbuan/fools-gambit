"""Versioned, immutable, CPU-only training-run specifications.

The engine schemas deliberately depend only on the Python standard library.
They are the stable boundary between orchestration, learning, data, and
measurement; none of the legacy training stack is imported here.
"""

import json
import math
import re
from dataclasses import dataclass, field, fields
from hashlib import sha256
from typing import ClassVar

SCHEMA_VERSION = 1


class SpecValidationError(ValueError, TypeError):
    """Raised when a specification value or serialized field is invalid."""


class _ContentHash(str):
    """A string hash that also supports the convenient ``spec.content_hash()`` form."""

    def __call__(self) -> str:
        return str(self)


def _positive_int(owner: str, name: str, value: object, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecValidationError(f"{owner}.{name} must be an integer")
    if value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise SpecValidationError(f"{owner}.{name} must be {qualifier}")
    return value


def _finite_float(owner: str, name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecValidationError(f"{owner}.{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise SpecValidationError(f"{owner}.{name} must be finite")
    return result


def _enum(owner: str, name: str, value: object, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise SpecValidationError(f"{owner}.{name} must be one of: {choices}")
    return value


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _encode(value: object) -> object:
    if isinstance(value, _Spec):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class _Spec:
    schema_version: int = field(default=SCHEMA_VERSION, kw_only=True)

    _positive_int_fields: ClassVar[tuple[str, ...]] = ()
    _nonnegative_int_fields: ClassVar[tuple[str, ...]] = ()
    _finite_float_fields: ClassVar[tuple[str, ...]] = ()
    _bool_fields: ClassVar[tuple[str, ...]] = ()
    _enum_fields: ClassVar[dict[str, frozenset[str]]] = {}
    _pattern_fields: ClassVar[dict[str, re.Pattern[str]]] = {}
    # name -> (low, high, low_inclusive, high_inclusive); None = unbounded
    _range_fields: ClassVar[
        dict[str, tuple[float | None, float | None, bool, bool]]
    ] = {}

    def __post_init__(self) -> None:
        owner = type(self).__name__
        _positive_int(owner, "schema_version", self.schema_version)
        for name in self._positive_int_fields:
            _positive_int(owner, name, getattr(self, name))
        for name in self._nonnegative_int_fields:
            _positive_int(owner, name, getattr(self, name), allow_zero=True)
        for name in self._finite_float_fields:
            object.__setattr__(self, name, _finite_float(owner, name, getattr(self, name)))
        for name, (low, high, low_ok, high_ok) in self._range_fields.items():
            value = getattr(self, name)
            below = low is not None and (
                value < low if low_ok else value <= low
            )
            above = high is not None and (
                value > high if high_ok else value >= high
            )
            if below or above:
                low_text = "-inf" if low is None else str(low)
                high_text = "inf" if high is None else str(high)
                left = "[" if low_ok else "("
                right = "]" if high_ok else ")"
                raise SpecValidationError(
                    f"{owner}.{name} must be in {left}{low_text}, {high_text}{right}"
                )
        for name in self._bool_fields:
            if not isinstance(getattr(self, name), bool):
                raise SpecValidationError(f"{owner}.{name} must be a boolean")
        for name, allowed in self._enum_fields.items():
            _enum(owner, name, getattr(self, name), allowed)
        for name, pattern in self._pattern_fields.items():
            value = getattr(self, name)
            if not isinstance(value, str) or pattern.fullmatch(value) is None:
                raise SpecValidationError(f"{owner}.{name} has an invalid format")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary, including the schema version."""

        return {item.name: _encode(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, object]):
        """Build a spec from a dictionary, rejecting unknown fields."""

        if not isinstance(data, dict):
            raise SpecValidationError(f"{cls.__name__}.from_dict expects a dictionary")
        known = {item.name for item in fields(cls)}
        unknown = set(data) - known
        if unknown:
            names = ", ".join(sorted(str(name) for name in unknown))
            raise SpecValidationError(f"{cls.__name__} has unknown field(s): {names}")
        values = {item.name: data[item.name] for item in fields(cls) if item.name in data}
        return cls(**values)

    @property
    def content_hash(self) -> str:
        """SHA-256 of canonical JSON; stable across processes and platforms."""

        return _ContentHash(sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest())


_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


@dataclass(frozen=True, slots=True)
class ModelSpec(_Spec):
    """Neural-network shape and value-head contract."""

    in_channels: int = 29
    num_blocks: int = 2
    filters: int = 32
    conv_width: int = 3
    policy_planes: int = 73
    value_channels: int = 8
    value_fc: int = 64
    value_head: str = "scalar"

    _positive_int_fields = (
        "in_channels",
        "num_blocks",
        "filters",
        "conv_width",
        "policy_planes",
        "value_channels",
        "value_fc",
    )
    _enum_fields: ClassVar[dict[str, frozenset[str]]] = {
        "value_head": frozenset({"scalar", "wdl"}),
    }


@dataclass(frozen=True, slots=True)
class SearchSpec(_Spec):
    """Search, root-noise, and action-sampling contract."""

    cpuct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    root_noise: bool = True
    num_simulations: int = 64
    search_kind: str = "puct"
    gumbel_candidates: int = 16
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 1.0
    temperature: float = 1.0

    _positive_int_fields = (
        "num_simulations",
        "gumbel_candidates",
    )
    _finite_float_fields = (
        "cpuct",
        "dirichlet_alpha",
        "dirichlet_epsilon",
        "gumbel_c_visit",
        "gumbel_c_scale",
        "temperature",
    )
    _bool_fields = ("root_noise",)
    _enum_fields: ClassVar[dict[str, frozenset[str]]] = {
        "search_kind": frozenset({"puct", "gumbel"}),
    }
    _range_fields: ClassVar[
        dict[str, tuple[float | None, float | None, bool, bool]]
    ] = {
        "cpuct": (0.0, None, True, True),
        "dirichlet_alpha": (0.0, None, False, True),
        "dirichlet_epsilon": (0.0, 1.0, True, True),
        "gumbel_c_visit": (0.0, None, False, True),
        "gumbel_c_scale": (0.0, None, False, True),
        "temperature": (0.0, None, True, True),
    }


@dataclass(frozen=True, slots=True)
class DataSpec(_Spec):
    """Replay and sampling contract."""

    batch_size: int = 256
    replay_capacity: int = 100_000
    min_replay_size: int = 1_000
    num_workers: int = 1
    validation_fraction: float = 0.0
    sampling: str = "uniform"

    _positive_int_fields = (
        "batch_size",
        "replay_capacity",
        "min_replay_size",
        "num_workers",
    )
    _finite_float_fields = ("validation_fraction",)
    _enum_fields: ClassVar[dict[str, frozenset[str]]] = {
        "sampling": frozenset({"uniform", "recency"}),
    }
    _range_fields: ClassVar[
        dict[str, tuple[float | None, float | None, bool, bool]]
    ] = {
        "validation_fraction": (0.0, 1.0, True, True),
    }


@dataclass(frozen=True, slots=True)
class GateSpec(_Spec):
    """Promotion-gate contract."""

    games: int = 16
    min_games: int = 1
    promotion_threshold: float = 0.55
    confidence: float = 0.95
    metric: str = "win_rate"
    decision_rule: str = "threshold"

    _positive_int_fields = ("games", "min_games")
    _finite_float_fields = (
        "promotion_threshold",
        "confidence",
    )
    _enum_fields: ClassVar[dict[str, frozenset[str]]] = {
        "metric": frozenset({"win_rate", "score_rate"}),
        "decision_rule": frozenset({"threshold", "sprt"}),
    }
    _range_fields: ClassVar[
        dict[str, tuple[float | None, float | None, bool, bool]]
    ] = {
        "promotion_threshold": (0.0, 1.0, True, True),
        "confidence": (0.0, 1.0, False, False),
    }


@dataclass(frozen=True, slots=True)
class RunSpec(_Spec):
    """Complete deterministic description of one engine run."""

    name: str = "run"
    mode: str = "train"
    seed: int = 0
    model: ModelSpec = field(default_factory=ModelSpec)
    search: SearchSpec = field(default_factory=SearchSpec)
    data: DataSpec = field(default_factory=DataSpec)
    gate: GateSpec = field(default_factory=GateSpec)

    _nonnegative_int_fields = ("seed",)
    _enum_fields: ClassVar[dict[str, frozenset[str]]] = {
        "mode": frozenset({"train", "selfplay", "evaluate"}),
    }
    _pattern_fields: ClassVar[dict[str, re.Pattern[str]]] = {"name": _RUN_NAME}
    _range_fields: ClassVar[
        dict[str, tuple[float | None, float | None, bool, bool]]
    ] = {
        # Keeps seed canonical-JSON friendly: Python 3.13 caps int<->str
        # conversion at 4300 digits, and an unbounded seed (e.g. 10**5000)
        # constructed fine but made content_hash raise.
        "seed": (0, 2**4096 - 1, True, True),
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, expected in (
            ("model", ModelSpec),
            ("search", SearchSpec),
            ("data", DataSpec),
            ("gate", GateSpec),
        ):
            if not isinstance(getattr(self, name), expected):
                raise SpecValidationError(f"RunSpec.{name} must be a {expected.__name__}")

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "RunSpec":
        if not isinstance(data, dict):
            raise SpecValidationError("RunSpec.from_dict expects a dictionary")
        converted = dict(data)
        for name, expected in (
            ("model", ModelSpec),
            ("search", SearchSpec),
            ("data", DataSpec),
            ("gate", GateSpec),
        ):
            value = converted.get(name)
            if value is not None and not isinstance(value, expected):
                converted[name] = expected.from_dict(value)
        return super().from_dict(converted)