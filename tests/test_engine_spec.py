"""Contract tests for the CPU-only engine specification schemas."""

import importlib.util
import json
import sys
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from pathlib import Path

import pytest

_SPEC_PATH = Path(__file__).parents[1] / "training" / "engine" / "spec.py"
_MODULE_NAME = "_engine_spec_contract_under_test"
_module_spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SPEC_PATH)
assert _module_spec is not None and _module_spec.loader is not None
spec = importlib.util.module_from_spec(_module_spec)
sys.modules[_MODULE_NAME] = spec
_module_spec.loader.exec_module(spec)

DataSpec = spec.DataSpec
GateSpec = spec.GateSpec
ModelSpec = spec.ModelSpec
RunSpec = spec.RunSpec
SearchSpec = spec.SearchSpec
SpecValidationError = spec.SpecValidationError

SPEC_TYPES = (ModelSpec, SearchSpec, DataSpec, GateSpec, RunSpec)


def test_all_specs_are_versioned_frozen_and_json_serializable():
    for spec_type in SPEC_TYPES:
        instance = spec_type()
        assert instance.schema_version == spec.SCHEMA_VERSION
        assert instance.to_dict()["schema_version"] == spec.SCHEMA_VERSION
        json.dumps(instance.to_dict())
        with pytest.raises(FrozenInstanceError):
            instance.schema_version = 2


@pytest.mark.parametrize("spec_type", SPEC_TYPES)
def test_schema_version_must_be_positive(spec_type):
    with pytest.raises(SpecValidationError):
        spec_type(schema_version=0)
    with pytest.raises(SpecValidationError):
        spec_type(schema_version=-1)
    with pytest.raises(SpecValidationError):
        spec_type(schema_version=True)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("in_channels", 0),
        ("num_blocks", -1),
        ("filters", 1.5),
        ("conv_width", True),
        ("policy_planes", 0),
        ("value_channels", -3),
        ("value_fc", False),
    ],
)
def test_model_rejects_non_positive_or_non_integer_dimensions(field, bad_value):
    with pytest.raises(SpecValidationError):
        ModelSpec(**{field: bad_value})


@pytest.mark.parametrize("value_head", ["scalar", "wdl"])
def test_model_accepts_allowed_value_heads(value_head):
    assert ModelSpec(value_head=value_head).value_head == value_head


@pytest.mark.parametrize("value_head", ["", "WDL", "policy", None, 1])
def test_model_rejects_unknown_value_head(value_head):
    with pytest.raises(SpecValidationError):
        ModelSpec(value_head=value_head)


@pytest.mark.parametrize("field", ["num_simulations", "gumbel_candidates"])
@pytest.mark.parametrize("bad_value", [0, -1, 1.5, True])
def test_search_rejects_invalid_counts(field, bad_value):
    with pytest.raises(SpecValidationError):
        SearchSpec(**{field: bad_value})


@pytest.mark.parametrize(
    "field",
    [
        "cpuct",
        "dirichlet_alpha",
        "dirichlet_epsilon",
        "gumbel_c_visit",
        "gumbel_c_scale",
        "temperature",
    ],
)
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), "1", None])
def test_search_rejects_non_finite_or_non_numeric_floats(field, bad_value):
    with pytest.raises(SpecValidationError):
        SearchSpec(**{field: bad_value})


def test_search_validates_bool_enum_and_coerces_finite_numbers():
    assert SearchSpec(cpuct=2).cpuct == 2.0
    assert SearchSpec(root_noise=False).root_noise is False
    assert SearchSpec(search_kind="gumbel").search_kind == "gumbel"
    with pytest.raises(SpecValidationError):
        SearchSpec(root_noise=1)
    with pytest.raises(SpecValidationError):
        SearchSpec(search_kind="alphabeta")


def test_data_validation_and_allowed_sampling_modes():
    for field in ("batch_size", "replay_capacity", "min_replay_size", "num_workers"):
        with pytest.raises(SpecValidationError):
            DataSpec(**{field: 0})
    assert DataSpec(validation_fraction=0.25).validation_fraction == 0.25
    assert DataSpec(sampling="recency").sampling == "recency"
    with pytest.raises(SpecValidationError):
        DataSpec(validation_fraction=float("nan"))
    with pytest.raises(SpecValidationError):
        DataSpec(sampling="random")


def test_gate_validation_and_allowed_enum_values():
    for field in ("games", "min_games"):
        with pytest.raises(SpecValidationError):
            GateSpec(**{field: 0})
    for field in ("promotion_threshold", "confidence"):
        with pytest.raises(SpecValidationError):
            GateSpec(**{field: float("inf")})
    assert GateSpec(metric="score_rate", decision_rule="sprt").metric == "score_rate"
    with pytest.raises(SpecValidationError):
        GateSpec(metric="accuracy")
    with pytest.raises(SpecValidationError):
        GateSpec(decision_rule="always")


def test_run_defaults_to_nested_specs_and_validates_identity():
    run = RunSpec()
    assert isinstance(run.model, ModelSpec)
    assert isinstance(run.search, SearchSpec)
    assert isinstance(run.data, DataSpec)
    assert isinstance(run.gate, GateSpec)
    assert RunSpec(name="nightly-01.a", mode="selfplay", seed=0).seed == 0
    with pytest.raises(SpecValidationError):
        RunSpec(seed=-1)
    with pytest.raises(SpecValidationError):
        RunSpec(seed=True)
    with pytest.raises(SpecValidationError):
        RunSpec(name="")
    with pytest.raises(SpecValidationError):
        RunSpec(name="has spaces")
    with pytest.raises(SpecValidationError):
        RunSpec(mode="benchmark")
    with pytest.raises(SpecValidationError):
        RunSpec(model={})


@pytest.mark.parametrize("spec_type", SPEC_TYPES)
def test_round_trip_preserves_values_and_dict(spec_type):
    original = spec_type()
    restored = spec_type.from_dict(original.to_dict())
    assert restored == original
    assert restored.to_dict() == original.to_dict()


def test_run_round_trip_reconstructs_every_nested_spec():
    original = RunSpec(
        name="contract-run",
        mode="evaluate",
        seed=2**200 + 17,
        model=ModelSpec(num_blocks=7, filters=96, value_head="wdl"),
        search=SearchSpec(num_simulations=257, search_kind="gumbel", temperature=0.5),
        data=DataSpec(batch_size=32, sampling="recency", validation_fraction=0.1),
        gate=GateSpec(games=40, min_games=10, decision_rule="sprt"),
    )
    payload = original.to_dict()
    assert isinstance(payload["model"], dict)
    assert isinstance(payload["search"], dict)
    assert isinstance(payload["data"], dict)
    assert isinstance(payload["gate"], dict)
    restored = RunSpec.from_dict(payload)
    assert restored == original
    assert restored.to_dict() == payload


def test_run_from_dict_accepts_nested_instances():
    model = ModelSpec(filters=64)
    restored = RunSpec.from_dict({"model": model, "seed": 9})
    assert restored.model is model
    assert restored.seed == 9


@pytest.mark.parametrize("spec_type", SPEC_TYPES)
def test_from_dict_rejects_unknown_fields(spec_type):
    payload = spec_type().to_dict()
    payload["future_field"] = 1
    with pytest.raises(SpecValidationError, match="unknown field"):
        spec_type.from_dict(payload)


@pytest.mark.parametrize("spec_type", SPEC_TYPES)
@pytest.mark.parametrize("payload", [None, [], "spec", 3])
def test_from_dict_rejects_non_dictionary_input(spec_type, payload):
    with pytest.raises(SpecValidationError):
        spec_type.from_dict(payload)


def test_run_from_dict_rejects_unknown_fields_inside_nested_specs():
    payload = RunSpec().to_dict()
    payload["search"]["future_knob"] = True
    with pytest.raises(SpecValidationError, match="unknown field"):
        RunSpec.from_dict(payload)


def test_run_from_dict_rejects_invalid_nested_payload_type():
    with pytest.raises(SpecValidationError):
        RunSpec.from_dict({"gate": ["not", "a", "mapping"]})


@pytest.mark.parametrize("spec_type", SPEC_TYPES)
def test_content_hash_is_stable_callable_and_versioned(spec_type):
    instance = spec_type()
    expected = sha256(
        json.dumps(
            instance.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    assert isinstance(instance.content_hash, str)
    assert instance.content_hash == expected
    assert instance.content_hash == instance.content_hash()
    assert spec_type.from_dict(instance.to_dict()).content_hash == instance.content_hash
    assert replace(instance, schema_version=2).content_hash != instance.content_hash


def test_content_hash_changes_when_any_contract_value_changes():
    run = RunSpec()
    changed_runs = (
        replace(run, name="other"),
        replace(run, mode="selfplay"),
        replace(run, seed=1),
        replace(run, model=replace(run.model, filters=64)),
        replace(run, search=replace(run.search, num_simulations=128)),
        replace(run, data=replace(run.data, batch_size=64)),
        replace(run, gate=replace(run.gate, promotion_threshold=0.6)),
    )
    hashes = {run.content_hash, *(changed.content_hash for changed in changed_runs)}
    assert len(hashes) == len(changed_runs) + 1


def test_content_hash_ignores_serialized_key_order():
    run = RunSpec(model=ModelSpec(filters=48))
    payload = run.to_dict()
    reordered = dict(reversed(list(payload.items())))
    reordered["model"] = dict(reversed(list(payload["model"].items())))
    assert RunSpec.from_dict(reordered).content_hash == run.content_hash


def test_to_dict_returns_an_independent_nested_copy():
    run = RunSpec()
    payload = run.to_dict()
    payload["model"]["filters"] = 999
    payload["search"]["num_simulations"] = 999
    assert run.model.filters == 32
    assert run.search.num_simulations == 64
    assert RunSpec().to_dict()["model"]["filters"] == 32

@pytest.mark.parametrize(
    ("factory", "field", "value"),
    [
        (SearchSpec, "dirichlet_alpha", 0.0),
        (SearchSpec, "dirichlet_alpha", -1.0),
        (SearchSpec, "dirichlet_epsilon", -0.1),
        (SearchSpec, "dirichlet_epsilon", 1.5),
        (SearchSpec, "temperature", -1.0),
        (SearchSpec, "cpuct", -0.5),
        (SearchSpec, "gumbel_c_visit", 0.0),
        (SearchSpec, "gumbel_c_scale", 0.0),
        (DataSpec, "validation_fraction", -0.1),
        (DataSpec, "validation_fraction", 1.5),
        (GateSpec, "confidence", 0.0),
        (GateSpec, "confidence", 1.0),
        (GateSpec, "promotion_threshold", 1.5),
        (RunSpec, "seed", 2**4096),
    ],
)
def test_spec_ranges_reject_out_of_domain_values(factory, field, value):
    with pytest.raises(SpecValidationError):
        factory(**{field: value})


def test_spec_ranges_accept_boundary_values():
    SearchSpec(dirichlet_epsilon=0.0)
    SearchSpec(dirichlet_epsilon=1.0)
    SearchSpec(temperature=0.0)
    DataSpec(validation_fraction=0.0)
    DataSpec(validation_fraction=1.0)
    GateSpec(confidence=0.5)
    RunSpec(seed=2**4096 - 1)
