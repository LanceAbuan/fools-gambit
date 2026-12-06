"""Determinism and independence tests for CPU-only engine RNG streams."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

_RNG_PATH = Path(__file__).parents[1] / "training" / "engine" / "rng.py"
_MODULE_NAME = "_engine_rng_contract_under_test"
_module_spec = importlib.util.spec_from_file_location(_MODULE_NAME, _RNG_PATH)
assert _module_spec is not None and _module_spec.loader is not None
rng_module = importlib.util.module_from_spec(_module_spec)
sys.modules[_MODULE_NAME] = rng_module
_module_spec.loader.exec_module(rng_module)

DeterministicStreams = rng_module.DeterministicStreams


def draw(stream, count=6):
    return [stream.random() for _ in range(count)]


def test_root_seed_is_exposed_and_seed_keyword_is_supported():
    assert DeterministicStreams(17).root_seed == 17
    assert DeterministicStreams(root_seed=17).seed == 17
    assert draw(DeterministicStreams(17).for_name("x")) == draw(
        DeterministicStreams(seed=17).for_name("x")
    )
    assert "17" in repr(DeterministicStreams(17))


def test_seed_constructor_rejects_ambiguous_or_invalid_values():
    with pytest.raises(ValueError):
        DeterministicStreams(1, seed=2)
    with pytest.raises(TypeError):
        DeterministicStreams(True)
    with pytest.raises(TypeError):
        DeterministicStreams(1.5)


def test_all_derivation_methods_return_random_instances():
    streams = DeterministicStreams(42)
    assert isinstance(streams.for_name("selfplay"), random.Random)
    assert isinstance(streams.for_index(0), random.Random)
    assert isinstance(streams.child("learner"), random.Random)


def test_same_seed_and_name_reproduce_identical_sequences():
    left = DeterministicStreams(123456789)
    right = DeterministicStreams(123456789)
    assert draw(left.for_name("selfplay"), 20) == draw(right.for_name("selfplay"), 20)
    assert draw(left.child("gate"), 20) == draw(right.child("gate"), 20)


def test_same_seed_and_index_reproduce_identical_sequences():
    left = DeterministicStreams(2026)
    right = DeterministicStreams(2026)
    for index in (0, 1, 7, 2**80, 10**5000, -1):
        assert draw(left.for_index(index), 20) == draw(right.for_index(index), 20)


def test_child_is_an_exact_alias_for_for_name():
    streams = DeterministicStreams(9)
    assert draw(streams.child("worker"), 20) == draw(streams.for_name("worker"), 20)


def test_different_names_produce_independent_sequences():
    streams = DeterministicStreams(9)
    names = ["selfplay", "learner", "gate", "evaluation", "opening", ""]
    sequences = [draw(streams.for_name(name), 12) for name in names]
    for index, sequence in enumerate(sequences):
        assert sequence not in sequences[index + 1 :]


def test_different_indices_produce_independent_sequences():
    streams = DeterministicStreams(9)
    sequences = [draw(streams.for_index(index), 12) for index in range(32)]
    assert len({tuple(sequence) for sequence in sequences}) == len(sequences)


def test_name_and_index_namespaces_are_domain_separated():
    streams = DeterministicStreams(9)
    assert draw(streams.for_name("0")) != draw(streams.for_index(0))
    assert draw(streams.for_name("1")) != draw(streams.for_index(1))


def test_different_root_seeds_produce_independent_sequences():
    assert draw(DeterministicStreams(1).for_name("same")) != draw(
        DeterministicStreams(2).for_name("same")
    )
    assert draw(DeterministicStreams(0).for_index(5)) != draw(
        DeterministicStreams(-1).for_index(5)
    )


def test_streams_have_independent_random_state():
    streams = DeterministicStreams(77)
    first = streams.for_name("first")
    second = streams.for_name("second")
    before = draw(DeterministicStreams(77).for_name("first"), 8)
    draw(first, 3)
    draw(second, 11)
    assert draw(first, 5) == before[3:]


@pytest.mark.parametrize(
    "seed",
    [-(2**300) - 11, -1, 0, 1, 2**31 - 1, 2**256 + 99, 2**4096 + 3],
)
def test_seed_edge_cases_are_reproducible(seed):
    left = DeterministicStreams(seed)
    right = DeterministicStreams(seed)
    assert left.root_seed == seed
    assert draw(left.for_name("edge"), 10) == draw(right.for_name("edge"), 10)
    assert draw(left.for_index(0), 10) == draw(right.for_index(0), 10)


def test_extremely_large_seed_avoids_decimal_conversion_limits():
    seed = 10**5000
    left = DeterministicStreams(seed)
    right = DeterministicStreams(seed)
    assert left.root_seed == seed
    assert draw(left.for_name("huge"), 10) == draw(right.for_name("huge"), 10)


def test_name_edge_cases_are_reproducible_and_distinct():
    streams = DeterministicStreams(0)
    for name in ("", "a", "A", "worker-0", "\u265f", "x" * 1000):
        assert draw(streams.for_name(name)) == draw(DeterministicStreams(0).for_name(name))
    assert draw(streams.for_name("")) != draw(streams.for_name("a"))
    assert draw(streams.for_name("A")) != draw(streams.for_name("a"))


def test_name_and_index_inputs_are_validated():
    streams = DeterministicStreams(0)
    with pytest.raises(TypeError):
        streams.for_name(1)
    with pytest.raises(TypeError):
        streams.child(None)
    with pytest.raises(TypeError):
        streams.for_index(1.5)
    with pytest.raises(TypeError):
        streams.for_index(True)