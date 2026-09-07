# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Tests for the MX exclusion list and the reconstruction score it ranks on.

The list decides which tensors ``weight_spec.json`` reads back from the original shard after a
loader has compressed every target to MX. Every target is compressed either way, so an exclusion is
a byte cost and nothing else -- which is why selection is a budget rather than a threshold, and why
the properties pinned here are the ones a wrong list would come from:

  - ``noise_ratio`` is defined against a same-shape gaussian, so a tensor with no exploitable
    structure scores near 1.0 and a smooth one clearly below it, at any height. That normalization
    is the only reason one number is comparable across the thousands of shapes in a checkpoint.
  - which tensors get scored at all: rank-1 norms and biases and non-float storage are not
    conversion inputs, and a loader pushes its whole stream through rather than pre-filtering.
  - the ranking puts the unmeasurable first and the worst-reconstructing next, the budget is never
    exceeded, and one oversized tensor does not strand the rest of it.
  - resolution against the compressed and original weight maps cannot silently drop an exclusion.
  - the artifact is byte-reproducible and pins the encoder that produced it, because a list built
    against a different shared-exponent rule no longer describes the shards on disk.

All tests run on CPU in seconds with no model downloads.
"""

import json
import logging
from pathlib import Path

import pytest
import torch

from QEfficient.quantization.exclusion import (
    ExclusionList,
    ExclusionListBuilder,
    Fallback,
    iter_safetensors,
    resolve_weight_sources,
    scan_checkpoint,
    shard_map,
)
from QEfficient.quantization.formats import get_format, lut_digest
from QEfficient.quantization.reconstruction import reconstruction_report

MXFP6 = get_format("mxfp6_e2m3")


def _generator(seed=0):
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------------------
# The reconstruction score: noise-normalized error, and why an absolute tau does not transfer
# --------------------------------------------------------------------------------------
#
# The property under test: a block-scaled format has an almost fixed *absolute* relative
# error on unstructured data, so the informative number is how far below that floor a
# tensor falls (``noise_ratio``), not the absolute error itself. These tests pin the mechanism
# on synthetic tensors so the property does not require a download.


def test_gaussian_weight_has_noise_ratio_near_one():
    """Unstructured data is the reference point the ratio is defined against: a format finds
    no structure to exploit in noise, so a gaussian tensor's own round trip should score
    almost exactly at the noise floor computed for its own shape."""
    weight = torch.randn(64, 128, generator=_generator())
    report = reconstruction_report(weight, MXFP6)
    assert 0.95 <= report.noise_ratio <= 1.05


def test_smooth_weight_has_noise_ratio_well_below_one():
    """Block-scale error is driven by *intra-block dynamic range*, not matrix rank -- a
    low-rank matrix does not reliably compress under a per-row block scale. A tensor with a
    smooth, low-dynamic-range profile within each block does: it must score clearly under
    the noise floor, which is the separation the whole normalization exists to make
    visible."""
    weight = torch.ones(64, 128) * torch.linspace(1.0, 2.0, 128)
    report = reconstruction_report(weight, MXFP6)
    assert report.noise_ratio < 0.9


@pytest.mark.parametrize("rows", [8, 64, 1024])
def test_noise_ratio_is_stable_across_reference_row_counts(rows):
    """The gaussian reference is capped to a fixed row count for memory (a full-height probe
    on a real lm_head OOM-killed earlier measurement passes). A gaussian tensor scored at any
    of these heights must still land near 1.0, or the cap would be biasing the floor it is
    supposed to approximate."""
    weight = torch.randn(rows, 128, generator=_generator())
    report = reconstruction_report(weight, MXFP6)
    assert 0.9 <= report.noise_ratio <= 1.1


def test_all_zero_weight_raises_rather_than_reporting_a_perfect_score():
    """0/0 must not read as 'reconstructs perfectly' -- the same rule ``relative_error``
    already followed, extended to the ratio built on top of it."""
    with pytest.raises(ValueError, match="all zeros"):
        reconstruction_report(torch.zeros(8, 32), MXFP6)


def test_a_partial_trailing_block_scores_as_if_the_padding_were_not_there():
    """``K % 32 != 0`` is normal (Kimi's MLA projections are 1536 wide against a 32-element
    block). The pad is an artifact of the layout, so scoring it would credit the format with
    reconstructing zeros perfectly and understate the error."""
    partial = torch.randn(8, 40, generator=_generator(3))
    padded = torch.cat([partial, torch.zeros(8, 24)], dim=1)

    assert reconstruction_report(partial, MXFP6).relative_error == pytest.approx(
        reconstruction_report(padded, MXFP6).relative_error, rel=1e-6
    )


def test_chunked_scoring_agrees_with_a_single_pass():
    """Peak memory is bounded by scoring a slice of rows at a time, which is only safe because MX
    blocks run along the last axis. A row split therefore cannot move any statistic."""
    weight = torch.randn(512, 128, generator=_generator(4))

    whole = reconstruction_report(weight, MXFP6, chunk_elements=weight.numel())
    chunked = reconstruction_report(weight, MXFP6, chunk_elements=512)

    for field in ("relative_error", "noise_ratio", "worst_block_error", "collapsed_fraction", "max_abs_error"):
        assert getattr(chunked, field) == pytest.approx(getattr(whole, field), rel=1e-9, abs=1e-12)


# --------------------------------------------------------------------------------------
# The exclusion list
# --------------------------------------------------------------------------------------


def _checkpoint(directory, tensors, shards=None):
    """Write a synthetic safetensors checkpoint and return its directory.

    ``shards=None`` writes the single-file layout with no index, the fallback small models take.
    """
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    if shards is None:
        save_file(dict(tensors), directory / "model.safetensors", metadata={"format": "pt"})
        return directory

    weight_map = {}
    for filename, names in shards.items():
        save_file({name: tensors[name] for name in names}, directory / filename, metadata={"format": "pt"})
        weight_map.update({name: filename for name in names})
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return directory


def _noise(rows=64, cols=96, seed=0):
    """A tensor with no structure the format can exploit, so it scores near 1.0."""
    return torch.randn(rows, cols, generator=_generator(seed)).to(torch.bfloat16)


def _grid(rows=64, cols=96):
    """Values E2M3 represents exactly, so the round trip is lossless and the ratio is 0."""
    return torch.full((rows, cols), 1.5, dtype=torch.bfloat16)


def _built(tensors, budget=1.0, floor=0.0):
    builder = ExclusionListBuilder("mxfp6_e2m3", Fallback.FLOAT16, byte_budget=budget, min_noise_ratio=floor)
    for name, weight in tensors.items():
        builder.observe(name, weight)
    return builder, builder.build()


def test_shard_map_groups_every_tensor_under_the_one_file_that_holds_it(tmp_path):
    """Grouping by shard is what keeps this at one open file: a per-tensor open on Kimi-K2.5's
    64 shards would reopen files thousands of times."""
    tensors = {f"w{index}": torch.zeros(4, 32) for index in range(6)}
    directory = _checkpoint(
        tmp_path / "sharded",
        tensors,
        shards={
            "model-00001-of-00002.safetensors": ["w0", "w2", "w4"],
            "model-00002-of-00002.safetensors": ["w1", "w3", "w5"],
        },
    )

    mapping = shard_map(directory)

    assert mapping["model-00001-of-00002.safetensors"] == ["w0", "w2", "w4"]
    assert sum(len(names) for names in mapping.values()) == len(tensors)


def test_shard_map_falls_back_to_the_single_file_layout_when_there_is_no_index(tmp_path):
    mapping = shard_map(_checkpoint(tmp_path / "single", {"w": torch.zeros(4, 32)}))

    assert mapping == {"model.safetensors": ["w"]}


def test_shard_map_raises_on_a_directory_holding_neither_layout(tmp_path):
    """A mistyped checkpoint path must not read as "a model with nothing to exclude"."""
    (tmp_path / "empty").mkdir()

    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        shard_map(tmp_path / "empty")


def test_only_float_matmul_weights_are_scored():
    """The loader pushes its whole stream through, so filtering happens here. A norm scale or a
    bias is rank 1 and no converter targets it; an already-quantized tensor stores codes rather
    than values, and a round trip against codes measures the wrong thing -- measured, FP8 storage
    scores 0.95 where the same weights in bfloat16 score 1.00, for no reason related to
    sensitivity."""
    builder = ExclusionListBuilder("mxfp6_e2m3", Fallback.FLOAT16)

    assert builder.observe("layers.0.q_proj.weight", _noise()) is not None
    assert builder.observe("layers.0.input_layernorm.weight", torch.ones(64, dtype=torch.bfloat16)) is None
    assert builder.observe("layers.0.experts.gate_up_proj", torch.randn(4, 8, 32).to(torch.bfloat16)) is not None
    assert builder.observe("layers.0.q_proj.weight_packed", torch.zeros(64, 96, dtype=torch.int32)) is None

    assert [score.name for score in builder.scores] == ["layers.0.q_proj.weight", "layers.0.experts.gate_up_proj"]


def test_an_unscorable_tensor_is_excluded_first_rather_than_read_as_a_perfect_round_trip():
    """An all-zero weight makes every relative statistic 0/0. Reporting 0.0 would rank it as the
    most compressible tensor in the model on no evidence, so it is unmeasurable and goes first."""
    builder, exclusion = _built({"zero": torch.zeros(64, 96, dtype=torch.bfloat16), "noise": _noise()}, budget=0.5)

    assert [score.noise_ratio for score in builder.scores if score.name == "zero"] == [None]
    assert exclusion.exclude == {"zero"}


def test_the_worst_reconstructing_tensor_is_the_one_a_single_slot_buys():
    """Ranking is the only thing this metric supplies, so a budget that fits exactly one of three
    equal-sized tensors must spend it on the worst-scoring one."""
    tensors = {f"w{index}": _noise(seed=index) for index in range(3)}

    builder, exclusion = _built(tensors, budget=1 / 3)

    worst = max(builder.scores, key=lambda score: score.noise_ratio)
    assert exclusion.exclude == {worst.name}


def test_the_budget_is_never_exceeded_and_is_reported_against_what_was_observed():
    tensors = {f"w{index}": _noise(seed=index) for index in range(8)}

    _, exclusion = _built(tensors, budget=0.25)

    assert exclusion.observed == 8
    assert exclusion.excluded_bytes <= 0.25 * exclusion.observed_bytes


def test_a_tensor_too_large_for_the_remaining_budget_still_leaves_it_to_smaller_ones():
    """Ending selection at the first tensor that does not fit would strand most of the budget
    behind one wide projection, so an oversized tensor is skipped and the ranking continues."""
    tensors = {"wide": _noise(rows=256, seed=1), "narrow": _noise(rows=16, seed=2)}

    _, exclusion = _built(tensors, budget=0.2)

    assert exclusion.exclude == {"narrow"}


def test_a_tensor_the_format_reconstructs_exactly_is_never_excluded():
    """The floor is what stops a healthy model from spending its budget anyway: with room for
    everything, a tensor the format captures exactly still converts."""
    _, exclusion = _built({"grid": _grid(), "noise": _noise()}, budget=1.0, floor=0.5)

    assert "grid" not in exclusion.exclude
    assert exclusion.exclude == {"noise"}


def test_a_budget_of_zero_excludes_nothing():
    _, exclusion = _built({"noise": _noise()}, budget=0.0)

    assert exclusion.exclude == frozenset()
    assert exclusion.excluded_bytes == 0


@pytest.mark.parametrize("byte_budget", [-0.1, 1.5])
def test_a_budget_outside_the_unit_interval_raises(byte_budget):
    with pytest.raises(ValueError, match="fraction of observed weight bytes"):
        ExclusionListBuilder("mxfp6_e2m3", Fallback.FLOAT16, byte_budget=byte_budget)


def test_a_negative_floor_raises():
    with pytest.raises(ValueError, match="min_noise_ratio must be non-negative"):
        ExclusionListBuilder("mxfp6_e2m3", Fallback.FLOAT16, min_noise_ratio=-1.0)


def test_the_list_pins_the_encoder_that_produced_it(tmp_path):
    """A list is only valid for the converter that wrote the shards: a different shared-exponent
    rule reconstructs differently, so the scores stop describing what is on disk. The phase-1
    spec's rule is one binade off OCP's, which is exactly this failure."""
    _, exclusion = _built({"noise": _noise()})

    payload = json.loads(Path(exclusion.save(tmp_path / "sub" / "mx_exclusion_list.json")).read_text())

    assert payload["numerics"]["lut_digest"] == lut_digest()
    assert payload["numerics"]["scale_convention"] == "ocp_mx_v1.0"
    assert payload["numerics"]["precision"] == "mxfp6_e2m3"
    assert payload["numerics"]["fallback"] == "float16"


def test_the_list_round_trips_and_is_byte_reproducible(tmp_path):
    """A file whose bytes move between runs cannot be diffed, and a diff is the only way a
    reviewer argues with a precision decision."""
    tensors = {f"w{index}": _noise(seed=index) for index in range(5)}
    _, first = _built(tensors, budget=0.5)
    _, second = _built(tensors, budget=0.5)

    first_bytes = Path(first.save(tmp_path / "first.json")).read_bytes()
    assert first_bytes == Path(second.save(tmp_path / "second.json")).read_bytes()
    assert ExclusionList.load(tmp_path / "first.json") == first


def test_resolution_points_excluded_tensors_at_the_original_shard_and_the_rest_at_the_compressed_one():
    """This is what the list is for: both artifacts are on disk and weight_spec.json chooses."""
    exclusion = ExclusionList(frozenset({"b"}), "mxfp6_e2m3", "float16", lut_digest(), 0.03, 1.0, 3, 0, 1)

    resolved = resolve_weight_sources(
        exclusion,
        compressed={"a": "mx-00001.safetensors", "b": "mx-00001.safetensors"},
        original={"a": "bf16-00001.safetensors", "b": "bf16-00001.safetensors"},
    )

    assert resolved == {"a": "mx-00001.safetensors", "b": "bf16-00001.safetensors"}


def test_an_excluded_tensor_with_no_original_shard_raises_instead_of_falling_through():
    """Falling through to the compressed shard would drop the exclusion silently, which is the
    one failure mode that looks exactly like the list working."""
    exclusion = ExclusionList(frozenset({"b"}), "mxfp6_e2m3", "float16", lut_digest(), 0.03, 1.0, 2, 0, 1)

    with pytest.raises(KeyError, match="excluded but absent"):
        resolve_weight_sources(exclusion, compressed={"b": "mx.safetensors"}, original={"a": "bf16.safetensors"})


def test_resolution_warns_when_the_list_names_tensors_the_checkpoint_does_not_have(caplog):
    """A list built for a different model resolves cleanly and excludes nothing, so it has to say
    so.

    Levelled on the ``QEfficient`` logger rather than the root one: another test module raises that
    logger to ERROR at import time, so a root-only ``at_level`` would capture nothing.
    """
    exclusion = ExclusionList(frozenset({"stale"}), "mxfp6_e2m3", "float16", lut_digest(), 0.03, 1.0, 1, 0, 1)

    with caplog.at_level(logging.WARNING, logger="QEfficient"):
        resolved = resolve_weight_sources(exclusion, compressed={"a": "mx.safetensors"}, original={})

    assert resolved == {"a": "mx.safetensors"}
    assert "not in the compressed weight map" in caplog.text


def test_scanning_a_checkpoint_on_disk_reaches_the_same_list_as_pushing_it(tmp_path):
    """The pull path for callers with no converter to hook, and the one used to place a budget on a
    real checkpoint. It must agree with the push path exactly, or a list validated one way would
    not describe what the other produces. A filter narrows it to a layer prefix, which on
    GLM-4.5-Air was enough: a cut calibrated on layers 0-3 classified all 88 held-out tensors the
    same way."""
    targets = {"model.layers.0.q_proj.weight": _noise(seed=1), "model.layers.0.down_proj.weight": _noise(seed=2)}
    tensors = {
        **targets,
        "model.layers.1.q_proj.weight": _noise(seed=3),
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    directory = _checkpoint(tmp_path / "ckpt", tensors)

    exclusion = scan_checkpoint(
        directory,
        "mxfp6_e2m3",
        Fallback.FLOAT16,
        name_filter=lambda name: ".layers.0." in name,
        byte_budget=0.5,
        min_noise_ratio=0.0,
    )

    _, pushed = _built(targets, budget=0.5)
    assert exclusion.observed == 2
    assert exclusion.exclude == pushed.exclude
    assert len(exclusion.exclude) == 1


def test_iteration_yields_one_tensor_at_a_time_for_the_names_selected(tmp_path):
    directory = _checkpoint(
        tmp_path / "ckpt",
        {"keep": torch.zeros(4, 32), "drop": torch.zeros(4, 32)},
        shards={"a.safetensors": ["keep"], "b.safetensors": ["drop"]},
    )

    yielded = list(iter_safetensors(directory, name_filter=lambda name: name == "keep"))

    assert [name for name, _ in yielded] == ["keep"]
    assert yielded[0][1].shape == (4, 32)
