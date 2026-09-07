# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Math tests for the sensitivity metric and its two evidence sources.

``s_L`` is the number the whole harness turns into a "don't convert" decision, so the
properties asserted here are the ones a wrong exclude list would violate:

  - closed forms: with an identity Hessian ``s_L`` reduces to a Frobenius ratio, and with
    a diagonal Hessian to a channel-weighted one. Both are checkable by hand.
  - scale invariance in ``W`` and in ``H`` -- the property that makes a single ``tau``
    comparable across layers of different widths.
  - the mode ladder: ``full``/``blockdiag(32)``/``diag`` agree on block-structured
    curvature (the justification for degrading to ``blockdiag``), and also agree to a few
    percent for realistic MX error even on dense curvature -- but diverge by two orders of
    magnitude when the error aligns with cross-channel curvature. That last case is why
    mode is recorded per module and extrapolation is keyed on it.
  - ``select_mode`` is deterministic, monotone in the budget, and never silently exceeds it.
  - streaming accumulation matches one-shot accumulation, so batching the calibration
    stream cannot move a score.
  - the outlier veto fires on a profile the Hessian metric provably misses -- the case
    that motivates having a second evidence source at all.
  - degenerate inputs raise instead of returning a plausible number: an empty stream, an
    all-zero activation, a null-space weight, a NaN.
  - candidate enumeration reaches the tensors a module-centric walk misses (3-D expert
    stacks, bare-parameter routers), resolves the contracted axis by observation rather
    than convention, and refuses to guess when the shape is ambiguous. A score is only as
    correct as the axis it was contracted over, which is why this lives with the math.
  - the ``simulate_numerics`` entry point turns all of the above into two files: a config
    that rejects a typo instead of silently dropping a threshold, a run that demotes a
    noise-like tensor and converts a compressible one *through a real export graph*, and
    artifacts that are byte-reproducible -- because a manifest whose bytes move between
    runs cannot be diffed, and a diff is the only way a reviewer can argue with a verdict.

All tests run on CPU in seconds with no model downloads.
"""

import copy
import io
import json
import sys
from pathlib import Path

import onnx
import pytest
import torch
import yaml
from onnx import helper
from torch import nn

from QEfficient.quantization.binding import (
    MATMUL_OPS,
    bind,
    live_fqns,
    output_names,
)
from QEfficient.quantization.candidates import (
    WeightCandidate,
    enumerate_candidates,
    resolve_contract_dim,
)
from QEfficient.quantization.exclusion import (
    ExclusionList,
    ExclusionListBuilder,
    iter_safetensors,
    resolve_weight_sources,
    scan_checkpoint,
    shard_map,
)
from QEfficient.quantization.formats import get_format, lut_digest, quantize_blocks
from QEfficient.quantization.fp8 import FP8Granularity, FP8Spec
from QEfficient.quantization.hessian import (
    DEFAULT_RIDGE,
    MIN_BLOCK_SIZE,
    BlockDiagonalHessian,
    DiagonalHessian,
    FullHessian,
    HessianMode,
    make_accumulator,
    select_mode,
    sensitivity,
)
from QEfficient.quantization.manifest import (
    demoted_node_names,
    write_manifest,
    write_npi,
)
from QEfficient.quantization.outlier import (
    DEFAULT_OUTLIER_VETO_RATIO,
    OutlierAccumulator,
    OutlierStats,
    outlier_ratio,
)
from QEfficient.quantization.policy import (
    DEFAULT_HESSIAN_BUDGET_BYTES,
    Decision,
    Fallback,
    PrecisionPolicy,
    decide,
)
from QEfficient.quantization.reconstruction import (
    DEFAULT_NOISE_RATIO_TAU,
    DEFAULT_RECONSTRUCTION_TAU,
    ReconstructionReport,
    reconstruction_report,
)
from QEfficient.quantization.simulate import (
    DEFAULT_CALIBRATION_SEQ_LEN,
    SimulateNumericsConfig,
    _candidates_from_bindings,
    simulate,
)

BYTES_PER_FP32 = 4


def _generator(seed=0):
    return torch.Generator().manual_seed(seed)


def _fit(accumulator, activations, ridge=DEFAULT_RIDGE):
    accumulator.update(activations)
    return accumulator.finalize(ridge=ridge)


# --------------------------------------------------------------------------------------
# Closed forms
# --------------------------------------------------------------------------------------


def test_isotropic_hessian_reduces_sensitivity_to_frobenius_ratio():
    """With ``H`` proportional to ``I`` the metric carries no curvature information, so it
    must collapse to the plain relative Frobenius error. The one case checkable entirely by
    hand, and the reason ``s_L`` is scale-free in ``H``: the ``1/n`` from averaging ``n``
    one-hot rows cancels between numerator and denominator."""
    n, out = 16, 8
    accumulator = _fit(FullHessian(n), torch.eye(n), ridge=0.0)
    assert torch.allclose(accumulator.hessian, torch.eye(n) / n)

    weight = torch.randn(out, n, generator=_generator())
    quantized = weight + 0.01 * torch.randn(out, n, generator=_generator(1))

    expected = ((quantized - weight).pow(2).sum() / weight.pow(2).sum()).item()
    assert sensitivity(weight, quantized, accumulator) == pytest.approx(expected, rel=1e-6)


def test_diagonal_hessian_reduces_sensitivity_to_channel_weighted_ratio():
    """A diagonal Hessian must weight each input channel by its own second moment."""
    n, out = 32, 4
    scale = torch.linspace(1.0, 10.0, n)
    # One row per channel, so column j has infinity norm scale[j] and diag(H) = scale**2.
    activations = torch.diag(scale)
    accumulator = _fit(DiagonalHessian(n), activations, ridge=0.0)

    weight = torch.randn(out, n, generator=_generator())
    quantized = weight + 0.05 * torch.randn(out, n, generator=_generator(1))

    weights_per_channel = scale.pow(2) / n  # H = (1/K) X^T X with K = n rows
    expected = (
        ((quantized - weight).pow(2) * weights_per_channel).sum() / (weight.pow(2) * weights_per_channel).sum()
    ).item()
    assert sensitivity(weight, quantized, accumulator) == pytest.approx(expected, rel=1e-6)


def test_lossless_quantization_scores_exactly_zero():
    """A representable weight must score 0.0, not a small positive epsilon: rule 5 of the
    decision lattice compares against ``tau`` directly."""
    n = 64
    accumulator = _fit(FullHessian(n), torch.randn(256, n, generator=_generator()))
    weight = torch.randn(8, n, generator=_generator(1))
    assert sensitivity(weight, weight.clone(), accumulator) == 0.0


# --------------------------------------------------------------------------------------
# Invariances -- what makes a single tau meaningful across layers
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("weight_scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("activation_scale", [1e-2, 1.0, 1e2])
def test_sensitivity_is_scale_free_in_weight_and_hessian(weight_scale, activation_scale):
    """``s_L`` is a ratio of two quadratic forms in the same metric, so rescaling either
    the weight or the activations must leave it unchanged. Without this, ``tau`` would
    have to be retuned per layer width and the harness would not generalize."""
    n, out = 64, 16
    activations = torch.randn(512, n, generator=_generator())
    weight = torch.randn(out, n, generator=_generator(1))
    perturbation = 0.02 * torch.randn(out, n, generator=_generator(2))

    baseline = sensitivity(weight, weight + perturbation, _fit(FullHessian(n), activations))
    scaled = sensitivity(
        weight * weight_scale,
        (weight + perturbation) * weight_scale,
        _fit(FullHessian(n), activations * activation_scale),
    )
    assert scaled == pytest.approx(baseline, rel=1e-4)


def test_ridge_is_scale_relative_and_barely_moves_a_conditioned_score():
    """Ridge exists to keep the denominator non-zero, not to shape the score. On a
    well-conditioned Hessian it must be nearly invisible."""
    n = 64
    activations = torch.randn(4096, n, generator=_generator())
    weight = torch.randn(16, n, generator=_generator(1))
    quantized = weight + 0.02 * torch.randn(16, n, generator=_generator(2))

    unregularized = sensitivity(weight, quantized, _fit(FullHessian(n), activations, ridge=0.0))
    regularized = sensitivity(weight, quantized, _fit(FullHessian(n), activations, ridge=DEFAULT_RIDGE))
    assert regularized == pytest.approx(unregularized, rel=0.05)


def test_ridge_rescues_a_rank_deficient_calibration_set():
    """Fewer calibration rows than channels makes ``H`` singular. Without ridge a weight
    in the null space has a zero denominator and is unscorable; with ridge it is scored.
    This is the whole reason ridge is on by default."""
    n = 32
    activations = torch.randn(4, n, generator=_generator())  # rank 4 << n
    null_space_weight = torch.linalg.svd(activations)[2][-1].unsqueeze(0)  # last right singular vector
    quantized = null_space_weight * 0.5

    with pytest.raises(ValueError, match="null space"):
        sensitivity(null_space_weight, quantized, _fit(FullHessian(n), activations, ridge=0.0))

    scored = sensitivity(null_space_weight, quantized, _fit(FullHessian(n), activations, ridge=DEFAULT_RIDGE))
    assert scored == pytest.approx(0.25, rel=1e-3)  # dW = -0.5 W, so s_L = 0.25 exactly


# --------------------------------------------------------------------------------------
# The mode ladder -- G6
# --------------------------------------------------------------------------------------


def _block_correlated_activations(num_samples, n, block_size, seed=0):
    """Activations whose channels correlate only *within* ``block_size`` blocks, so the
    true covariance is block diagonal."""
    generator = _generator(seed)
    blocks = n // block_size
    shared = torch.randn(num_samples, blocks, 1, generator=generator)
    private = torch.randn(num_samples, blocks, block_size, generator=generator)
    return (shared + 0.3 * private).reshape(num_samples, n)


def _dense_activations(num_samples, n, seed=0):
    """One dominant direction shared by *all* channels: maximally non-block-diagonal, so
    the cheaper modes have the most to lose."""
    generator = _generator(seed)
    return torch.randn(num_samples, 1, generator=generator) * torch.ones(1, n) + 0.1 * torch.randn(
        num_samples, n, generator=generator
    )


def test_blockdiag_matches_full_on_block_structured_curvature():
    """The justification for degrading to ``blockdiag(32)``: when curvature is confined to
    32-column blocks -- which is what a shared MX exponent creates -- the cheap mode is
    not an approximation of convenience, it is the same number."""
    n, out = 64, 8
    activations = _block_correlated_activations(20000, n, MIN_BLOCK_SIZE)
    weight = torch.randn(out, n, generator=_generator(1))
    quantized = quantize_blocks(weight, get_format("mxfp4_e2m1"))

    full = sensitivity(weight, quantized, _fit(FullHessian(n), activations))
    blockdiag = sensitivity(weight, quantized, _fit(BlockDiagonalHessian(n, MIN_BLOCK_SIZE), activations))
    assert blockdiag == pytest.approx(full, rel=0.05)


def test_quadratic_forms_diverge_across_modes_even_when_the_ratio_does_not():
    """Why ``s_L`` must be reported as a *ratio* and never as a raw quadratic form.

    On dense curvature the three modes disagree by tens of percent on
    ``trace(W H W^T)`` -- the cheaper modes discard real off-diagonal mass. The ratio is
    far more robust because that same discarded mass scales numerator and denominator
    together. A caller that compared raw numerators across modes would be comparing
    incommensurable numbers; the manifest therefore stores the ratio.
    """
    n, out = 64, 8
    activations = _dense_activations(20000, n)
    weight = torch.randn(out, n, generator=_generator(1))

    forms = {
        name: _fit(factory(n), activations).quadratic_form(weight).item()
        for name, factory in (
            ("full", FullHessian),
            ("blockdiag", lambda width: BlockDiagonalHessian(width, MIN_BLOCK_SIZE)),
            ("diag", DiagonalHessian),
        )
    }
    # Cheaper modes zero out negative off-diagonal mass, so they over-estimate here.
    assert forms["full"] < forms["blockdiag"] < forms["diag"]
    assert (forms["diag"] - forms["full"]) / forms["full"] > 0.3, (
        f"expected the modes to disagree materially on the raw form, got {forms}"
    )


def test_mode_choice_changes_s_L_when_error_aligns_with_cross_channel_curvature():
    """The concrete reason a mode change is a discontinuity, not noise (G6).

    When ``dW`` lies along the dominant *cross-channel* eigenvector of ``H``, that is
    precisely the direction the cheaper modes cannot see: ``full`` scores 0.23,
    ``blockdiag(32)`` 0.095, ``diag`` 0.0025 -- two orders of magnitude apart, straddling
    any plausible ``tau``. So the same tensor is "sensitive" or "convertible" depending
    only on how much memory the budget allowed. This is why the mode is recorded per
    module and why §11's extrapolation groups are keyed on it.
    """
    n, out = 64, 8
    activations = _dense_activations(20000, n)
    weight = torch.randn(out, n, generator=_generator(1))

    # Dominant eigenvector of the dense Hessian: the all-ones-ish shared direction.
    hessian = _fit(FullHessian(n), activations, ridge=0.0).hessian
    eigenvalues, eigenvectors = torch.linalg.eigh(hessian)
    assert eigenvalues[-1] > 100 * eigenvalues[-2], "test needs one clearly dominant direction"
    aligned = eigenvectors[:, -1].unsqueeze(0).expand(out, n)
    quantized = weight + 0.05 * weight.norm() / (out**0.5) * aligned

    scores = {
        "full": sensitivity(weight, quantized, _fit(FullHessian(n), activations)),
        "blockdiag": sensitivity(weight, quantized, _fit(BlockDiagonalHessian(n, MIN_BLOCK_SIZE), activations)),
        "diag": sensitivity(weight, quantized, _fit(DiagonalHessian(n), activations)),
    }
    assert scores["full"] > 2 * scores["blockdiag"] > 10 * scores["diag"], (
        f"cheaper modes should badly under-report cross-channel error, got {scores}"
    )


def test_ratio_is_mode_robust_for_realistic_mx_error():
    """The other half of the picture, and the reason ``blockdiag`` is usable in practice.

    For an *actual* MX round-trip error -- which is spread across channels rather than
    aligned with one eigenvector -- the three modes agree on ``s_L`` to a few percent even
    on dense curvature. Together with the previous test this bounds the risk of degrading:
    the mode matters when the error is adversarially aligned, not for typical quantization
    noise. If this ever regresses, `blockdiag` has stopped being a safe default.
    """
    n, out = 64, 8
    activations = _dense_activations(20000, n)
    weight = torch.randn(out, n, generator=_generator(1))
    quantized = quantize_blocks(weight, get_format("mxfp4_e2m1"))

    full = sensitivity(weight, quantized, _fit(FullHessian(n), activations))
    for factory in (lambda width: BlockDiagonalHessian(width, MIN_BLOCK_SIZE), DiagonalHessian):
        assert sensitivity(weight, quantized, _fit(factory(n), activations)) == pytest.approx(full, rel=0.05)


@pytest.mark.parametrize("n", [1, 7, 32, 33, 64])
def test_blockdiag_with_full_width_block_equals_full(n):
    """``blockdiag(n)`` is the full Hessian by construction. Pins the padding path: a
    block width that does not divide ``n`` must not let padding contribute."""
    activations = torch.randn(512, n, generator=_generator())
    weight = torch.randn(4, n, generator=_generator(1))
    quantized = weight + 0.03 * torch.randn(4, n, generator=_generator(2))

    full = sensitivity(weight, quantized, _fit(FullHessian(n), activations))
    blocked = sensitivity(weight, quantized, _fit(BlockDiagonalHessian(n, n), activations))
    assert blocked == pytest.approx(full, rel=1e-4)


def test_blockdiag_pads_trailing_block_without_polluting_it():
    """A partial trailing block must be scaled by its real channels only. Compared against
    a full Hessian with the cross-block terms zeroed by hand."""
    n, block_size, out = 40, 32, 4  # trailing block holds 8 real channels
    activations = torch.randn(2048, n, generator=_generator())
    weight = torch.randn(out, n, generator=_generator(1))

    reference = _fit(FullHessian(n), activations, ridge=0.0)
    mask = torch.zeros(n, n)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        mask[start:stop, start:stop] = 1.0
    expected = ((weight @ (reference.hessian * mask)) * weight).sum()

    blocked = _fit(BlockDiagonalHessian(n, block_size), activations, ridge=0.0)
    assert blocked.quadratic_form(weight) == pytest.approx(expected.item(), rel=1e-4)


def test_diag_ignores_cross_channel_curvature_by_construction():
    """``diag`` must equal the full form when curvature really is diagonal, which pins
    that it is a projection of the same quantity rather than a different statistic."""
    n = 32
    activations = torch.randn(4096, n, generator=_generator()) * torch.linspace(0.5, 4.0, n)
    weight = torch.randn(4, n, generator=_generator(1))

    full = _fit(FullHessian(n), activations, ridge=0.0)
    diag = _fit(DiagonalHessian(n), activations, ridge=0.0)
    assert torch.allclose(full.hessian.diagonal(), diag.diagonal, rtol=1e-5)
    # Off-diagonal mass is small but non-zero at finite samples, so compare loosely.
    assert diag.quadratic_form(weight).item() == pytest.approx(full.quadratic_form(weight).item(), rel=0.1)


# --------------------------------------------------------------------------------------
# select_mode -- the deterministic rule G6 promises
# --------------------------------------------------------------------------------------


def test_select_mode_prefers_full_when_it_fits():
    n = 512
    spec = select_mode(n, n * n * BYTES_PER_FP32)
    assert spec.mode is HessianMode.FULL
    assert spec.label == "full"


def test_select_mode_degrades_to_blockdiag_then_diag_as_budget_shrinks():
    """Monotone degradation, and the ladder is exactly the three documented rungs."""
    n = 4096
    observed = [select_mode(n, budget).mode for budget in (n * n * 4, n * 512 * 4, n * 32 * 4, n * 4)]
    assert observed == [
        HessianMode.FULL,
        HessianMode.BLOCKDIAG,
        HessianMode.BLOCKDIAG,
        HessianMode.DIAG,
    ]


@pytest.mark.parametrize("n", [64, 4096, 16384])
@pytest.mark.parametrize("divisor", [1, 4, 64, 1024])
def test_select_mode_never_exceeds_its_budget(n, divisor):
    """The rule exists to bound memory; a mode that overruns the stated ceiling would make
    the whole selection theatre. ``blockdiag`` is allowed the padding of one trailing
    block, which is why the bound is stated per-block rather than exactly."""
    budget = max(n * BYTES_PER_FP32, (n * n * BYTES_PER_FP32) // divisor)
    spec = select_mode(n, budget)
    slack = spec.block_size * spec.block_size * BYTES_PER_FP32 if spec.mode is HessianMode.BLOCKDIAG else 0
    assert spec.bytes_required <= budget + slack


def test_select_mode_block_size_is_a_power_of_two_at_or_above_the_mx_block():
    spec = select_mode(4096, 4096 * 100 * BYTES_PER_FP32)
    assert spec.mode is HessianMode.BLOCKDIAG
    assert spec.block_size == 64, "expected the largest fitting power of two, not the exact budget"
    assert spec.block_size >= MIN_BLOCK_SIZE
    assert spec.label == "blockdiag(64)"


def test_select_mode_is_deterministic():
    """Same inputs, same spec -- what lets the manifest record a mode name instead of a
    measured allocation."""
    assert select_mode(4096, 10**7) == select_mode(4096, 10**7)


def test_select_mode_rejects_a_budget_below_the_diagonal():
    """The diagonal is the floor of the ladder. A budget under it is a configuration
    error, and silently overrunning it would defeat the point of a budget."""
    with pytest.raises(ValueError, match="cannot hold even a diagonal"):
        select_mode(4096, 4096 * BYTES_PER_FP32 - 1)


@pytest.mark.parametrize("n", [0, -1])
def test_select_mode_rejects_nonpositive_width(n):
    with pytest.raises(ValueError, match="n must be positive"):
        select_mode(n, 10**9)


@pytest.mark.parametrize(
    "budget,expected",
    [
        (64 * 64 * BYTES_PER_FP32, FullHessian),
        (64 * 32 * BYTES_PER_FP32, BlockDiagonalHessian),
        (64 * 4, DiagonalHessian),
    ],
)
def test_make_accumulator_matches_select_mode(budget, expected):
    """The memory rule must live in one place; a layer's mode cannot depend on its call
    site."""
    accumulator = make_accumulator(64, budget)
    assert isinstance(accumulator, expected)
    assert accumulator.spec.mode is select_mode(64, budget).mode


# --------------------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory", [lambda n: FullHessian(n), lambda n: BlockDiagonalHessian(n, 32), lambda n: DiagonalHessian(n)]
)
def test_streaming_accumulation_matches_one_shot(factory):
    """Batching the calibration stream must not move a score, or two runs on identical
    data with different batch sizes would disagree."""
    n = 64
    activations = torch.randn(600, n, generator=_generator())
    weight = torch.randn(8, n, generator=_generator(1))

    one_shot = _fit(factory(n), activations)
    streamed = factory(n)
    for chunk in activations.split(37):  # deliberately uneven
        streamed.update(chunk)
    streamed.finalize()

    assert streamed.num_samples == one_shot.num_samples == 600
    assert streamed.quadratic_form(weight).item() == pytest.approx(one_shot.quadratic_form(weight).item(), rel=1e-4)


def test_accumulator_accepts_leading_batch_dimensions():
    """``(batch, seq, n)`` from a forward hook must behave as ``(batch * seq, n)``."""
    n = 32
    flat = torch.randn(24, n, generator=_generator())
    assert _fit(FullHessian(n), flat.reshape(2, 3, 4, n)).num_samples == 24
    weight = torch.randn(4, n, generator=_generator(1))
    assert _fit(FullHessian(n), flat.reshape(4, 6, n)).quadratic_form(weight).item() == pytest.approx(
        _fit(FullHessian(n), flat).quadratic_form(weight).item(), rel=1e-5
    )


# --------------------------------------------------------------------------------------
# Degenerate inputs must raise, not return something plausible
# --------------------------------------------------------------------------------------


def test_finalize_without_samples_raises():
    """A zero Hessian would score every tensor as insensitive -- the exact silent failure
    that produces a confidently empty exclude list."""
    with pytest.raises(RuntimeError, match="no samples"):
        FullHessian(16).finalize()


def test_quadratic_form_before_finalize_raises():
    accumulator = FullHessian(16)
    accumulator.update(torch.randn(8, 16, generator=_generator()))
    with pytest.raises(RuntimeError, match="before finalize"):
        accumulator.quadratic_form(torch.randn(2, 16))


def test_update_after_finalize_raises():
    accumulator = _fit(FullHessian(16), torch.randn(8, 16, generator=_generator()))
    with pytest.raises(RuntimeError, match="after finalize"):
        accumulator.update(torch.randn(8, 16))


def test_double_finalize_raises():
    accumulator = _fit(FullHessian(16), torch.randn(8, 16, generator=_generator()))
    with pytest.raises(RuntimeError, match="twice"):
        accumulator.finalize()


def test_mismatched_activation_width_raises():
    with pytest.raises(ValueError, match="last dim 16"):
        FullHessian(16).update(torch.randn(8, 15))


def test_mismatched_weight_shape_raises():
    accumulator = _fit(FullHessian(16), torch.randn(64, 16, generator=_generator()))
    with pytest.raises(ValueError, match="shape mismatch"):
        sensitivity(torch.randn(4, 16), torch.randn(5, 16), accumulator)


def test_empty_batch_is_a_no_op_not_an_error():
    """Hooks legitimately fire on empty tensors; that must not corrupt the token count."""
    accumulator = FullHessian(16)
    accumulator.update(torch.zeros(0, 16))
    assert accumulator.num_samples == 0
    accumulator.update(torch.randn(4, 16, generator=_generator()))
    assert accumulator.num_samples == 4


# --------------------------------------------------------------------------------------
# Outlier veto
# --------------------------------------------------------------------------------------


def test_flat_activation_profile_has_ratio_one():
    assert outlier_ratio(torch.full((128, 64), 3.0)) == pytest.approx(1.0)


def test_outlier_ratio_is_scale_invariant():
    activations = torch.randn(256, 64, generator=_generator())
    baseline = outlier_ratio(activations)
    for scale in (1e-4, 1e4):
        assert outlier_ratio(activations * scale) == pytest.approx(baseline, rel=1e-5)


def test_outlier_ratio_recovers_a_planted_channel():
    """A single channel ``k`` times the others must report a ratio close to ``k`` -- the
    quantity rule 4's threshold of 20 is stated in."""
    n = 64
    activations = torch.ones(256, n)
    activations[:, 7] = 50.0
    stats = OutlierAccumulator(n)
    stats.update(activations)
    result = stats.stats()

    assert result.argmax_channel == 7
    assert result.max_abs == pytest.approx(50.0)
    expected_mean = (50.0 + (n - 1)) / n
    assert result.ratio == pytest.approx(50.0 / expected_mean, rel=1e-5)
    assert result.vetoes(DEFAULT_OUTLIER_VETO_RATIO)


def test_outlier_veto_catches_what_the_hessian_metric_misses():
    """The reason two evidence sources exist.

    One channel 200x its neighbours dominates a 32-element MX block's shared exponent, but
    averaged over 64 channels and 4096 tokens it barely moves ``trace(W H W^T)``. So
    ``s_L`` stays well under a plausible ``tau`` while the outlier ratio is far above its
    threshold. If this test ever fails because ``s_L`` grew large, the veto is redundant
    and rule 4 should be revisited -- it is currently load-bearing.
    """
    n, out = 64, 16
    generator = _generator()
    activations = torch.randn(4096, n, generator=generator)
    activations[:, 13] *= 200.0

    weight = torch.randn(out, n, generator=_generator(1))
    quantized = quantize_blocks(weight, get_format("mxfp4_e2m1"))
    score = sensitivity(weight, quantized, _fit(make_accumulator(n, n * n * BYTES_PER_FP32), activations))
    stats = _outlier_stats(activations)

    assert stats.ratio > DEFAULT_OUTLIER_VETO_RATIO, "planted outlier should trip the veto"
    assert not stats.vetoes(threshold=1e9), "veto must respect its threshold argument"
    assert score < 0.1, f"s_L={score:.4g} is too large for this test to demonstrate the gap"


def _outlier_stats(activations):
    accumulator = OutlierAccumulator(activations.shape[-1])
    accumulator.update(activations)
    return accumulator.stats()


def test_outlier_accumulation_is_order_independent():
    """Per-channel maxima combine by ``max``, which is associative and commutative -- so
    unlike the Hessian this statistic is exactly reproducible under any batching, not just
    approximately. Asserted with ``==``, deliberately."""
    n = 32
    activations = torch.randn(500, n, generator=_generator())
    reference = _outlier_stats(activations).ratio

    for chunk_size in (1, 7, 500):
        accumulator = OutlierAccumulator(n)
        for chunk in activations.split(chunk_size):
            accumulator.update(chunk)
        assert accumulator.stats().ratio == reference

    reversed_order = OutlierAccumulator(n)
    for chunk in reversed(activations.split(13)):
        reversed_order.update(chunk)
    assert reversed_order.stats().ratio == reference


def test_outlier_uses_absolute_value():
    """A large negative activation is just as damaging to a shared exponent as a positive
    one."""
    activations = torch.ones(64, 16)
    activations[:, 3] = -40.0
    assert _outlier_stats(activations).argmax_channel == 3
    assert _outlier_stats(activations).max_abs == pytest.approx(40.0)


def test_outlier_stats_without_samples_raises():
    with pytest.raises(RuntimeError, match="no samples"):
        OutlierAccumulator(16).stats()


def test_all_zero_activations_are_unmeasurable_not_flat():
    """0/0 must not be reported as ratio 1.0 -- that reads as "flat profile, safe to
    convert" on evidence that does not exist."""
    accumulator = OutlierAccumulator(16)
    accumulator.update(torch.zeros(32, 16))
    with pytest.raises(RuntimeError, match="undefined"):
        accumulator.stats()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_activations_are_rejected(bad):
    """A NaN would poison the running max and veto every layer downstream of it."""
    activations = torch.ones(8, 16)
    activations[2, 5] = bad
    with pytest.raises(ValueError, match="NaN or Inf"):
        OutlierAccumulator(16).update(activations)


def test_outlier_stats_may_be_read_repeatedly_while_streaming():
    """Callers watch the ratio converge to decide whether more calibration is warranted,
    so ``stats()`` must not close the accumulator."""
    n = 16
    accumulator = OutlierAccumulator(n)
    accumulator.update(torch.ones(4, n))
    assert accumulator.stats().ratio == pytest.approx(1.0)

    spiked = torch.ones(4, n)
    spiked[:, 0] = 30.0
    accumulator.update(spiked)
    assert accumulator.stats().ratio > 10.0
    assert accumulator.num_samples == 8


# --------------------------------------------------------------------------------------
# Candidate enumeration: the tensors a module-centric walk never sees
# --------------------------------------------------------------------------------------

# The two aliasing conventions the QEff MoE wrappers actually use, reduced to the smallest
# shape that still distinguishes them. Both register derived projections alongside the
# checkpoint parameters they replace; they differ in whether the derived ones are views or
# copies, which is exactly what makes storage identity insufficient as a dedupe rule.
EXPERTS, HIDDEN, INTERMEDIATE = 4, 8, 6


class _ViewDerivedExperts(nn.Module):
    """Qwen3.5 convention: derived projections are transposed *views* over the parent."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN))
        self.down_proj = nn.Parameter(torch.randn(EXPERTS, HIDDEN, INTERMEDIATE))
        gate_up = self.gate_up_proj.detach()
        self.gate_proj = nn.Parameter(gate_up[:, :INTERMEDIATE, :].transpose(1, 2), requires_grad=False)
        self.up_proj = nn.Parameter(gate_up[:, INTERMEDIATE:, :].transpose(1, 2), requires_grad=False)
        self.down_proj_t = nn.Parameter(self.down_proj.detach().transpose(1, 2), requires_grad=False)


class _CopyDerivedExperts(nn.Module):
    """gpt_oss convention: derived projections are ``.detach().clone()`` *copies*, and the
    parent stays live because a second forward path still reads it."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(EXPERTS, HIDDEN, 2 * INTERMEDIATE))
        self.gate_proj = nn.Parameter(self.gate_up_proj[:, :, :INTERMEDIATE].detach().clone())
        self.up_proj = nn.Parameter(self.gate_up_proj[:, :, INTERMEDIATE:].detach().clone())


class _MoeBlock(nn.Module):
    """An expert stack plus a bare-parameter router plus an ordinary Linear, i.e. all three
    shapes the enumerator has to handle at once."""

    def __init__(self):
        super().__init__()
        self.experts = _ViewDerivedExperts()
        self.router_weight = nn.Parameter(torch.randn(EXPERTS, HIDDEN))
        self.shared = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)


def _widths(**overrides):
    """Per-tensor activation widths. Defaults are the widths each tensor really receives in
    ``QEffQwen3_5MoeSparseMoeBlock.forward``."""
    widths = {
        "experts.gate_proj": HIDDEN,
        "experts.up_proj": HIDDEN,
        "experts.down_proj_t": INTERMEDIATE,
        "router_weight": HIDDEN,
        "shared.weight": HIDDEN,
    }
    widths.update(overrides)
    return widths


_LIVE = ("experts.gate_proj", "experts.up_proj", "experts.down_proj_t", "router_weight", "shared.weight")


def test_enumeration_reaches_experts_and_router_that_nn_linear_walk_misses():
    """The gap that motivates parameter-centric enumeration: an ``isinstance(m, nn.Linear)``
    walk finds one tensor out of five, and neither of the two that matter most."""
    model = _MoeBlock()

    linear_weights = [f"{name}.weight" for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    assert linear_weights == ["shared.weight"]

    found = {c.fqn for c in enumerate_candidates(model, _widths(), live_fqns=_LIVE)}
    assert found == set(_LIVE)
    assert "router_weight" in found
    assert "experts.gate_proj" in found


def test_contract_dim_is_observed_not_assumed_across_both_orientations():
    """The same logical weight contracts on a different axis depending on wrapper
    convention, so a fixed-position rule is right for one and silently wrong for the other."""
    hf_style = torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN)  # HF: contracts last
    qeff_style = hf_style[:, :INTERMEDIATE, :].transpose(1, 2)  # QEff: contracts axis 1

    assert resolve_contract_dim(hf_style, HIDDEN, group_axis=0) == 2
    assert resolve_contract_dim(qeff_style, HIDDEN, group_axis=0) == 1


def test_sibling_expert_tensors_contract_over_different_widths():
    """``down_proj_t`` receives ``I``, not ``H``. Resolving every tensor in a block against a
    single ``hidden_size`` puts the wrong axis on this one whenever ``H != I``."""
    candidates = {c.fqn: c for c in enumerate_candidates(_MoeBlock(), _widths(), live_fqns=_LIVE)}

    assert candidates["experts.gate_proj"].contract_size == HIDDEN
    assert candidates["experts.down_proj_t"].contract_size == INTERMEDIATE
    assert candidates["experts.down_proj_t"].contract_dim == 1

    # What a hidden_size-keyed rule would have picked instead, on the same tensor.
    down_proj_t = candidates["experts.down_proj_t"].parameter
    assert resolve_contract_dim(down_proj_t, HIDDEN, group_axis=0) == 2


def test_ambiguous_contracted_axis_raises_rather_than_guessing():
    """With ``H == I`` two axes match the width. Picking either produces a confidently wrong
    ``s_L`` with no error, so shape-only resolution must refuse."""
    square = torch.randn(EXPERTS, HIDDEN, HIDDEN)
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_contract_dim(square, HIDDEN, group_axis=0)


def test_activation_width_that_belongs_to_no_axis_raises():
    """Guards against a mis-wired hook handing one tensor another tensor's width."""
    with pytest.raises(ValueError, match="no axis"):
        resolve_contract_dim(torch.randn(EXPERTS, HIDDEN, INTERMEDIATE), 999, group_axis=0)


def test_dead_aliases_are_dropped_by_liveness_not_by_storage():
    """Five named expert parameters collapse to the three the exported graph contains.

    Storage identity cannot do this job: the view convention aliases its parent (so a
    pointer-keyed rule would also have to pick a winner within the group), and the copy
    convention produces distinct storages for tensors that are still redundant, giving no
    signal at all. Only the exported graph knows which names it reads.
    """
    view_model = _ViewDerivedExperts()
    assert len(list(view_model.named_parameters())) == 5
    live = ("gate_proj", "up_proj", "down_proj_t")
    kept = enumerate_candidates(
        view_model,
        {"gate_proj": HIDDEN, "up_proj": HIDDEN, "down_proj_t": INTERMEDIATE},
        live_fqns=live,
    )
    assert tuple(c.fqn for c in kept) == live

    copy_model = _CopyDerivedExperts()
    storages = {p.untyped_storage().data_ptr() for _, p in copy_model.named_parameters()}
    assert len(storages) == 3, "copies do not alias, so storage cannot identify the dead one"
    kept = enumerate_candidates(
        copy_model,
        {"gate_proj": HIDDEN, "up_proj": HIDDEN},
        live_fqns=("gate_proj", "up_proj"),
    )
    assert tuple(c.fqn for c in kept) == ("gate_proj", "up_proj")


def test_sibling_views_over_one_storage_are_scored_as_distinct_tensors():
    """``gate_proj`` and ``up_proj`` have identical shape and dtype and share a storage pointer,
    so anything keyed on that pointer would collapse two different weights into one."""
    experts = _ViewDerivedExperts()
    gate, up = experts.gate_proj, experts.up_proj
    assert gate.shape == up.shape and gate.dtype == up.dtype
    assert gate.untyped_storage().data_ptr() == up.untyped_storage().data_ptr()
    assert not torch.equal(gate.contiguous(), up.contiguous())

    scored = enumerate_candidates(
        experts,
        {"gate_proj": HIDDEN, "up_proj": HIDDEN},
        live_fqns=("gate_proj", "up_proj"),
    )
    assert [c.fqn for c in scored] == ["gate_proj", "up_proj"]
    assert not torch.equal(scored[0].expert_slice(0), scored[1].expert_slice(0))


def test_expert_slice_normalizes_both_orientations_to_out_by_contract():
    """Scoring is defined on ``(out_features, in_features)``. Two wrappers storing the same
    logical weight differently must yield the same matrix here, or one of them gets a
    transposed Hessian and a meaningless score."""
    weight = torch.randn(EXPERTS, INTERMEDIATE, HIDDEN)  # contracts last
    transposed = weight.transpose(1, 2).contiguous()  # contracts axis 1

    as_stored = WeightCandidate("a", weight, contract_dim=2, group_axis=0)
    as_transposed = WeightCandidate("b", transposed, contract_dim=1, group_axis=0)

    for expert in range(EXPERTS):
        left, right = as_stored.expert_slice(expert), as_transposed.expert_slice(expert)
        assert left.shape == (INTERMEDIATE, HIDDEN)
        assert torch.equal(left, right)


def test_expert_slices_feed_one_shared_hessian():
    """A 3-D stack is ``E`` 2-D problems sharing one Hessian: every slice must present the
    same contracted width, which is what makes a single accumulator legitimate."""
    candidate = WeightCandidate(
        "experts.gate_proj",
        torch.randn(EXPERTS, HIDDEN, INTERMEDIATE),
        contract_dim=1,
        group_axis=0,
    )
    assert candidate.num_experts == EXPERTS
    assert candidate.contract_size == HIDDEN

    accumulator = _fit(FullHessian(HIDDEN), torch.randn(64, HIDDEN, generator=_generator()))
    mx = get_format("mxfp4_e2m1")
    for expert in range(candidate.num_experts):
        weight = candidate.expert_slice(expert)
        assert weight.shape[-1] == HIDDEN
        score = sensitivity(weight, quantize_blocks(weight, mx), accumulator)
        assert score >= 0.0


def test_two_dimensional_candidate_needs_no_expert_axis():
    """An ordinary Linear weight is the degenerate case and must not acquire a group axis."""
    candidate = WeightCandidate("shared.weight", torch.randn(INTERMEDIATE, HIDDEN), 1, None)
    assert candidate.num_experts == 1
    assert candidate.expert_slice(0).shape == (INTERMEDIATE, HIDDEN)
    with pytest.raises(IndexError):
        candidate.expert_slice(1)


def test_one_dimensional_parameters_are_not_candidates():
    """Biases and norm scales are not matmul weights; lattice rule 1 excludes them and
    enumeration must not offer them in the first place."""

    class WithBias(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=True)
            self.scale = nn.Parameter(torch.ones(HIDDEN))

    found = {c.fqn for c in enumerate_candidates(WithBias(), {"proj.weight": HIDDEN})}
    assert found == {"proj.weight"}


def test_enumeration_order_follows_named_parameters_not_the_liveness_list():
    """The manifest's ordering guarantee rests on this.

    The order is ``named_parameters()``'s, which for a root-level parameter beside a submodule
    is not the order ``live_fqns`` happens to be written in -- ``router_weight`` precedes
    ``experts.*``. Asserting against the model's own walk rather than a literal keeps the
    guarantee stated as what it is: deterministic, and inherited from PyTorch.
    """
    model = _MoeBlock()
    expected = [fqn for fqn, _ in model.named_parameters() if fqn in _LIVE]
    first = [c.fqn for c in enumerate_candidates(model, _widths(), live_fqns=_LIVE)]
    second = [c.fqn for c in enumerate_candidates(model, _widths(), live_fqns=_LIVE)]

    assert first == second == expected
    assert set(first) == set(_LIVE)
    assert first != list(_LIVE), "fixture no longer distinguishes walk order from list order"


def test_missing_activation_width_raises_rather_than_defaulting():
    """A tensor with no recorded width has no observed contracted axis. Defaulting here is
    exactly the silent-wrong-axis failure this module exists to prevent."""
    widths = _widths()
    del widths["experts.gate_proj"]
    with pytest.raises(ValueError, match="no recorded activation width"):
        enumerate_candidates(_MoeBlock(), widths, live_fqns=("experts.gate_proj",))


def test_live_fqns_naming_an_absent_parameter_raises():
    """Catches a stale binding list rather than silently enumerating fewer tensors."""
    with pytest.raises(ValueError, match="absent from the model"):
        enumerate_candidates(_MoeBlock(), _widths(), live_fqns=("experts.nonexistent",))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"contract_dim": 5, "group_axis": 0}, "out of range"),
        ({"contract_dim": 1, "group_axis": 1}, "cannot both be"),
        ({"contract_dim": 1, "group_axis": None}, "must name its expert axis"),
    ],
)
def test_malformed_candidates_are_rejected_at_construction(kwargs, match):
    """Axis bookkeeping is the one thing a wrong score cannot be distinguished from, so it
    is validated where the object is built, not where it is consumed."""
    with pytest.raises(ValueError, match=match):
        WeightCandidate("x", torch.randn(EXPERTS, HIDDEN, INTERMEDIATE), **kwargs)


@pytest.mark.parametrize("shape", [(HIDDEN,), (2, 2, 2, 2)])
def test_unscorable_ranks_are_rejected(shape):
    """Rank 1 is not a matmul weight; rank 4 has no precedent in the wrappers in scope and
    is refused rather than guessed at."""
    with pytest.raises(ValueError, match="not scorable"):
        WeightCandidate("x", torch.randn(*shape), contract_dim=0, group_axis=None)


# --------------------------------------------------------------------------------------
# ONNX binding: parameter FQN -> the graph value name node_precision_info must hold
# --------------------------------------------------------------------------------------


class _Attention(nn.Module):
    """Bias-free ``Linear`` (exports as ``MatMul``) and bias-carrying (exports as ``Gemm``)."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=True)

    def forward(self, x):
        hidden = self.o_proj(self.q_proj(x))
        # Attention-style matmul: both operands are activations, so there is no weight to demote.
        return hidden, hidden @ hidden.transpose(-1, -2)


class _ExpertStack(nn.Module):
    """A 3-D expert stack consumed by ``torch.bmm``, the layout the MoE wrappers produce."""

    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Parameter(torch.randn(EXPERTS, HIDDEN, INTERMEDIATE))

    def forward(self, hidden):
        return torch.bmm(hidden.unsqueeze(0).expand(EXPERTS, -1, -1), self.gate_proj)


class _Moe(nn.Module):
    """Bare-parameter router through ``F.linear``, plus an expert stack in its own submodule.

    That split is the QEff MoE convention (see ``_MoeBlock``): the router is a bare parameter on
    the block, the experts are a nested module. It also keeps each matmul weight under a distinct
    module path, which is what the path fallback needs to name a node unambiguously.
    """

    def __init__(self):
        super().__init__()
        self.router_weight = nn.Parameter(torch.randn(EXPERTS, HIDDEN))
        self.experts = _ExpertStack()

    def forward(self, hidden):
        logits = nn.functional.linear(hidden, self.router_weight)
        return logits.sum(-1) + self.experts(hidden).sum(0).sum(-1)


class _AllFourShapes(nn.Module):
    """Every weight shape that occurs in the target models, each under its own module path.

    ``q_proj`` (bias-free ``Linear``), ``o_proj`` (bias-carrying ``Linear`` -> ``Gemm``),
    ``router_weight`` (bare parameter through ``F.linear``) and ``experts`` (3-D ``bmm`` stack)
    are the four shapes the exporter names four different ways. The module nesting matters and is
    not decoration: the path fallback identifies a node by its owning module, so two matmul
    weights sharing one path are genuinely ambiguous -- which is what
    ``test_two_weights_under_one_module_path_are_reported_ambiguous`` pins down.
    """

    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = _Moe()

    def forward(self, x):
        hidden, attention = self.self_attn(x)
        return self.mlp(hidden) + attention.sum(-1)


def _export_graph(model, example):
    """Export to a ``ModelProto`` in memory, with no weight bytes read back."""
    buffer = io.BytesIO()
    torch.onnx.export(model, (example,), buffer, opset_version=17)
    return onnx.load_from_string(buffer.getvalue())


def _promote_weights_to_inputs(model, parameter_fqns):
    """Rewrite a graph the way weight-free export does: initializer -> same-named graph input.

    Mirrors ``promote_initializers_and_build_spec`` on the dynamo weight-free path, which deletes
    each weight initializer and appends a graph input carrying the identical torch FQN so the
    compiler can fetch the bytes from the checkpoint. Reproduced here rather than imported
    because that path requires a real checkpoint on disk; the graph rewrite is the only part
    binding has to survive.
    """
    promoted = copy.deepcopy(model)
    kept = []
    for initializer in promoted.graph.initializer:
        if initializer.name in parameter_fqns:
            promoted.graph.input.append(
                helper.make_tensor_value_info(initializer.name, initializer.data_type, list(initializer.dims))
            )
        else:
            kept.append(initializer)
    del promoted.graph.initializer[:]
    promoted.graph.initializer.extend(kept)
    return promoted


def test_every_exported_weight_shape_binds_to_its_node_output():
    """The four shapes are named four different ways by the exporter, and all four must bind.

    Asserted against ``node.output[0]`` read straight off the graph rather than against literal
    strings, because the point being defended is that the binder agrees with the graph -- not
    that a particular exporter version emits a particular name.
    """
    model = _AllFourShapes().eval()
    graph = _export_graph(model, torch.randn(EXPERTS, HIDDEN))
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}

    names = output_names(bind(graph, live_fqns(graph, parameters)))

    assert set(names) == set(parameters), "a weight shape the exporter renames went unbound"
    valid_outputs = {output for node in graph.graph.node for output in node.output}
    for fqn, value_name in names.items():
        assert value_name in valid_outputs, f"{fqn} bound to {value_name}, which is no node's output"


def test_binding_survives_weight_free_export_promotion():
    """Weight-free export deletes weight initializers and appends graph inputs of the same name.

    Under an initializer-only rule every weight operand then looks like an activation and the
    whole demotion list comes back empty -- the failure mode where the harness appears to work
    and changes nothing. The bindings must be identical to the ordinary-export ones, since the
    consuming nodes are untouched by promotion.
    """
    model = _AllFourShapes().eval()
    graph = _export_graph(model, torch.randn(EXPERTS, HIDDEN))
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}
    baseline = output_names(bind(graph, live_fqns(graph, parameters)))

    promoted = _promote_weights_to_inputs(graph, set(parameters))
    assert len(promoted.graph.input) > len(graph.graph.input), "fixture promoted nothing"

    assert output_names(bind(promoted, live_fqns(promoted, parameters))) == baseline


def test_an_activation_operand_is_never_bound_as_a_weight():
    """``Q @ K^T`` has no stored operand, so it has no weight to demote.

    Under weight-free export the weight set is widened to include graph inputs, and this is the
    case that widening must not swallow: an activation reaching a matmul as a formal input. The
    node is identified by module path rather than by re-deriving "is stored", because whether an
    operand is stored is precisely what differs between the two export modes under test.
    """
    model = _AllFourShapes().eval()
    graph = _export_graph(model, torch.randn(EXPERTS, HIDDEN))
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}

    # The only matmul directly on _Attention is `hidden @ hidden.transpose(-1, -2)`; every weight
    # matmul there sits one level deeper, under q_proj/o_proj.
    activation_only = {
        node.output[0]
        for node in graph.graph.node
        if node.op_type == "MatMul" and node.name.rsplit("/", 1)[0] == "/self_attn"
    }
    assert activation_only, "fixture no longer contains an activation-only matmul"

    for candidate_graph in (graph, _promote_weights_to_inputs(graph, set(parameters))):
        bound = set(output_names(bind(candidate_graph, live_fqns(candidate_graph, parameters))).values())
        assert not (bound & activation_only)


def test_parameters_with_no_matmul_are_not_reported_live():
    """An embedding feeds ``Gather`` and a rope cache feeds ``Slice``; neither has a matmul.

    ``node_precision_info`` names the output of a demoted matmul, so a 2-D parameter that never
    reaches one has no entry to emit. Reporting it live makes ``bind`` raise on a tensor the run
    was never able to act on.
    """

    class _NoMatmul(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(EXPERTS, HIDDEN)
            self.register_buffer("cos_cached", torch.randn(EXPERTS, HIDDEN))
            self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, ids):
            hidden = self.embed_tokens(ids) + self.cos_cached[:, :HIDDEN]
            return self.q_proj(hidden)

    model = _NoMatmul().eval()
    graph = _export_graph(model, torch.zeros(EXPERTS, dtype=torch.long))
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}
    assert "embed_tokens.weight" in parameters, "fixture no longer holds a matmul-free 2-D parameter"

    live = live_fqns(graph, parameters)

    assert "embed_tokens.weight" not in live
    assert "q_proj.weight" in live
    bind(graph, live)  # must not raise


def test_nodes_inside_a_function_body_are_reachable():
    """Subfunction export puts decoder-layer nodes in ``model.functions``, not ``graph.node``.

    That is the default going forward, and a binder walking only the main graph returns an empty
    list for exactly the layers a sensitivity run is about.
    """
    model = _AllFourShapes().eval()
    graph = _export_graph(model, torch.randn(EXPERTS, HIDDEN))
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}
    baseline = output_names(bind(graph, live_fqns(graph, parameters)))

    # Move every matmul-family node out of the main graph into a function body, which is the
    # structural difference subfunction export makes.
    relocated = copy.deepcopy(graph)
    moved = [node for node in relocated.graph.node if node.op_type in MATMUL_OPS]
    assert moved, "fixture no longer contains matmul nodes to relocate"
    kept = [node for node in relocated.graph.node if node.op_type not in MATMUL_OPS]
    del relocated.graph.node[:]
    relocated.graph.node.extend(kept)
    function = relocated.functions.add()
    function.name = "decoder_layer"
    function.node.extend(moved)

    assert output_names(bind(relocated, live_fqns(relocated, parameters))) == baseline


def test_an_unbindable_fqn_raises_rather_than_shortening_the_list():
    """A silently dropped FQN emits a YAML demoting fewer nodes than the analysis called for."""
    model = _AllFourShapes().eval()
    graph = _export_graph(model, torch.randn(EXPERTS, HIDDEN))

    with pytest.raises(ValueError, match="could not bind"):
        bind(graph, ["nowhere.in.the.graph.weight"])


def test_two_weights_under_one_module_path_are_reported_ambiguous():
    """When the initializer name is gone, the path fallback identifies a node by owning module.

    Two matmul weights held directly on the same module are then indistinguishable, and the
    binder says so instead of picking one. Guessing here would write a correct-looking YAML that
    demotes the wrong node -- undetectable downstream, since both names are valid graph values.
    """

    class _TwoBareWeightsOnOneModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Parameter(torch.randn(EXPERTS, HIDDEN))
            self.second = nn.Parameter(torch.randn(EXPERTS, HIDDEN))

        def forward(self, hidden):
            return nn.functional.linear(hidden, self.first) + nn.functional.linear(hidden, self.second)

    model = _TwoBareWeightsOnOneModule().eval()
    graph = _export_graph(model, torch.randn(EXPERTS, HIDDEN))
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}

    with pytest.raises(ValueError, match="matched more than one node"):
        bind(graph, live_fqns(graph, parameters))


# --------------------------------------------------------------------------------------
# Reconstruction gate: noise-normalized error, and why an absolute tau does not transfer
# --------------------------------------------------------------------------------------
#
# The property under test: a block-scaled format has an almost fixed *absolute* relative
# error on unstructured data, so the informative number is how far below that floor a
# tensor falls (``noise_ratio``), not the absolute error itself. Measured on the published
# zai-org/GLM-5.2-FP8 checkpoint, the ratio separates the authors' own excluded tensors
# from the converted ones under one threshold in two different numerics where the absolute
# error does not (see QEfficient.quantization.reconstruction for the full figures); these
# tests pin the mechanism on synthetic tensors so the property does not require a download.

MXFP6 = get_format("mxfp6_e2m3")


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


def test_fp8_block2d_reference_respects_the_tile_height():
    """A block2d FP8 reference shorter than one scale tile would be padded and scored from a
    partial tile, which biases the floor low. The reference must therefore never cap below
    the tile height even when the general row cap is smaller."""
    spec = FP8Spec(FP8Granularity.BLOCK2D, block_shape=(128, 128))
    weight = torch.randn(200, 256, generator=_generator())
    report = reconstruction_report(weight, spec)
    assert 0.9 <= report.noise_ratio <= 1.1


def test_all_zero_weight_raises_rather_than_reporting_a_perfect_score():
    """0/0 must not read as 'reconstructs perfectly' -- the same rule ``relative_error``
    already followed, extended to the ratio built on top of it."""
    with pytest.raises(ValueError, match="all zeros"):
        reconstruction_report(torch.zeros(8, 32), MXFP6)


# --------------------------------------------------------------------------------------
# Precision policy: turning reconstruction evidence into a demote/convert verdict
# --------------------------------------------------------------------------------------


def _report(relative_error=0.01, noise_ratio=0.5, worst_block_error=0.01, **overrides):
    """A synthetic report so ``decide``'s gate ordering is tested in isolation from the
    quantizers -- each test moves exactly one field away from a passing baseline."""
    fields = dict(
        relative_error=relative_error,
        noise_ratio=noise_ratio,
        worst_block_error=worst_block_error,
        p999_block_error=worst_block_error,
        collapsed_fraction=0.0,
        max_abs_error=relative_error,
        num_elements=1024,
    )
    fields.update(overrides)
    return ReconstructionReport(**fields)


def _policy(**thresholds):
    return PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16, **thresholds)


def test_decide_converts_when_every_gate_passes():
    decision = decide("layer.weight", _policy(), report=_report())
    assert decision.keep_in_fallback is False
    assert decision.reason == "reconstructs"
    assert decision.noise_ratio == _report().noise_ratio


def test_decide_demotes_on_noise_ratio_alone_even_with_a_tiny_absolute_error():
    """This is the case the normalization exists for: an absolute error far under the
    default tau, but no better than noise for its shape, must still be demoted."""
    report = _report(relative_error=0.001, noise_ratio=0.99)
    decision = decide("router.weight", _policy(noise_ratio_tau=0.96), report=report)
    assert decision.keep_in_fallback is True
    assert decision.reason == "incompressible"


def test_decide_converts_on_a_favourable_ratio_even_near_the_absolute_tau():
    """The converse of the case above: a tensor whose absolute error sits close to (but
    under) tau is still converted if it is well below the noise floor for its shape --
    the ratio does the discriminating, the absolute bound is only a sanity cap."""
    report = _report(relative_error=0.04, noise_ratio=0.7)
    decision = decide("layer.weight", _policy(reconstruction_tau=0.05, noise_ratio_tau=0.96), report=report)
    assert decision.keep_in_fallback is False
    assert decision.reason == "reconstructs"


def test_absolute_bound_is_checked_before_the_noise_ratio():
    """A format that is too coarse for the *whole model* -- every tensor over the absolute
    tau -- must report ``reconstruction_error``, not ``incompressible``, even when the ratio
    also fails. This is the MXFP4-on-GLM case: the ratio ordering there is not just weak but
    inverted, so attributing the demotion to the ratio would misdescribe why it happened."""
    report = _report(relative_error=0.2, noise_ratio=1.5)
    decision = decide("layer.weight", _policy(reconstruction_tau=0.05, noise_ratio_tau=0.96), report=report)
    assert decision.keep_in_fallback is True
    assert decision.reason == "reconstruction_error"


def test_worst_block_gate_still_applies_after_the_ratio_and_absolute_gates_pass():
    """Block collapse can hide behind a good aggregate and a good ratio alike, so the
    worst-block gate must still catch it as the third and final check."""
    report = _report(relative_error=0.01, noise_ratio=0.5, worst_block_error=0.9)
    decision = decide("layer.weight", _policy(worst_block_tau=0.15), report=report)
    assert decision.keep_in_fallback is True
    assert decision.reason == "worst_block_error"


def test_outlier_veto_takes_priority_over_every_reconstruction_gate():
    """Calibration evidence about activations is checked before any weight-only gate,
    including the new ratio -- a weight statistic provably cannot see an activation outlier."""
    stats = OutlierStats(ratio=50.0, max_abs=10.0, argmax_channel=0, num_samples=32)
    decision = decide("layer.weight", _policy(), report=_report(), outlier_stats=stats)
    assert decision.keep_in_fallback is True
    assert decision.reason == "outlier_veto"


def test_unmeasurable_tensor_is_demoted_without_consulting_any_gate():
    decision = decide("layer.weight", _policy(), report=None)
    assert decision.keep_in_fallback is True
    assert decision.reason == "unmeasurable"
    assert decision.noise_ratio is None


def test_precision_policy_rejects_a_non_positive_noise_ratio_tau():
    with pytest.raises(ValueError, match="noise_ratio_tau"):
        _policy(noise_ratio_tau=0.0)


def test_precision_policy_defaults_match_the_module_constants():
    policy = _policy()
    assert policy.noise_ratio_tau == DEFAULT_NOISE_RATIO_TAU
    assert policy.reconstruction_tau == DEFAULT_RECONSTRUCTION_TAU
    assert policy.hessian_budget_bytes == DEFAULT_HESSIAN_BUDGET_BYTES


# --------------------------------------------------------------------------------------
# The request surface: qaic_config["simulate_numerics"] -> a validated policy
# --------------------------------------------------------------------------------------
#
# This dict is the whole user-facing API, and it is parsed eagerly at from_pretrained time
# precisely so that a mistake in it surfaces while the user is still looking at that call.
# Every case below is therefore about *refusing* rather than about defaulting: a threshold
# the user believed they had set but which was silently dropped is the one failure mode
# that produces a plausible-looking exclusion list nobody can account for.


def _simulate_config(**overrides):
    config = {"precision": "mxfp6_e2m3", "fallback": "float16"}
    config.update(overrides)
    return SimulateNumericsConfig.from_qaic_config(config)


def test_config_resolves_precision_and_fallback_names():
    config = _simulate_config()
    assert config.policy.precision_label == "mxfp6_e2m3"
    assert config.policy.fallback is Fallback.FLOAT16
    assert config.policy.npi_key == "FP16NodeInstanceNames"


def test_config_rejects_an_unknown_key_and_lists_the_available_ones():
    """A misspelled threshold must not be silently ignored.

    ``noise_ratio_tao`` for ``noise_ratio_tau`` would otherwise leave the default threshold
    in place while the user believed they had moved it -- and the run would still emit a
    complete, confident, wrong exclusion list. The message names the available keys because
    that is what makes the typo self-correcting.
    """
    with pytest.raises(ValueError, match="Unknown simulate_numerics key"):
        _simulate_config(noise_ratio_tao=0.9)


@pytest.mark.parametrize("missing", ["precision", "fallback"])
def test_config_requires_both_precision_and_fallback(missing):
    """Neither half has a defensible default: the precision is what the user is testing, and
    the fallback is a property of the part they are running on."""
    config = {"precision": "mxfp6_e2m3", "fallback": "float16"}
    del config[missing]
    with pytest.raises(ValueError, match=f"requires '{missing}'"):
        SimulateNumericsConfig.from_qaic_config(config)


@pytest.mark.parametrize("config", [["mxfp6_e2m3"], "mxfp6_e2m3", None, 6])
def test_config_rejects_a_non_dict(config):
    with pytest.raises(ValueError, match="must be a dict"):
        SimulateNumericsConfig.from_qaic_config(config)


def test_config_rejects_an_unknown_precision_name():
    with pytest.raises(KeyError, match="Unknown precision"):
        _simulate_config(precision="mxfp6")


def test_config_rejects_an_unknown_fallback_name():
    with pytest.raises(ValueError, match="Unknown fallback"):
        _simulate_config(fallback="float8")


def test_config_forwards_thresholds_to_the_policy_and_defaults_the_rest():
    """The keys that are accepted have to actually reach the policy, or the validation above
    would be guarding a value that never gets used."""
    config = _simulate_config(noise_ratio_tau=0.5, worst_block_tau=0.3)
    assert config.policy.noise_ratio_tau == 0.5
    assert config.policy.worst_block_tau == 0.3
    assert config.policy.reconstruction_tau == DEFAULT_RECONSTRUCTION_TAU


def test_config_requires_a_block_shape_for_block2d_fp8():
    """An FP8 block2d scale tile has no default: it has to match the checkpoint's own
    ``weight_block_size``, and guessing it would misreport the error."""
    with pytest.raises(ValueError, match="fp8_block_shape"):
        _simulate_config(precision="fp8_e4m3_block2d")

    config = _simulate_config(precision="fp8_e4m3_block2d", fp8_block_shape=(128, 128))
    assert config.policy.precision.block_shape == (128, 128)


def test_config_is_hashable_so_it_can_be_carried_on_a_frozen_model_attribute():
    """``calibration_prompts`` is normalized to a tuple rather than kept as the caller's
    list for exactly this reason; a list would make the frozen dataclass unhashable."""
    assert hash(_simulate_config(calibration_prompts=["one", "two"])) == hash(
        _simulate_config(calibration_prompts=["one", "two"])
    )


def test_calibration_prompts_absent_leaves_the_run_weight_only():
    config = _simulate_config()
    assert config.calibration_prompts is None
    assert config.calibration_seq_len == DEFAULT_CALIBRATION_SEQ_LEN


def test_calibration_prompts_accept_a_list_of_strings():
    assert _simulate_config(calibration_prompts=["alpha", "beta"]).calibration_prompts == ("alpha", "beta")


def test_calibration_prompts_read_a_newline_separated_file(tmp_path):
    """A prompts file is the form a real calibration set arrives in. Blank lines are dropped
    and surrounding whitespace stripped, so a trailing newline does not become an empty
    prompt that contributes an all-padding forward pass to the Hessian."""
    path = tmp_path / "prompts.txt"
    path.write_text("  alpha  \n\nbeta\n")
    assert _simulate_config(calibration_prompts=str(path)).calibration_prompts == ("alpha", "beta")


def test_calibration_prompts_file_of_only_blank_lines_raises(tmp_path):
    """Silently scoring weight-only here would report a calibrated run that never calibrated."""
    path = tmp_path / "prompts.txt"
    path.write_text("\n  \n\n")
    with pytest.raises(ValueError, match="no non-empty lines"):
        _simulate_config(calibration_prompts=str(path))


def test_calibration_prompts_path_that_does_not_exist_raises(tmp_path):
    with pytest.raises(ValueError, match="neither a readable file nor a list"):
        _simulate_config(calibration_prompts=str(tmp_path / "absent.txt"))


def test_empty_calibration_prompts_list_raises_rather_than_meaning_no_calibration():
    """``[]`` and omitting the key are different requests, and the ambiguous one is refused:
    omitting it asks for a weight-only run, while ``[]`` asks for a calibrated run with no
    data, which cannot be honoured."""
    with pytest.raises(ValueError, match="omit the key"):
        _simulate_config(calibration_prompts=[])


@pytest.mark.parametrize("prompts", [42, {"a": "b"}, ["fine", 7]])
def test_calibration_prompts_of_the_wrong_type_raise(prompts):
    with pytest.raises(ValueError, match="must be a list of strings or a path"):
        _simulate_config(calibration_prompts=prompts)


# --------------------------------------------------------------------------------------
# simulate(): a live torch model plus an exported graph -> the two artifacts
# --------------------------------------------------------------------------------------
#
# The tests above and in the sections before them each pin one primitive. These pin the
# composition, against a real ``torch.onnx.export`` graph rather than a hand-built one,
# because the ordering constraint the entry point exists to enforce -- candidates come from
# the live model, the contracted axis and the node names come from the graph -- is only
# testable end to end. The fixture carries one deliberately noise-like weight and one
# deliberately compressible one so the emitted YAML has to *discriminate*: a run that
# demotes everything and a run that demotes nothing both look like success from the outside.

SIMULATE_WIDTH = 128


class _MixedCompressibility(nn.Module):
    """Three weights the run must reach three different verdicts about.

    ``noisy`` is iid gaussian, so a block-scaled format finds no structure and the round trip
    lands at the noise floor -- demote. ``smooth`` carries the low-dynamic-range ramp
    ``test_smooth_weight_has_noise_ratio_well_below_one`` pins, and it is bias-carrying so the
    exporter emits ``Gemm`` with ``transB=1`` -- convert, over the *other* contracted axis.
    ``experts`` is a 3-D ``bmm`` stack, gaussian, and demoted whole.
    """

    def __init__(self):
        super().__init__()
        self.noisy = nn.Linear(SIMULATE_WIDTH, SIMULATE_WIDTH, bias=False)
        self.smooth = nn.Linear(SIMULATE_WIDTH, SIMULATE_WIDTH, bias=True)
        self.experts = nn.Parameter(torch.randn(EXPERTS, SIMULATE_WIDTH, SIMULATE_WIDTH, generator=_generator(1)))
        with torch.no_grad():
            self.noisy.weight.copy_(torch.randn(SIMULATE_WIDTH, SIMULATE_WIDTH, generator=_generator(0)))
            self.smooth.weight.copy_(
                torch.ones(SIMULATE_WIDTH, SIMULATE_WIDTH) * torch.linspace(1.0, 2.0, SIMULATE_WIDTH)
            )

    def forward(self, x):
        hidden = self.smooth(self.noisy(x))
        return torch.bmm(hidden.unsqueeze(0).expand(EXPERTS, -1, -1), self.experts).sum(0)


class _Unrelated(nn.Module):
    """A model whose graph shares no parameter name with ``_MixedCompressibility``."""

    def __init__(self):
        super().__init__()
        self.unrelated = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x):
        return self.unrelated(x)


def _export_to_file(model, example, path):
    """Export to disk, because ``simulate`` takes a path -- it loads the graph with
    ``load_external_data=False``, which only means anything for a file."""
    torch.onnx.export(model, (example,), str(path), opset_version=17)
    return path


@pytest.fixture
def simulate_fixture(tmp_path):
    """A live model and its exported graph, the two inputs ``simulate`` composes."""
    model = _MixedCompressibility().eval()
    path = _export_to_file(model, torch.randn(EXPERTS, SIMULATE_WIDTH), tmp_path / "mixed.onnx")
    return model, path


def _verdicts(manifest_path):
    """``{fqn: (keep_in_fallback, reason)}`` read back out of the manifest."""
    payload = json.loads(Path(manifest_path).read_text())
    return {tensor["fqn"]: (tensor["keep_in_fallback"], tensor["reason"]) for tensor in payload["tensors"]}


def _npi_names(npi_path, policy):
    return yaml.safe_load(Path(npi_path).read_text())[policy.npi_key]


def test_simulate_demotes_the_noise_like_tensors_and_converts_the_compressible_one(simulate_fixture):
    """The end-to-end property the whole harness exists for.

    Both gaussian tensors are indistinguishable from noise for their shape and must be kept in
    the fallback; the smooth one has structure the format captures and must be converted. A
    run that cannot tell these three apart is not measuring anything, however well-formed its
    output file is.
    """
    model, onnx_path = simulate_fixture
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    npi_path, manifest_path = simulate(model, onnx_path, SimulateNumericsConfig(policy=policy))

    assert _verdicts(manifest_path) == {
        "experts": (True, "incompressible"),
        "noisy.weight": (True, "incompressible"),
        "smooth.weight": (False, "reconstructs"),
    }
    assert len(_npi_names(npi_path, policy)) == 2


def test_simulate_names_nodes_the_graph_actually_contains(simulate_fixture):
    """The YAML is only useful if the compiler can resolve every name in it.

    Asserted against node outputs read off the graph rather than against literal strings, so
    the test defends the agreement between file and graph rather than one exporter's naming.
    """
    model, onnx_path = simulate_fixture
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    npi_path, _ = simulate(model, onnx_path, SimulateNumericsConfig(policy=policy))

    graph = onnx.load(str(onnx_path), load_external_data=False)
    valid_outputs = {output for node in graph.graph.node for output in node.output}
    names = _npi_names(npi_path, policy)
    assert names, "nothing was demoted, so this test would pass vacuously"
    assert set(names) <= valid_outputs


def test_simulate_binds_the_converted_tensor_too_so_a_reviewer_can_see_what_was_kept(simulate_fixture):
    """The manifest records every candidate, not only the demoted ones -- the converted
    tensors are the half of the decision a reviewer most needs to check."""
    model, onnx_path = simulate_fixture
    _, manifest_path = simulate(model, onnx_path, _simulate_config())

    payload = json.loads(Path(manifest_path).read_text())
    assert payload["summary"]["candidates"] == 3
    assert payload["summary"]["demoted"] == 2
    assert all(tensor["node"] is not None for tensor in payload["tensors"])


def test_simulate_artifacts_land_beside_the_graph_by_default(simulate_fixture):
    model, onnx_path = simulate_fixture
    npi_path, manifest_path = simulate(model, onnx_path, _simulate_config())

    assert Path(npi_path) == onnx_path.parent / "mixed_simulate_numerics_npi.yaml"
    assert Path(manifest_path) == onnx_path.parent / "mixed_simulate_numerics_manifest.json"


def test_simulate_honours_an_explicit_output_dir(simulate_fixture, tmp_path):
    model, onnx_path = simulate_fixture
    elsewhere = tmp_path / "artifacts"
    elsewhere.mkdir()

    npi_path, manifest_path = simulate(model, onnx_path, _simulate_config(), output_dir=elsewhere)

    assert Path(npi_path).parent == elsewhere
    assert Path(manifest_path).parent == elsewhere


def test_simulate_is_byte_reproducible(simulate_fixture, tmp_path):
    """Step 4's exit criterion. Two runs on one model and one graph must produce identical
    bytes, or the manifest cannot be diffed -- and a diff is the only way to see what moved
    when a threshold or a numerics table changes. The gaussian noise reference is seeded and
    the tensor order follows ``named_parameters()`` for this reason.
    """
    model, onnx_path = simulate_fixture
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    npi_a, manifest_a = simulate(model, onnx_path, _simulate_config(), output_dir=first)
    npi_b, manifest_b = simulate(model, onnx_path, _simulate_config(), output_dir=second)

    assert Path(npi_a).read_bytes() == Path(npi_b).read_bytes()
    assert Path(manifest_a).read_bytes() == Path(manifest_b).read_bytes()


def test_simulate_records_activation_evidence_when_a_calibration_stream_is_given(simulate_fixture, tmp_path):
    """Calibration is the refinement, not the prerequisite: the same run with a stream must
    additionally report the outlier ratio and a measured Hessian score per tensor, which are
    the two things the weight-only path leaves as ``None``."""
    model, onnx_path = simulate_fixture
    batches = [{"x": torch.randn(8, SIMULATE_WIDTH, generator=_generator(seed))} for seed in range(3)]
    weight_only_dir = tmp_path / "weight_only"
    calibrated_dir = tmp_path / "calibrated"
    weight_only_dir.mkdir()
    calibrated_dir.mkdir()

    _, weight_only = simulate(model, onnx_path, _simulate_config(), output_dir=weight_only_dir)
    baseline = json.loads(Path(weight_only).read_text())["tensors"]
    assert all(tensor["outlier_ratio"] is None and tensor["sensitivity"] is None for tensor in baseline)

    _, calibrated = simulate(model, onnx_path, _simulate_config(), batches=batches, output_dir=calibrated_dir)
    observed = {tensor["fqn"]: tensor for tensor in json.loads(Path(calibrated).read_text())["tensors"]}
    # The 3-D stack is consumed by a bare `torch.bmm`, which has no owning module to hook, so
    # only the two Linear weights are expected to carry activation evidence.
    for fqn in ("noisy.weight", "smooth.weight"):
        assert observed[fqn]["outlier_ratio"] is not None, f"{fqn} was scored without activation evidence"
        assert observed[fqn]["sensitivity"] is not None
        assert observed[fqn]["hessian"] in {"full", "blockdiag", "diag"}


def test_simulate_refuses_a_graph_that_does_not_correspond_to_the_model(tmp_path):
    """Scoring against someone else's graph would bind decisions to node names from a
    different model. Reported as a mismatch rather than as an empty exclusion list, because
    an empty list is a legitimate outcome and would hide this."""
    model = _MixedCompressibility().eval()
    other = _export_to_file(_Unrelated().eval(), torch.randn(EXPERTS, HIDDEN), tmp_path / "other.onnx")

    with pytest.raises(ValueError, match="does not correspond to this model"):
        simulate(model, other, _simulate_config())


def test_simulate_refuses_offloaded_weights_before_computing_any_norm(tmp_path):
    """The failure mode this guard replaces is a stack trace from inside a norm computation on
    a meta tensor. Exercised the way it actually happens: export first with live weights, then
    offload, then score against the graph that export produced."""
    model = _MixedCompressibility().eval()
    onnx_path = _export_to_file(model, torch.randn(EXPERTS, SIMULATE_WIDTH), tmp_path / "mixed.onnx")
    with torch.no_grad():
        for parameter in model.parameters():
            torch.utils.swap_tensors(
                parameter, nn.Parameter(torch.empty(parameter.shape, dtype=parameter.dtype, device="meta"))
            )

    with pytest.raises(ValueError, match="on the meta device"):
        simulate(model, onnx_path, _simulate_config())


def test_simulate_refuses_to_write_a_file_when_nothing_could_be_scored(simulate_fixture, monkeypatch):
    """A guard on a case the binder should never produce, kept because the alternative is a
    syntactically valid YAML that demotes nothing -- indistinguishable from "this model is
    fine at this precision". Reproduced by emptying the binding, which is the only way the
    candidate list can come back empty once liveness has already found parameters.
    """
    model, onnx_path = simulate_fixture
    # The module has to be reached through sys.modules: QEfficient.quantization.__init__
    # re-exports the `simulate` function, which shadows the same-named submodule attribute.
    monkeypatch.setattr(sys.modules["QEfficient.quantization.simulate"], "bind", lambda graph, live: {})

    with pytest.raises(ValueError, match="nothing to decide about"):
        simulate(model, onnx_path, _simulate_config())


def test_candidates_take_their_contracted_axis_from_the_graph_not_from_the_shape(simulate_fixture):
    """Every weight in the fixture is square, so no shape-based rule can resolve its axis.

    ``MatMul`` contracts the right operand's second-to-last axis and ``Gemm`` with
    ``transB=1`` its last, and the two must come out differently here -- that difference is
    the whole reason binding runs before candidate construction. The 3-D stack additionally
    has to name axis 0 as its expert axis, which is the layout ``torch.bmm`` requires.
    """
    model, onnx_path = simulate_fixture
    graph = onnx.load(str(onnx_path), load_external_data=False)
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}

    bindings = bind(graph, live_fqns(graph, parameters))
    candidates = {candidate.fqn: candidate for candidate in _candidates_from_bindings(parameters, bindings)}

    assert bindings["noisy.weight"].op_type == "MatMul"
    assert candidates["noisy.weight"].contract_dim == 0
    assert candidates["noisy.weight"].group_axis is None

    assert bindings["smooth.weight"].transposed, "fixture no longer exports a transB=1 Gemm"
    assert candidates["smooth.weight"].contract_dim == 1

    assert candidates["experts"].contract_dim == 1
    assert candidates["experts"].group_axis == 0


def test_candidates_skip_a_parameter_the_graph_never_bound(simulate_fixture):
    """``named_parameters()`` over-reports -- derived projections are registered beside the
    checkpoint tensors they replace. An unbound name is dropped rather than scored, since a
    decision about it could not be written to an NPI file anyway."""
    model, onnx_path = simulate_fixture
    graph = onnx.load(str(onnx_path), load_external_data=False)
    parameters = {fqn: p for fqn, p in model.named_parameters() if p.ndim in (2, 3)}
    bindings = bind(graph, live_fqns(graph, parameters))
    del bindings["noisy.weight"]

    fqns = {candidate.fqn for candidate in _candidates_from_bindings(parameters, bindings)}
    assert "noisy.weight" not in fqns
    assert fqns == set(bindings)


# --------------------------------------------------------------------------------------
# The two artifacts: the compiler's YAML and the reviewer's JSON
# --------------------------------------------------------------------------------------
#
# The YAML is the only part the compiler reads, so its shape is a contract with a tool this
# repository does not own: one key chosen by the fallback, holding node output names, in a
# stable order. The JSON exists because the YAML is unreviewable on its own, so what is
# tested here is that every field a reviewer would need to *disagree* with a verdict
# survives the round trip to disk.


def _decision(fqn, keep_in_fallback, reason="incompressible", **overrides):
    fields = dict(
        fqn=fqn,
        keep_in_fallback=keep_in_fallback,
        reason=reason,
        relative_error=0.028,
        noise_ratio=0.99,
        worst_block_error=0.04,
        collapsed_fraction=0.0,
    )
    fields.update(overrides)
    return Decision(**fields)


def test_npi_lists_only_demoted_nodes_under_the_key_the_fallback_selects(tmp_path):
    decisions = [_decision("a.weight", True), _decision("b.weight", False, reason="reconstructs")]
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    path = write_npi(tmp_path / "npi.yaml", decisions, {"a.weight": "node_a", "b.weight": "node_b"}, policy)

    assert yaml.safe_load(Path(path).read_text()) == {"FP16NodeInstanceNames": ["node_a"]}


def test_npi_deduplicates_two_tensors_that_share_one_node():
    """A fused projection puts several parameters behind one graph node. Listing the node
    twice is what ``generate_npi_file`` already avoids, and the compiler has no use for the
    repeat."""
    decisions = [_decision("gate.weight", True), _decision("up.weight", True), _decision("down.weight", True)]
    binding = {"gate.weight": "fused", "up.weight": "fused", "down.weight": "down_node"}

    names = demoted_node_names(decisions, binding)

    assert names == ["fused", "down_node"]


def test_npi_order_follows_the_decision_order(tmp_path):
    """Decisions follow ``named_parameters()``, so pinning the order here is what makes the
    reproducibility test above assert something stronger than "the same set"."""
    decisions = [_decision(f"layer{index}.weight", True) for index in range(4)]
    binding = {decision.fqn: f"node{index}" for index, decision in enumerate(decisions)}
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    path = write_npi(tmp_path / "npi.yaml", decisions, binding, policy)

    assert yaml.safe_load(Path(path).read_text())["FP16NodeInstanceNames"] == ["node0", "node1", "node2", "node3"]


def test_npi_raises_when_a_demoted_tensor_has_no_node_to_name(tmp_path):
    """Dropping it would emit a file that demotes fewer nodes than the analysis called for --
    a silently weakened exclusion list, which is worse than a failed compile."""
    decisions = [_decision("bound.weight", True), _decision("orphan.weight", True)]
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    with pytest.raises(KeyError, match="orphan.weight"):
        write_npi(tmp_path / "npi.yaml", decisions, {"bound.weight": "node_a"}, policy)


def test_npi_ignores_a_missing_binding_for_a_converted_tensor(tmp_path):
    """Only the demoted half of the list has to be nameable; a converted tensor contributes
    no entry, so an absent binding for it is not an error."""
    decisions = [_decision("bound.weight", True), _decision("free.weight", False, reason="reconstructs")]
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    path = write_npi(tmp_path / "npi.yaml", decisions, {"bound.weight": "node_a"}, policy)

    assert yaml.safe_load(Path(path).read_text())["FP16NodeInstanceNames"] == ["node_a"]


def test_npi_writes_an_empty_list_and_warns_rather_than_raising(tmp_path, caplog):
    """ "Nothing needs demoting" is a legitimate verdict, and it is also exactly what a
    mis-scoped run looks like. So the file is written, and the ambiguity is pushed into the
    log rather than resolved by guessing."""
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    with caplog.at_level("WARNING", logger="QEfficient.quantization.manifest"):
        path = write_npi(
            tmp_path / "npi.yaml", [_decision("a.weight", False, reason="reconstructs")], {"a.weight": "node_a"}, policy
        )

    assert yaml.safe_load(Path(path).read_text()) == {"FP16NodeInstanceNames": []}
    assert "No tensors were demoted" in caplog.text


def test_npi_warns_when_the_key_is_one_no_checked_in_file_uses(tmp_path, caplog):
    """``BF16NodeInstanceNames`` is derived from the requested fallback and appears in none of
    the nine checked-in NPI files, so it is unproven against the compiler. It is still
    emitted -- refusing would block a legitimate bfloat16 part -- but a rejected compile has
    to be diagnosable from the log rather than mysterious."""
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.BFLOAT16)
    assert policy.npi_key_is_proven is False

    with caplog.at_level("WARNING", logger="QEfficient.quantization.manifest"):
        path = write_npi(tmp_path / "npi.yaml", [_decision("a.weight", True)], {"a.weight": "node_a"}, policy)

    assert yaml.safe_load(Path(path).read_text()) == {"BF16NodeInstanceNames": ["node_a"]}
    assert "unproven against the compiler" in caplog.text


def test_manifest_records_the_evidence_behind_every_verdict(tmp_path):
    """The manifest's reason for existing: a bare list of node names cannot be argued with.
    Every field a reviewer would use to disagree has to survive to disk, for the converted
    tensors as well as the demoted ones.
    """
    decisions = [
        _decision("a.weight", True, outlier_ratio=44.0, sensitivity=0.02, hessian_label="full"),
        _decision("b.weight", False, reason="reconstructs", noise_ratio=0.71),
    ]
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16, noise_ratio_tau=0.9)

    path = write_manifest(tmp_path / "manifest.json", decisions, {"a.weight": "node_a", "b.weight": "node_b"}, policy)
    payload = json.loads(Path(path).read_text())

    assert payload["policy"] == {
        "precision": "mxfp6_e2m3",
        "fallback": "float16",
        "noise_ratio_tau": 0.9,
        "reconstruction_tau": DEFAULT_RECONSTRUCTION_TAU,
        "worst_block_tau": policy.worst_block_tau,
        "outlier_veto_ratio": DEFAULT_OUTLIER_VETO_RATIO,
        "npi_key": "FP16NodeInstanceNames",
        "npi_key_is_proven": True,
    }
    assert payload["numerics"] == {"lut_digest": lut_digest(), "quantization_scope": "weight_only"}
    assert payload["summary"] == {
        "candidates": 2,
        "demoted": 1,
        "demoted_nodes": 1,
        "reasons": {"incompressible": 1, "reconstructs": 1},
    }
    assert [tensor["fqn"] for tensor in payload["tensors"]] == ["a.weight", "b.weight"]
    assert payload["tensors"][0] == {
        "fqn": "a.weight",
        "node": "node_a",
        "keep_in_fallback": True,
        "reason": "incompressible",
        "relative_error": 0.028,
        "noise_ratio": 0.99,
        "worst_block_error": 0.04,
        "collapsed_fraction": 0.0,
        "outlier_ratio": 44.0,
        "sensitivity": 0.02,
        "hessian": "full",
    }


def test_manifest_pins_the_numerics_the_verdicts_were_reached_under(tmp_path):
    """``lut_digest`` is recorded so two runs under different quantizer tables are not
    compared by mistake, and ``quantization_scope`` because weight-only is the assumption the
    entire error model rests on -- it does not hold on two-sided-quantization hardware."""
    path = write_manifest(
        tmp_path / "manifest.json",
        [_decision("a.weight", True)],
        {"a.weight": "node_a"},
        PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16),
    )

    numerics = json.loads(Path(path).read_text())["numerics"]
    assert numerics["lut_digest"] == lut_digest()
    assert numerics["quantization_scope"] == "weight_only"


def test_manifest_summary_agrees_with_the_npi_file_it_documents(tmp_path):
    """The sidecar is worthless if it can disagree with the file it is documenting: two
    tensors behind one node are two demotions but one entry, and both numbers are reported."""
    decisions = [_decision("a.weight", True), _decision("b.weight", True), _decision("c.weight", False, "reconstructs")]
    binding = {"a.weight": "shared", "b.weight": "shared", "c.weight": "node_c"}
    policy = PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)

    npi_path = write_npi(tmp_path / "npi.yaml", decisions, binding, policy)
    manifest_path = write_manifest(tmp_path / "manifest.json", decisions, binding, policy)

    summary = json.loads(Path(manifest_path).read_text())["summary"]
    assert summary["demoted"] == 2
    assert summary["demoted_nodes"] == 1
    assert len(yaml.safe_load(Path(npi_path).read_text())["FP16NodeInstanceNames"]) == summary["demoted_nodes"]


def test_manifest_reports_an_unmeasurable_tensor_as_null_evidence_not_as_zero_error(tmp_path):
    """An all-zero weight is demoted with no statistics at all. Serializing those as ``0.0``
    would read as "reconstructs perfectly" to anyone reading the manifest, which is the
    opposite of what happened."""
    decisions = [
        Decision(fqn="dead.weight", keep_in_fallback=True, reason="unmeasurable"),
    ]
    path = write_manifest(
        tmp_path / "manifest.json",
        decisions,
        {"dead.weight": "node_a"},
        PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16),
    )

    tensor = json.loads(Path(path).read_text())["tensors"][0]
    assert tensor["reason"] == "unmeasurable"
    assert tensor["relative_error"] is None
    assert tensor["noise_ratio"] is None


# --------------------------------------------------------------------------------------
# The exclusion list
# --------------------------------------------------------------------------------------
#
# Every target tensor is compressed by the loader, so this list only decides which of them
# weight_spec.json reads back from the original shard. That makes it a byte cost and nothing
# else, which is why selection is a budget rather than a threshold. What is tested here is
# what a wrong list would come from: which tensors get scored at all, that the ranking puts
# the unscorable and the worst-reconstructing first, that the budget is never exceeded, and
# that resolution against the two weight maps cannot silently drop an exclusion.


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


def _exclusion_policy():
    return PrecisionPolicy.build("mxfp6_e2m3", Fallback.FLOAT16)


def _noise(rows=64, cols=96, seed=0):
    """A tensor with no structure the format can exploit, so it scores near 1.0."""
    return torch.randn(rows, cols, generator=_generator(seed)).to(torch.bfloat16)


def _grid(rows=64, cols=96):
    """Values E2M3 represents exactly, so the round trip is lossless and the ratio is 0."""
    return torch.full((rows, cols), 1.5, dtype=torch.bfloat16)


def _built(tensors, budget=1.0, floor=0.0, policy=None):
    builder = ExclusionListBuilder(policy or _exclusion_policy(), byte_budget=budget, min_noise_ratio=floor)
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


def test_only_float_matmul_weights_are_scored(tmp_path):
    """The loader pushes its whole stream through, so filtering happens here. A norm scale or a
    bias is rank 1 and no converter targets it; an already-quantized tensor stores codes rather
    than values, and a round trip against codes measures the wrong thing -- measured, FP8 storage
    scores 0.95 where the same weights in bfloat16 score 1.00, for no reason related to
    sensitivity."""
    builder = ExclusionListBuilder(_exclusion_policy())

    assert builder.observe("layers.0.q_proj.weight", _noise()) is not None
    assert builder.observe("layers.0.input_layernorm.weight", torch.ones(64, dtype=torch.bfloat16)) is None
    assert builder.observe("layers.0.experts.gate_up_proj", torch.randn(4, 8, 32).to(torch.bfloat16)) is not None
    assert builder.observe("layers.0.q_proj.weight_packed", torch.zeros(64, 96, dtype=torch.int32)) is None

    assert [score.name for score in builder.scores] == ["layers.0.q_proj.weight", "layers.0.experts.gate_up_proj"]


def test_an_unscorable_tensor_is_excluded_first_rather_than_read_as_a_perfect_round_trip(tmp_path):
    """An all-zero weight makes every relative statistic 0/0. Reporting 0.0 would rank it as the
    most compressible tensor in the model on no evidence, so it is unmeasurable and goes first."""
    builder, exclusion = _built({"zero": torch.zeros(64, 96, dtype=torch.bfloat16), "noise": _noise()}, budget=0.5)

    assert [score.noise_ratio for score in builder.scores if score.name == "zero"] == [None]
    assert exclusion.exclude == {"zero"}


def test_the_worst_reconstructing_tensor_is_the_one_a_single_slot_buys(tmp_path):
    """Ranking is the only thing this metric supplies, so a budget that fits exactly one of three
    equal-sized tensors must spend it on the worst-scoring one."""
    tensors = {f"w{index}": _noise(seed=index) for index in range(3)}

    builder, exclusion = _built(tensors, budget=1 / 3)

    worst = max(builder.scores, key=lambda score: score.noise_ratio)
    assert exclusion.exclude == {worst.name}


def test_the_budget_is_never_exceeded_and_is_reported_against_what_was_observed(tmp_path):
    tensors = {f"w{index}": _noise(seed=index) for index in range(8)}

    _, exclusion = _built(tensors, budget=0.25)

    assert exclusion.observed == 8
    assert exclusion.excluded_bytes <= 0.25 * exclusion.observed_bytes
    assert exclusion.excluded_fraction <= 0.25


def test_a_tensor_too_large_for_the_remaining_budget_still_leaves_it_to_smaller_ones(tmp_path):
    """Ending selection at the first tensor that does not fit would strand most of the budget
    behind one wide projection, so an oversized tensor is skipped and the ranking continues."""
    tensors = {"wide": _noise(rows=256, seed=1), "narrow": _noise(rows=16, seed=2)}

    _, exclusion = _built(tensors, budget=0.2)

    assert exclusion.exclude == {"narrow"}


def test_a_tensor_the_format_reconstructs_exactly_is_never_excluded(tmp_path):
    """The floor is what stops a healthy model from spending its budget anyway: with room for
    everything, a tensor the format captures exactly still converts."""
    _, exclusion = _built({"grid": _grid(), "noise": _noise()}, budget=1.0, floor=0.5)

    assert "grid" not in exclusion.exclude
    assert exclusion.exclude == {"noise"}


def test_a_budget_of_zero_excludes_nothing(tmp_path):
    _, exclusion = _built({"noise": _noise()}, budget=0.0)

    assert exclusion.exclude == frozenset()
    assert exclusion.excluded_bytes == 0


@pytest.mark.parametrize("byte_budget", [-0.1, 1.5])
def test_a_budget_outside_the_unit_interval_raises(byte_budget):
    with pytest.raises(ValueError, match="fraction of observed weight bytes"):
        ExclusionListBuilder(_exclusion_policy(), byte_budget=byte_budget)


def test_a_negative_floor_raises():
    with pytest.raises(ValueError, match="min_noise_ratio must be non-negative"):
        ExclusionListBuilder(_exclusion_policy(), min_noise_ratio=-1.0)


def test_the_list_pins_the_encoder_that_produced_it(tmp_path):
    """A list is only valid for the converter that wrote the shards: a different shared-exponent
    rule reconstructs differently, so the scores stop describing what is on disk. The phase-1
    spec's rule is one binade off OCP's, which is exactly this failure."""
    _, exclusion = _built({"noise": _noise()})

    payload = json.loads(Path(exclusion.save(tmp_path / "sub" / "mx_exclusion_list.json")).read_text())

    assert payload["numerics"]["lut_digest"] == lut_digest()
    assert payload["numerics"]["scale_convention"] == "ocp_mx_v1.0"
    assert payload["numerics"]["precision"] == "mxfp6_e2m3"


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
    so."""
    exclusion = ExclusionList(frozenset({"stale"}), "mxfp6_e2m3", "float16", lut_digest(), 0.03, 1.0, 1, 0, 1)

    with caplog.at_level("WARNING"):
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
        _exclusion_policy(),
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


def test_a_partial_trailing_block_scores_as_if_the_padding_were_not_there():
    """``K % 32 != 0`` is normal (Kimi's MLA projections are 1536 wide against a 32-element
    block). The pad is an artifact of the layout, so scoring it would credit the format with
    reconstructing zeros perfectly and understate the error."""
    partial = torch.randn(8, 40, generator=_generator(3))
    padded = torch.cat([partial, torch.zeros(8, 24)], dim=1)
    spec = get_format("mxfp6_e2m3")

    assert reconstruction_report(partial, spec).relative_error == pytest.approx(
        reconstruction_report(padded, spec).relative_error, rel=1e-6
    )


def test_chunked_scoring_agrees_with_a_single_pass():
    """Peak memory is bounded by scoring a slice of rows at a time, which is only safe because MX
    blocks run along the last axis. A row split therefore cannot move any statistic."""
    weight = torch.randn(512, 128, generator=_generator(4))
    spec = get_format("mxfp6_e2m3")

    whole = reconstruction_report(weight, spec, chunk_elements=weight.numel())
    chunked = reconstruction_report(weight, spec, chunk_elements=512)

    for field in ("relative_error", "noise_ratio", "worst_block_error", "collapsed_fraction", "max_abs_error"):
        assert getattr(chunked, field) == pytest.approx(getattr(whole, field), rel=1e-9, abs=1e-12)
