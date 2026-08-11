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

All tests run on CPU in seconds with no model downloads.
"""

import copy
import io

import onnx
import pytest
import torch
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
from QEfficient.quantization.formats import get_format, quantize_blocks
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
from QEfficient.quantization.outlier import (
    DEFAULT_OUTLIER_VETO_RATIO,
    OutlierAccumulator,
    OutlierStats,
    outlier_ratio,
)
from QEfficient.quantization.policy import (
    DEFAULT_HESSIAN_BUDGET_BYTES,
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
