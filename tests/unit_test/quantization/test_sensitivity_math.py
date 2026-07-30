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

All tests run on CPU in seconds with no model downloads.
"""

import pytest
import torch

from QEfficient.quantization.formats import get_format, quantize_blocks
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
    outlier_ratio,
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
