# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Conformance tests for the OCP-MX format simulation.

Every sensitivity number the mixed-precision harness produces is a function of
the quantization error simulated in ``QEfficient/quantization/formats.py``. A
defect there does not crash anything -- it produces a confidently wrong
"don't convert" list. These tests are the gate that prevents that.

Coverage:
  - generated value ladders match the OCP element formats (E2M1 stated literally)
  - FP8 rows are *bit-exact* against torch.float8_e4m3fn / _e5m2, anchoring the
    shared rounding and subnormal machinery against an independent implementation
  - round-to-nearest-even tie behaviour
  - saturation at max_normal (MX element formats have no Inf)
  - E8M0 shared-exponent selection, including exact powers of two and the
    all-zero block (which must not be divided by an epsilon)
  - block-scaling invariants: the block max lands in the element format's top binade
    and may saturate there, bounded by binade fill (matching ``saturate_normals=True``
    in the OCP reference implementation, ``microsoft/microxcaling``)
  - reconstruction error is ordered by *mantissa* bits, not element width -- the
    property behind the AI200 recipe naming ``mxfp6_e2m3``
  - block independence, partial trailing blocks, dtype/shape preservation
  - lut_digest is stable across calls and distinguishes the formats

All tests run on CPU with no model downloads.
"""

import hashlib

import pytest
import torch

from QEfficient.quantization.formats import (
    E8M0_EXP_MAX,
    E8M0_EXP_MIN,
    FORMATS,
    get_format,
    lut_digest,
    quantize_blocks,
    quantize_elements,
    shared_exponent,
)

ALL_FORMATS = sorted(FORMATS)


def test_registry_exposes_expected_formats():
    assert ALL_FORMATS == [
        "mxfp4_e2m1",
        "mxfp6_e2m3",
        "mxfp6_e3m2",
        "mxfp8_e4m3",
        "mxfp8_e5m2",
    ]


def test_get_format_rejects_unknown_name():
    # A typo in a recipe must fail loudly, not silently pick a default precision.
    with pytest.raises(KeyError, match="Unknown quantization format"):
        get_format("mxfp5_e2m2")


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_element_bit_width_matches_name(name):
    fmt = get_format(name)
    declared = int(name.split("_")[0].removeprefix("mxfp"))
    assert fmt.elem_bits == declared


def test_mxfp4_value_set_is_the_ocp_e2m1_set():
    """E2M1 is small enough to assert literally -- the one row checkable by eye."""
    fmt = get_format("mxfp4_e2m1")
    expected = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    probe = torch.linspace(-6.0, 6.0, 4001)
    produced = torch.unique(quantize_elements(probe, fmt).abs())
    assert torch.equal(produced, expected)


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_quantize_elements_is_idempotent(name):
    """Re-quantizing a representable value must not move it."""
    fmt = get_format(name)
    probe = torch.linspace(-fmt.max_normal, fmt.max_normal, 5000)
    once = quantize_elements(probe, fmt)
    assert torch.equal(quantize_elements(once, fmt), once)


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_quantize_elements_saturates_at_max_normal(name):
    """MX element formats carry no Inf, so out-of-range magnitudes clamp."""
    fmt = get_format(name)
    huge = torch.tensor([fmt.max_normal * 4, -fmt.max_normal * 4, float("inf"), float("-inf")])
    out = quantize_elements(huge, fmt)
    assert torch.equal(out, torch.tensor([fmt.max_normal, -fmt.max_normal, fmt.max_normal, -fmt.max_normal]))


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_quantize_elements_never_exceeds_input_magnitude_class(name):
    """Rounding must land on a neighbour, never overshoot by more than a step."""
    fmt = get_format(name)
    probe = torch.linspace(0.0, fmt.max_normal, 20001)
    out = quantize_elements(probe, fmt)
    # Largest gap in the ladder bounds the worst-case absolute error at half a step.
    ladder = torch.unique(quantize_elements(probe, fmt))
    max_step = (ladder[1:] - ladder[:-1]).max()
    assert (out - probe).abs().max() <= max_step / 2 + 1e-6


def test_round_to_nearest_even_on_exact_midpoints():
    """Ties break to the even encoding, matching AMD-Quark's ``half_even``.

    In E2M1 the ladder is [0, .5, 1, 1.5, 2, 3, 4, 6] with encodings 0..7.
    0.25 is midway between encodings 0 (0.0) and 1 (0.5) -> even wins -> 0.0.
    0.75 is midway between encodings 1 (0.5) and 2 (1.0) -> even wins -> 1.0.
    2.5  is midway between encodings 4 (2.0) and 5 (3.0) -> even wins -> 2.0.
    5.0  is midway between encodings 6 (4.0) and 7 (6.0) -> even wins -> 4.0.
    """
    fmt = get_format("mxfp4_e2m1")
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert torch.equal(quantize_elements(midpoints, fmt), expected)
    # Sign must not change the tie decision.
    assert torch.equal(quantize_elements(-midpoints, fmt), -expected)


@pytest.mark.parametrize(
    "name,torch_dtype",
    [("mxfp8_e4m3", torch.float8_e4m3fn), ("mxfp8_e5m2", torch.float8_e5m2)],
)
def test_fp8_rows_are_bit_exact_against_torch(name, torch_dtype):
    """The independent anchor for the shared rounding/subnormal machinery.

    torch's FP8 casts are bit-exact reference implementations. FP4/FP6 have no
    torch equivalent, so they inherit confidence from this path being correct.
    """
    fmt = get_format(name)
    generator = torch.Generator().manual_seed(0)
    # Span normals, subnormals and the saturation boundary.
    probe = torch.cat(
        [
            torch.randn(20000, generator=generator) * 8.0,
            torch.linspace(-fmt.max_normal, fmt.max_normal, 20000),
            torch.linspace(-fmt.min_subnormal * 4, fmt.min_subnormal * 4, 20000),
        ]
    )
    probe = probe.clamp(-fmt.max_normal, fmt.max_normal)

    ours = quantize_elements(probe, fmt)
    reference = probe.to(torch_dtype).to(torch.float32)
    mismatches = (ours != reference) & ~(ours.isnan() & reference.isnan())
    assert not mismatches.any(), (
        f"{name}: {int(mismatches.sum())} of {probe.numel()} elements diverge from torch; "
        f"first at {probe[mismatches][:4].tolist()} -> ours {ours[mismatches][:4].tolist()} "
        f"vs torch {reference[mismatches][:4].tolist()}"
    )


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_shared_exponent_maps_block_max_into_top_binade(name):
    """The defining property of MX scaling: the shared exponent consumes all of
    the block's dynamic range, leaving the max in the element format's top binade.

    ``shared_exp = floor(log2(absmax)) - emax`` puts the scaled max in
    ``[2**emax, 2**(emax+1))``. Note this is *not* the same as landing at or below
    ``max_normal`` -- every MX element format has ``max_normal < 2**(emax+1)``, so the
    block max can and does saturate. See
    :func:`test_block_max_saturation_is_bounded_by_binade_fill`.
    """
    fmt = get_format(name)
    absmax = torch.tensor([1e-3, 0.5, 1.0, 3.7, 100.0, 5e4])
    scaled = absmax / torch.exp2(shared_exponent(absmax, fmt))
    lower, upper = 2.0**fmt.emax, 2.0 ** (fmt.emax + 1)
    assert (scaled >= lower - 1e-6).all(), "wasted headroom: max fell below the top binade"
    assert (scaled < upper + 1e-6).all(), "overshoot: max landed above the top binade"


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_block_max_saturation_is_bounded_by_binade_fill(name):
    """A block's largest element may clip, and the error is bounded by binade fill.

    The shared exponent lands the max in ``[2**emax, 2**(emax+1))`` but the element
    format tops out at ``max_normal``, which fills only ``max_normal / 2**(emax+1)`` of
    that binade. Magnitudes in the gap clamp to ``max_normal`` -- this matches the OCP
    reference implementation (``microsoft/microxcaling``), whose ``_quantize_mx`` calls
    element quantization with ``saturate_normals=True``. It is spec behaviour, not a bug:
    do not "fix" it by shrinking the shared exponent, which would waste a whole binade.
    """
    fmt = get_format(name)
    fill = fmt.max_normal / 2.0 ** (fmt.emax + 1)
    # Worst case: a block whose max sits just under the top of the binade, so it is
    # clipped by the full width of the gap above max_normal.
    worst = torch.full((1, fmt.block_size), 2.0 ** (fmt.emax + 1) - 2.0**-8)
    out = quantize_blocks(worst, fmt)
    rel_error = ((worst - out).abs() / worst).max().item()
    assert rel_error <= (1.0 - fill) + 1e-6, f"{name}: clipping exceeded the binade gap"
    # And it is genuinely bounded away from catastrophic: at most a quarter, at MXFP4.
    assert rel_error <= 0.25 + 1e-6


def test_shared_exponent_is_exact_at_powers_of_two():
    """log2-then-floor is off by one at exact powers of two; frexp is not."""
    fmt = get_format("mxfp4_e2m1")  # emax = 2, since max_normal = 6.0
    powers = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    expected = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
    assert torch.equal(shared_exponent(powers, fmt), expected)


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_all_zero_block_quantizes_to_exact_zero(name):
    """No epsilon floor: an epsilon biases every zero block, which can move a
    borderline sensitivity score above or below tau."""
    fmt = get_format(name)
    assert shared_exponent(torch.zeros(4), fmt).eq(0).all()
    zeros = torch.zeros(2, fmt.block_size)
    out = quantize_blocks(zeros, fmt)
    assert torch.equal(out, zeros)
    assert not out.isnan().any()


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_shared_exponent_saturates_to_e8m0_range(name):
    fmt = get_format(name)
    extremes = torch.tensor([1e-300, 1e300], dtype=torch.float32)
    # float32 cannot hold 1e300, so probe the representable extremes instead.
    extremes = torch.tensor([torch.finfo(torch.float32).tiny, torch.finfo(torch.float32).max])
    exponent = shared_exponent(extremes, fmt)
    assert (exponent >= E8M0_EXP_MIN).all()
    assert (exponent <= E8M0_EXP_MAX).all()


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_quantize_blocks_scales_each_block_independently(name):
    """A large value in one block must not degrade a neighbouring block."""
    fmt = get_format(name)
    quiet = torch.full((fmt.block_size,), 0.01)
    loud = torch.full((fmt.block_size,), 1000.0)
    combined = torch.cat([quiet, loud]).unsqueeze(0)

    out = quantize_blocks(combined, fmt)
    quiet_alone = quantize_blocks(quiet.unsqueeze(0), fmt)
    assert torch.equal(out[:, : fmt.block_size], quiet_alone)
    # And the quiet block survives: per-tensor scaling would flush it to zero.
    assert out[:, : fmt.block_size].abs().sum() > 0


@pytest.mark.parametrize("name", ALL_FORMATS)
def test_quantize_blocks_handles_partial_trailing_block(name):
    """Padding must not participate in the trailing block's scale."""
    fmt = get_format(name)
    tail = fmt.block_size + 5
    x = torch.full((1, tail), 3.0)
    out = quantize_blocks(x, fmt)
    assert out.shape == x.shape
    assert (out[0, fmt.block_size :] == out[0, 0]).all()


@pytest.mark.parametrize("name", ALL_FORMATS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_quantize_blocks_preserves_shape_and_dtype(name, dtype):
    fmt = get_format(name)
    x = torch.randn(3, 5, fmt.block_size * 2, dtype=dtype)
    out = quantize_blocks(x, fmt)
    assert out.shape == x.shape
    assert out.dtype == dtype


def test_quantize_blocks_rejects_scalar():
    with pytest.raises(ValueError, match="at least a 1-D tensor"):
        quantize_blocks(torch.tensor(1.0), get_format("mxfp4_e2m1"))


def _rel_error(name, weight):
    fmt = get_format(name)
    return ((quantize_blocks(weight, fmt) - weight).norm() / weight.norm()).item()


def _reference_weight():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(64, 512, generator=generator)


def test_reconstruction_error_is_ordered_by_mantissa_bits():
    """Under MX block scaling, mantissa width -- not element width -- sets the error.

    The shared E8M0 scale already supplies dynamic range, so the element exponent field
    is nearly dead weight. Grouping the five formats by ``mant_bits`` gives a strict
    ordering *between* groups, which is the property the harness actually relies on when
    it argues a narrower format has headroom.
    """
    weight = _reference_weight()
    by_mantissa = {}
    for name in ALL_FORMATS:
        by_mantissa.setdefault(get_format(name).mant_bits, []).append(_rel_error(name, weight))

    assert sorted(by_mantissa) == [1, 2, 3], "expected mantissa widths 1, 2 and 3 in the registry"
    # Worst error in a wider-mantissa group must beat the best in a narrower one.
    for narrow, wide in zip(sorted(by_mantissa), sorted(by_mantissa)[1:]):
        assert max(by_mantissa[wide]) < min(by_mantissa[narrow]), (
            f"mant={wide} did not strictly beat mant={narrow}: {by_mantissa[wide]} vs {by_mantissa[narrow]}"
        )


def test_exponent_bits_are_nearly_free_under_block_scaling():
    """``mxfp6_e3m2`` and ``mxfp8_e5m2``: same mantissa, same binade fill, 2 bits apart.

    Their reconstruction errors agree to ~5 significant figures. This is *why* the
    harness can consider 6-bit at all -- the two extra exponent bits buy essentially
    nothing once a per-32-block shared exponent is doing the range work.
    """
    weight = _reference_weight()
    err_fp6 = _rel_error("mxfp6_e3m2", weight)
    err_fp8 = _rel_error("mxfp8_e5m2", weight)
    assert abs(err_fp6 - err_fp8) / err_fp8 < 0.01


def test_mxfp6_e2m3_matches_or_beats_mxfp8_e4m3():
    """The AI200 headroom claim, and the reason the recipe names ``mxfp6_e2m3``.

    Both carry 3 mantissa bits, but E2M3 fills 0.9375 of its top binade against E4M3's
    0.875, so it saturates a block's largest element about half as often (~9% vs ~17% of
    blocks on normal weights). Six bits therefore matches or beats eight here -- measured
    0.0283 vs 0.0294 -- and the same ordering holds on Laplace and heavy-tailed inputs.
    """
    weight = _reference_weight()
    assert _rel_error("mxfp6_e2m3", weight) <= _rel_error("mxfp8_e4m3", weight)


def test_mxfp4_is_the_worst_row():
    """Whatever else moves, 4-bit must remain the format with the most to prove."""
    weight = _reference_weight()
    err4 = _rel_error("mxfp4_e2m1", weight)
    assert all(_rel_error(name, weight) < err4 for name in ALL_FORMATS if name != "mxfp4_e2m1")


def test_e2m3_beats_e3m2_on_normal_weights():
    """Both FP6 variants are 6-bit; more mantissa wins on well-scaled weights.

    This is why the AI200 recipe names ``mxfp6_e2m3`` rather than ``e3m2``.
    """
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(64, 512, generator=generator)
    err_e2m3 = (quantize_blocks(weight, get_format("mxfp6_e2m3")) - weight).norm()
    err_e3m2 = (quantize_blocks(weight, get_format("mxfp6_e3m2")) - weight).norm()
    assert err_e2m3 < err_e3m2


def test_lut_digest_is_stable_and_format_sensitive():
    """The digest goes into every manifest. If it moves, past sensitivity numbers
    are not comparable, so it must be reproducible within a build."""
    assert lut_digest() == lut_digest()
    assert len(lut_digest()) == 64

    # Digest must actually depend on the ladders, not just the names.
    from QEfficient.quantization import formats as formats_module

    hasher = hashlib.sha256()
    for name in sorted(formats_module._LADDERS):
        hasher.update(name.encode())
        hasher.update(formats_module._LADDERS[name].numpy().tobytes())
    assert hasher.hexdigest() == lut_digest()
