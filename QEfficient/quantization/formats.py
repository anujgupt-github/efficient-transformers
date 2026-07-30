# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""OCP Microscaling (MX) low-precision format registry and simulation.

Every sensitivity number the harness reports is a function of the quantization
error it simulates here, so a defect in this module silently invalidates the
whole analysis. The module is therefore written to be checkable rather than
merely correct:

* Each format's complete finite value set is *generated* from its
  (exponent bits, mantissa bits) pair and then asserted against the declared
  ``max_normal`` / ``min_subnormal`` / value count, so the table and the
  arithmetic cross-check each other.
* :func:`lut_digest` fingerprints the generated tables. The digest goes into
  every manifest: if it changes, previously emitted sensitivity numbers are no
  longer comparable.
* The FP8 rows are bit-exactly reproducible with ``torch.float8_e4m3fn`` and
  ``torch.float8_e5m2``, which anchors the shared block-scaling and rounding
  machinery against an independent implementation. The FP4/FP6 rows have no
  torch equivalent and inherit confidence from that anchored path.

Reference: OCP Microscaling Formats (MX) Specification v1.0. The block-scaling path
(shared exponent selection, saturating element quantization) follows the spec's companion
reference implementation, ``microsoft/microxcaling``. Rounding is round-to-nearest-even,
matching the ``round_method: "half_even"`` that AMD-Quark uses for its published OCP MXFP4
checkpoints (see the ``amd/Qwen3.5-397B-A17B-MoE-MXFP4`` model card).

One consequence of spec-faithful block scaling is worth stating up front, because it is
counter-intuitive and it drives format selection: the shared exponent lands a block's
largest magnitude in the element format's *top binade*, but every MX element format has
``max_normal < 2 ** (emax + 1)``, so that largest element saturates whenever it falls in
the gap. Reconstruction error is therefore governed by mantissa width and top-binade fill
rather than by total element width -- MXFP6 E2M3 (3 mantissa bits, fill 0.9375) matches or
beats MXFP8 E4M3 (3 mantissa bits, fill 0.875) on block-scaled weights.
"""

import hashlib
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

# E8M0 shared-exponent scale. The biased field spans 0..254; 255 is reserved for
# NaN by the MX spec, so the representable unbiased exponent range is symmetric.
E8M0_EXP_MIN = -127
E8M0_EXP_MAX = 127


@dataclass(frozen=True)
class MXFormat:
    """A block-scaled low-precision format.

    Attributes:
        name: Registry key, also the value written to manifests.
        exp_bits: Element exponent field width.
        mant_bits: Element mantissa field width.
        block_size: Elements sharing one E8M0 scale.
        max_normal: Largest finite magnitude. Asserted against the generated set.
        min_subnormal: Smallest non-zero magnitude. Asserted against the set.
        num_magnitudes: Count of distinct non-negative magnitudes, zero included.
            Asserted against the generated set. Fewer than ``2 ** (elem_bits - 1)``
            for formats that reserve encodings for NaN/Inf.
    """

    name: str
    exp_bits: int
    mant_bits: int
    block_size: int
    max_normal: float
    min_subnormal: float
    num_magnitudes: int

    @property
    def elem_bits(self) -> int:
        return 1 + self.exp_bits + self.mant_bits

    @property
    def bias(self) -> int:
        return (1 << (self.exp_bits - 1)) - 1

    @property
    def emax(self) -> int:
        """Unbiased exponent of ``max_normal``, i.e. the element-format headroom.

        The MX shared exponent is chosen so a block's largest magnitude lands in the
        element format's top binade, so this is the offset applied in
        :func:`shared_exponent`. The generated values match ``_get_format_params`` in the
        OCP reference implementation (``microsoft/microxcaling``): e4m3=8, e5m2=15,
        e3m2=4, e2m3=2, e2m1=2.
        """
        return int(torch.tensor(self.max_normal).log2().floor().item())


def _generate_values(fmt: MXFormat) -> torch.Tensor:
    """Enumerate a format's distinct finite magnitudes, ascending, including zero.

    Codes whose value exceeds ``max_normal`` are the ones the format reserves for
    NaN/Inf (E4M3 reserves one, E5M2 reserves a whole exponent, FP4/FP6 reserve
    none), so filtering on magnitude handles all rows uniformly instead of
    encoding per-format NaN semantics.
    """
    scale = float(1 << fmt.mant_bits)
    values = [0.0]
    for exp_field in range(1 << fmt.exp_bits):
        for mant_field in range(1 << fmt.mant_bits):
            if exp_field == 0:
                if mant_field == 0:
                    continue  # zero, already present
                value = (mant_field / scale) * 2.0 ** (1 - fmt.bias)
            else:
                value = (1.0 + mant_field / scale) * 2.0 ** (exp_field - fmt.bias)
            if value <= fmt.max_normal:
                values.append(value)
    return torch.tensor(sorted(values), dtype=torch.float64)


_FORMAT_TABLE: Tuple[MXFormat, ...] = (
    # name            exp  mant  block  max_normal  min_subnormal  num_magnitudes
    MXFormat("mxfp8_e4m3", 4, 3, 32, 448.0, 2.0**-9, 127),
    MXFormat("mxfp8_e5m2", 5, 2, 32, 57344.0, 2.0**-16, 124),
    MXFormat("mxfp6_e2m3", 2, 3, 32, 7.5, 0.125, 32),
    MXFormat("mxfp6_e3m2", 3, 2, 32, 28.0, 0.0625, 32),
    MXFormat("mxfp4_e2m1", 2, 1, 32, 6.0, 0.5, 8),
)

FORMATS: Dict[str, MXFormat] = {fmt.name: fmt for fmt in _FORMAT_TABLE}

# Magnitude ladders, generated once. Index into a ladder is the element's integer
# encoding for that magnitude, which is what round-to-nearest-*even* breaks ties
# on, so parity of the index is the tie-break signal.
_LADDERS: Dict[str, torch.Tensor] = {}

for _fmt in _FORMAT_TABLE:
    _ladder = _generate_values(_fmt)
    # Self-check: the declared table and the generated arithmetic must agree.
    # A mismatch means one of the two is wrong, and there is no safe default.
    assert _ladder.numel() == _fmt.num_magnitudes, (
        f"{_fmt.name}: generated {_ladder.numel()} magnitudes, table declares {_fmt.num_magnitudes}"
    )
    assert _ladder[-1].item() == _fmt.max_normal, (
        f"{_fmt.name}: generated max {_ladder[-1].item()}, table declares {_fmt.max_normal}"
    )
    assert _ladder[1].item() == _fmt.min_subnormal, (
        f"{_fmt.name}: generated min subnormal {_ladder[1].item()}, table declares {_fmt.min_subnormal}"
    )
    _LADDERS[_fmt.name] = _ladder

# MXFP4 E2M1 is the most externally scrutinised row (it is what AMD and NVIDIA
# ship), and its value set is small enough to state literally. Pinning it here
# makes the generator reviewable by eye rather than only by digest.
_MXFP4_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
assert tuple(_LADDERS["mxfp4_e2m1"].tolist()) == _MXFP4_E2M1_MAGNITUDES, (
    "mxfp4_e2m1 ladder diverged from the OCP E2M1 value set"
)


def get_format(name: str) -> MXFormat:
    """Look up a format by registry name.

    Raises:
        KeyError: with the available names, so a typo in a recipe or on the CLI
            fails immediately rather than falling back to a default precision.
    """
    try:
        return FORMATS[name]
    except KeyError:
        raise KeyError(f"Unknown quantization format {name!r}. Available: {sorted(FORMATS)}") from None


def lut_digest() -> str:
    """Fingerprint every format's value set.

    Recorded in each manifest. Two manifests with different digests were produced
    by different numerics and their sensitivity values are not comparable.
    """
    hasher = hashlib.sha256()
    for name in sorted(_LADDERS):
        hasher.update(name.encode())
        hasher.update(_LADDERS[name].numpy().tobytes())
    return hasher.hexdigest()


def quantize_elements(x: torch.Tensor, fmt: MXFormat) -> torch.Tensor:
    """Round ``x`` to the nearest value representable in ``fmt``'s element format.

    Operates in the element domain: ``x`` is assumed already divided by its
    block's shared scale. Ties round to the even encoding. Magnitudes above
    ``max_normal`` saturate, because MX element formats carry no Inf.

    Args:
        x: Any shape. Computed in float32 regardless of input dtype.
        fmt: Target element format.

    Returns:
        Tensor of the same shape and dtype as ``x``, holding representable values.
    """
    ladder = _LADDERS[fmt.name].to(device=x.device, dtype=torch.float32)
    work = x.to(torch.float32)
    sign = torch.sign(work)
    magnitude = work.abs().clamp_(max=fmt.max_normal)

    # lo/hi bracket the magnitude in the ladder. searchsorted gives the leftmost
    # index whose value is >= magnitude.
    hi = torch.searchsorted(ladder, magnitude.contiguous()).clamp_(max=ladder.numel() - 1)
    lo = (hi - 1).clamp_(min=0)
    dist_lo = magnitude - ladder[lo]
    dist_hi = ladder[hi] - magnitude

    # Ties (dist_lo == dist_hi) go to the even encoding; ladder index *is* the
    # encoding for a magnitude, so pick whichever of lo/hi is even.
    take_hi = (dist_hi < dist_lo) | ((dist_hi == dist_lo) & (hi % 2 == 0))
    chosen = torch.where(take_hi, hi, lo)
    return (sign * ladder[chosen]).to(x.dtype)


def shared_exponent(block_absmax: torch.Tensor, fmt: MXFormat) -> torch.Tensor:
    """Per-block E8M0 shared exponent for the given block maxima.

    ``shared_exp = floor(log2(block_absmax)) - fmt.emax``, saturating to E8M0's
    range, matching ``_quantize_mx`` in the OCP reference implementation
    (``microsoft/microxcaling``). This lands the block max in the element format's top
    binade ``[2 ** emax, 2 ** (emax + 1))`` -- deliberately *not* at or below
    ``max_normal``, which sits below the top of that binade. A block max in the gap
    clamps in :func:`quantize_elements`, which is spec behaviour: the reference
    implementation quantizes elements with ``saturate_normals=True``. Shrinking the shared
    exponent to avoid the clamp would forfeit an entire binade of precision for every
    element in the block, which is far worse than clipping one of them.

    The fraction of blocks affected is set by the top-binade fill
    ``max_normal / 2 ** (emax + 1)``: 0.9375 for E2M3, 0.875 for E4M3/E5M2/E3M2, 0.75 for
    E2M1. This is why E2M3 outperforms the wider E4M3 on block-scaled weights.

    An all-zero block yields exponent 0, so its elements quantize to exact zero instead of
    being divided by an epsilon -- an epsilon floor biases every zero block and can move a
    borderline sensitivity score.

    Args:
        block_absmax: Non-negative maxima, one per block.
        fmt: Target format, supplying ``emax``.

    Returns:
        Integer-valued float32 exponents, same shape as ``block_absmax``.
    """
    absmax = block_absmax.to(torch.float32)
    # frexp is exact at powers of two, where floor(log2(.)) via log2 is not.
    _, exp2 = torch.frexp(absmax)
    floor_log2 = exp2.to(torch.float32) - 1.0
    exponent = (floor_log2 - fmt.emax).clamp_(min=E8M0_EXP_MIN, max=E8M0_EXP_MAX)
    return torch.where(absmax > 0, exponent, torch.zeros_like(exponent))


def quantize_blocks(x: torch.Tensor, fmt: MXFormat) -> torch.Tensor:
    """Simulate a full MX round trip along the last axis of ``x``.

    Blocks of ``fmt.block_size`` share one E8M0 scale; each element is rounded to
    the element format and scaled back. The last axis is zero-padded to a whole
    number of blocks and the padding is dropped again, so a trailing partial
    block is scaled by only its real elements.

    Args:
        x: Weight tensor, at least 1-D.
        fmt: Target format.

    Returns:
        Fake-quantized tensor with the same shape and dtype as ``x``.
    """
    if x.ndim == 0:
        raise ValueError("quantize_blocks expects at least a 1-D tensor")

    original_dtype = x.dtype
    work = x.to(torch.float32)
    tail = work.shape[-1]
    pad = (-tail) % fmt.block_size
    if pad:
        work = torch.nn.functional.pad(work, (0, pad))

    blocked = work.reshape(*work.shape[:-1], -1, fmt.block_size)
    exponent = shared_exponent(blocked.abs().amax(dim=-1, keepdim=True), fmt)
    scale = torch.exp2(exponent)

    dequantized = quantize_elements(blocked / scale, fmt) * scale
    flat = dequantized.reshape(*work.shape)
    if pad:
        flat = flat[..., :tail]
    return flat.to(original_dtype)
