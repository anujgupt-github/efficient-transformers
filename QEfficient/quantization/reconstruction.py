# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Weight-only compression/decompression reconstruction error, and why it is the primary metric.

On QAIC a low-precision matmul is a **DDR-traffic** optimization, not a compute one: the weight
is stored compressed and decompressed back to the fallback precision (BF16/FP16) before the
multiply. Activations are never quantized -- the hardware has no MX activation path. So the only
error a converted matmul introduces is the weight round trip, and it enters the output linearly:

    Y_hat - Y = X @ dW^T,   dW = decompress(compress(W)) - W

That is the whole error model, and it is why a *reconstruction test* -- can the round trip
reproduce the original tensor? -- is the right primary question. It needs no calibration data,
which matters because the first thing a user wants after seeing bad output is an answer, not a
calibration run.

This is a genuinely weaker error model than a two-sided quantizer's. Where NVIDIA's NVFP4 path
also quantizes ``input_activations`` (``group_size: 16`` in the published
``nvidia/Qwen3.5-397B-A17B-NVFP4`` config), error enters through both operands. Measured on
synthetic activations, two-sided quantization costs **1.42x** the output error of weight-only at
MXFP6 and **1.41x** at MXFP4 on the same tensor. A published exclusion list produced for
two-sided hardware is therefore not a target this harness should try to reproduce.

**What the metric bounds.** By Cauchy-Schwarz ``||X @ dW^T||_F <= ||X||_F ||dW||_F``, so relative
weight error bounds relative output error up to the conditioning of ``X``. Measured over four
activation distributions (iid gaussian, anisotropic, one channel 100x its neighbours,
rank-deficient), the ratio of output relerr to weight relerr is **1.000, 1.001, 1.047, 0.998** --
the bound is nearly tight in practice. It is not tight in the worst case: activations
deliberately aligned with ``dW``'s leading right-singular vector reach **1.91x**, and aligned
with its trailing vectors **0.01x**. So the metric is sound to within about 2x, and
:mod:`QEfficient.quantization.hessian` exists to replace the bound with a measurement when
calibration data is available.

**Why the error is reported relative to noise.** Absolute relative error is not comparable across
models. A block-scaled format has an almost fixed relative error on *unstructured* data -- MXFP6
lands at 0.0284 and block2d FP8 at 0.0264 on iid gaussian tensors, within 1e-4 across every shape
measured -- because a shared exponent plus a fixed mantissa width is a fixed relative step, and
nothing about a shape changes that. So the informative quantity is not how large the error is but
how far *below* the noise level it falls: ``noise_ratio = relative_error / relerr(gaussian of the
same shape)``. A ratio near 1.0 says the format found no structure to exploit; a ratio well under
1.0 says the tensor is compressible and the round trip is exploiting real structure.

This is what makes one threshold transfer between models and between numerics. Measured on the
published ``zai-org/GLM-5.2-FP8`` checkpoint, 77 tensors from its own
``modules_to_not_convert`` list against 18 converted matmuls from the same layers, weights read
directly from the checkpoint shards:

============  ==================  ==================  =====================
numerics      excluded, absolute  excluded, ratio     converted, ratio
============  ==================  ==================  =====================
FP8 128x128    0.0261-0.0266       0.988-1.004         0.871-0.950
MXFP6 E2M3     0.0281-0.0347       0.992-1.222         0.713-0.790
============  ==================  ==================  =====================

Both groups are separated perfectly (AUC 1.0), but the *absolute* gaps sit at (0.0251, 0.0261]
and (0.0224, 0.0281] -- two different places, neither near a shipped constant, and both far below
an absolute tau of 0.05 that would have demoted nothing. The *ratio* gaps are (0.950, 0.988] and
(0.790, 0.992], and a single default sits inside both. The mechanism is that GLM's excluded
tensors are mostly MoE routers: small, high-entropy, indistinguishable from noise, which is
plausibly why their authors excluded them.

**Where the ratio is valid.** At 6 and 8 bits, measured. At 4 bits it *inverts*: on the same GLM
tensors MXFP4 puts the excluded group at 0.896-1.060 and the converted group at 1.076-1.407, an
AUC of 0.0. The cause is that gaussian stops being a valid stand-in for "incompressible" once the
grid is coarse enough to interact with distribution shape -- GLM's converted projections are
sub-gaussian (kurtosis 1.2) and fare *worse* than gaussian at 4 bits, while its leptokurtic
routers (kurtosis 3.4) fare no worse than they already did. This is contained rather than
dangerous: every one of those 95 tensors exceeds the absolute ``tau`` at MXFP4 (relerr
0.103-0.162), so the absolute gate demotes them all and is checked first, and the verdict is
"this format is too coarse for this model" rather than a per-tensor ranking nobody should trust.
The ratio is a 6-and-8-bit instrument; below that the absolute bound is what carries the answer.

**What it still does not do.** It does not reproduce a *structural* exclusion list. Measured on
real ``Qwen/Qwen3.5-397B-A17B`` weights, every weight-only statistic -- aggregate relerr,
worst-block relerr, block dynamic range, kurtosis, and all three FP8 granularities -- *overlaps*
between the tensors modelOpt excluded and the routed expert stacks it converted, and normalizing
does not separate them either (0.986-1.000 converted against 0.993-1.081 excluded, still
overlapping, excluded group merely higher on average). No threshold orders those two groups,
because that list is structural -- exactly the 45 ``linear_attention`` plus 15 ``full_attention``
layers, all 60 shared experts, and ``lm_head``, together 1.7% of parameters -- and not a
per-tensor measurement. GLM's list is recoverable and Qwen's is not, and the difference is
whether the list was drawn from the tensors or from the architecture. This module reports what it
measures; it does not encode a name-based prior.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator, List, Tuple, Union

import torch

from QEfficient.quantization.formats import MXFormat, quantize_blocks
from QEfficient.quantization.fp8 import FP8Spec, quantize_fp8

# Relative Frobenius reconstruction error at or below this is treated as safe to convert.
# Reference points, measured on real Qwen3.5-397B-A17B weights: MXFP8 E4M3 ~0.030, MXFP6 E2M3
# ~0.028, per-channel FP8 E4M3 ~0.026, MXFP4 E2M1 ~0.115. The default sits above the 6-bit and
# 8-bit cluster and well below the 4-bit one, so it admits MXFP6/FP8 and refers MXFP4 tensors for
# a calibrated second opinion rather than passing them on a weight statistic alone.
#
# This gate is a *sanity bound*, not the discriminator: it is deliberately loose, because an
# absolute error level does not transfer between models. DEFAULT_NOISE_RATIO_TAU is what
# separates tensors within one model.
DEFAULT_RECONSTRUCTION_TAU = 0.05

# noise_ratio at or below this is treated as safe to convert: the round trip beat a same-shape
# gaussian by this margin, so the format found structure to exploit. Placed inside both measured
# GLM-5.2-FP8 separating gaps -- (0.950, 0.988] in the checkpoint's own FP8 128x128 numerics and
# (0.790, 0.992] in MXFP6 E2M3 -- which is the property an absolute tau does not have. Nearer the
# upper end of the intersection because the conservative direction is to demote: a tensor at 0.95
# is barely more compressible than noise.
DEFAULT_NOISE_RATIO_TAU = 0.96

# A single 32-element block reconstructed this badly is reported even when the aggregate passes.
# Set above the ~0.07 worst-block figure MXFP6 reaches on well-behaved real tensors.
DEFAULT_WORST_BLOCK_TAU = 0.15

# Rows of gaussian reference generated per shape. The reference is a *block* statistic, so it
# converges from a sample: across every GLM shape a 256-row probe reproduces the full-height
# figure to within 1e-4, against 3.8 GB for a full-height lm_head reference that OOM-killed two
# measurement passes. Columns are never capped -- the last axis is the block axis.
_REFERENCE_MAX_ROWS = 256
_REFERENCE_SEED = 0

# Block width the per-block statistics are computed over. Matches the MX block size: a block is
# the unit that shares one exponent, so it is the unit where collapse happens.
_STAT_BLOCK_SIZE = 32

# Above this many blocks, the quantile is taken over a deterministic subsample. Exact quantiles
# over ~10^9 blocks exceed torch's quantile input limit, and the seed is fixed so the reported
# number is reproducible.
_MAX_BLOCKS_FOR_QUANTILE = 1_000_000
_SUBSAMPLE_SEED = 0

# Elements scored per pass over a large tensor. A pass materializes the slice as float32 plus its
# reconstruction, delta, and two padded reshapes -- roughly five copies -- so 16M elements is a
# ~320 MB working set regardless of how large the tensor is. Checkpoint-scale weights need this:
# Kimi-K2.5's lm_head is 163840x7168 (1.17e9 elements), which scores in ~23 GB unchunked.
#
# Chunking is along the *first* axis and never splits a row, and MX blocks run along the last
# axis, so no block can straddle a chunk boundary. Every statistic below is therefore an exact
# accumulation: counts and maxima combine trivially, the per-block error set concatenates in
# order, and the squared norms are summed in float64 so the chunk size cannot perturb
# ``relative_error`` -- float32 chunk norms drift 4e-6 across ~2000 chunks, which would make a
# tensor's reported error depend on whether it crossed the chunking threshold.
_SCORING_CHUNK_ELEMENTS = 16 * 1024 * 1024

QuantSpec = Union[MXFormat, FP8Spec]


def dequantize(weight: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Round trip ``weight`` through ``spec``, returning the reconstructed tensor.

    The one place the two quantizer families are dispatched, so no caller has to know that FP8
    must not go through the MX block-scaling path.
    """
    if isinstance(spec, MXFormat):
        return quantize_blocks(weight, spec)
    if isinstance(spec, FP8Spec):
        return quantize_fp8(weight, spec)
    raise TypeError(f"expected an MXFormat or FP8Spec, got {type(spec).__name__}")


def _reference_shape(shape: Tuple[int, ...], spec: QuantSpec) -> Tuple[int, ...]:
    """Shape of the gaussian probe standing in for ``shape``.

    The last axis is never capped: it is the axis MX blocks are cut along, so shortening it would
    change how many elements share an exponent. Every other axis is capped, but never below the
    tile height an FP8 ``block2d`` scale covers -- a probe shorter than one tile would be padded,
    and a partial tile is scaled from fewer real elements, which biases the reference.
    """
    cap = _REFERENCE_MAX_ROWS
    if isinstance(spec, FP8Spec) and spec.block_shape is not None:
        cap = max(cap, spec.block_shape[0])
    return tuple(min(size, cap) for size in shape[:-1]) + shape[-1:]


@lru_cache(maxsize=128)
def _noise_relative_error(shape: Tuple[int, ...], spec: QuantSpec) -> float:
    """Relative reconstruction error ``spec`` reaches on iid gaussian data of ``shape``.

    The incompressible baseline: unstructured data offers a block-scaled format nothing to
    exploit, so this is the error floor a real tensor is measured against. Cached because a model
    has a handful of distinct weight shapes and thousands of weights, and seeded so a manifest is
    reproducible.
    """
    generator = torch.Generator().manual_seed(_REFERENCE_SEED)
    probe = torch.randn(*_reference_shape(shape, spec), generator=generator)
    rebuilt = dequantize(probe, spec).to(torch.float32)
    return float((rebuilt - probe).norm() / probe.norm())


@dataclass(frozen=True)
class ReconstructionReport:
    """Round-trip fidelity for one tensor under one precision.

    Attributes:
        relative_error: ``||dW||_F / ||W||_F``. Bounds relative output error up to the
            conditioning of the activations.
        noise_ratio: ``relative_error`` divided by what the same format reaches on a same-shape
            gaussian tensor. The headline number, and the one a threshold is set on: 1.0 means
            the round trip did no better than on noise, and well below 1.0 means the tensor has
            structure the format captured. Comparable across shapes, formats, and models in a
            way ``relative_error`` is not.
        worst_block_error: Largest relative error over any single ``block_size``-element run.
            The aggregate hides a locally destroyed block in a large tensor.
        p999_block_error: 99.9th percentile of the same per-block errors, which distinguishes
            one unlucky block from a systematically damaged tensor.
        collapsed_fraction: Fraction of non-zero weights reconstructed as exactly zero, the
            signature of block collapse around an outlier.
        max_abs_error: Largest absolute deviation, retained for audit.
        num_elements: Elements scored, so a reviewer can see what the statistics cover.
    """

    relative_error: float
    noise_ratio: float
    worst_block_error: float
    p999_block_error: float
    collapsed_fraction: float
    max_abs_error: float
    num_elements: int

    def reconstructs(
        self,
        tau: float = DEFAULT_RECONSTRUCTION_TAU,
        worst_block_tau: float = DEFAULT_WORST_BLOCK_TAU,
        noise_ratio_tau: float = DEFAULT_NOISE_RATIO_TAU,
    ) -> bool:
        """Whether the round trip reproduced the tensor well enough to convert it.

        Three gates, and all must pass. ``noise_ratio`` is the discriminating one -- it asks
        whether the format found any structure to exploit, and it is the only one of the three
        whose threshold transfers between models. ``tau`` remains a loose absolute bound, so a
        format that is simply too coarse for a model cannot pass on a favourable ratio alone.
        ``worst_block_tau`` catches a tensor whose aggregate is fine because the damage is
        confined to a few blocks -- which is exactly what block collapse looks like.
        """
        return (
            self.noise_ratio <= noise_ratio_tau
            and self.relative_error <= tau
            and self.worst_block_error <= worst_block_tau
        )


def _block_relative_errors(weight: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
    """Per-block ``||dW_block|| / ||W_block||`` over the last axis, zero-padded to whole blocks.

    Padding adds zeros to both operands, so a padded block's ratio is unaffected except for
    a trailing block that is entirely padding, which cannot occur: padding is strictly less
    than one block wide.
    """
    tail = weight.shape[-1]
    pad = (-tail) % _STAT_BLOCK_SIZE
    original = torch.nn.functional.pad(weight, (0, pad)).reshape(-1, _STAT_BLOCK_SIZE)
    rebuilt = torch.nn.functional.pad(reconstructed, (0, pad)).reshape(-1, _STAT_BLOCK_SIZE)
    # An all-zero block reconstructs exactly and is reported as zero error, not as 0/0.
    denominator = original.norm(dim=1)
    numerator = (rebuilt - original).norm(dim=1)
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30), torch.zeros_like(numerator))


def _row_spans(weight: torch.Tensor, chunk_elements: int) -> Iterator[Tuple[int, int]]:
    """Half-open ``[start, end)`` spans of ``weight``'s first axis, each under ``chunk_elements``.

    Rows are never split, so a span always covers whole blocks of the last axis. A single row
    wider than ``chunk_elements`` yields one row per span rather than raising -- one row is the
    smallest unit that keeps blocks intact.
    """
    num_rows = weight.shape[0]
    row_elements = max(1, weight.numel() // max(num_rows, 1))
    rows_per_chunk = max(1, chunk_elements // row_elements)
    for start in range(0, num_rows, rows_per_chunk):
        yield start, min(num_rows, start + rows_per_chunk)


def _may_chunk(weight: torch.Tensor, spec: QuantSpec, chunk_elements: int) -> bool:
    """Whether ``weight`` can be scored a slice at a time without changing the result.

    Only for MX formats. An MX scale's support is one block along the last axis, so slicing the
    first axis cannot change which elements share an exponent. FP8 is excluded because its scale
    support is not confined to a row: ``FP8Granularity.TENSOR`` scales from a global amax, and
    ``BLOCK2D`` tiles across the first axis, so a slice would be scaled from fewer elements than
    the whole tensor and report a different -- generally smaller -- error.
    """
    return isinstance(spec, MXFormat) and weight.ndim >= 2 and weight.numel() > chunk_elements


def reconstruction_report(
    weight: torch.Tensor,
    spec: QuantSpec,
    chunk_elements: int = _SCORING_CHUNK_ELEMENTS,
) -> ReconstructionReport:
    """Compress ``weight`` to ``spec``, decompress, and measure how well the original returns.

    The primary decision input: it needs no activations, so it is available the moment a model
    loads, or -- for an offline checkpoint scan -- the moment a tensor is read off disk. Computed
    in float32 regardless of the tensor's storage dtype.

    Only reconstructed *values* are compared against the original values. Block scales, the packed
    byte layout, and the zero padding of a trailing partial block never enter the comparison.

    An MX tensor larger than ``chunk_elements`` is scored a slice of rows at a time so peak memory
    stays bounded; see :data:`_SCORING_CHUNK_ELEMENTS` for why that does not change the answer.

    Raises:
        ValueError: if ``weight`` is all zeros. Every relative statistic is then 0/0, and
            reporting 0.0 would read as "reconstructs perfectly, safe to convert" on no evidence.
    """
    spans = _row_spans(weight, chunk_elements) if _may_chunk(weight, spec, chunk_elements) else [None]

    squared_error = 0.0
    squared_norm = 0.0
    max_abs_error = 0.0
    non_zero_count = 0
    collapsed_count = 0
    block_error_parts: List[torch.Tensor] = []

    for span in spans:
        original = (weight if span is None else weight[span[0] : span[1]]).to(torch.float32)
        rebuilt = dequantize(original, spec).to(torch.float32)
        delta = rebuilt - original

        squared_error += float(torch.linalg.vector_norm(delta, dtype=torch.float64)) ** 2
        squared_norm += float(torch.linalg.vector_norm(original, dtype=torch.float64)) ** 2
        max_abs_error = max(max_abs_error, float(delta.abs().max()))
        non_zero = original != 0
        non_zero_count += int(non_zero.sum())
        collapsed_count += int((non_zero & (rebuilt == 0)).sum())
        block_error_parts.append(_block_relative_errors(original, rebuilt))

    if not squared_norm > 0:
        raise ValueError(
            "weight is all zeros; relative reconstruction error is undefined. Report this tensor "
            "as unmeasurable rather than as perfectly reconstructed."
        )

    # Concatenation preserves order: spans are contiguous and each part is row-major, so this is
    # the same block sequence a single-pass score produces.
    block_errors = block_error_parts[0] if len(block_error_parts) == 1 else torch.cat(block_error_parts)
    if block_errors.numel() > _MAX_BLOCKS_FOR_QUANTILE:
        generator = torch.Generator().manual_seed(_SUBSAMPLE_SEED)
        indices = torch.randperm(block_errors.numel(), generator=generator)[:_MAX_BLOCKS_FOR_QUANTILE]
        quantile_source = block_errors[indices]
    else:
        quantile_source = block_errors

    relative_error = (squared_error / squared_norm) ** 0.5
    noise_floor = _noise_relative_error(tuple(weight.shape), spec)
    return ReconstructionReport(
        relative_error=relative_error,
        # A format with no error at all on noise (a lossless round trip) leaves the ratio
        # undefined; reporting 1.0 keeps it on the conservative side of the gate.
        noise_ratio=relative_error / noise_floor if noise_floor > 0 else 1.0,
        worst_block_error=float(block_errors.max()),
        p999_block_error=float(quantile_source.quantile(0.999)),
        collapsed_fraction=collapsed_count / max(non_zero_count, 1),
        max_abs_error=max_abs_error,
        num_elements=int(weight.numel()),
    )
