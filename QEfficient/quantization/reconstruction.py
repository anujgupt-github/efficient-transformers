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

**What it does not do.** It cannot reproduce a structural exclusion list. Measured on real
``Qwen/Qwen3.5-397B-A17B`` weights, every weight-only statistic -- aggregate relerr, worst-block
relerr, block dynamic range, kurtosis, and all three FP8 granularities -- *overlaps* between the
tensors modelOpt excluded and the routed expert stacks it converted. The routed stacks it
converted score 0.0280-0.0284 at MXFP6 against 0.0282-0.0307 for the tensors it excluded: lower
error, excluded group higher. No threshold on any of these orders the two groups correctly,
because that list is structural -- exactly the 45 ``linear_attention`` plus 15
``full_attention`` layers, all 60 shared experts, and ``lm_head``, together 1.7% of parameters --
and not a per-tensor measurement. This module reports what it measures; it does not encode a
name-based prior.
"""

from dataclasses import dataclass
from typing import Union

import torch

from QEfficient.quantization.formats import MXFormat, quantize_blocks
from QEfficient.quantization.fp8 import FP8Spec, quantize_fp8

# Relative Frobenius reconstruction error at or below this is treated as safe to convert.
# Reference points, measured on real Qwen3.5-397B-A17B weights: MXFP8 E4M3 ~0.030, MXFP6 E2M3
# ~0.028, per-channel FP8 E4M3 ~0.026, MXFP4 E2M1 ~0.115. The default sits above the 6-bit and
# 8-bit cluster and well below the 4-bit one, so it admits MXFP6/FP8 and refers MXFP4 tensors for
# a calibrated second opinion rather than passing them on a weight statistic alone.
DEFAULT_RECONSTRUCTION_TAU = 0.05

# A single 32-element block reconstructed this badly is reported even when the aggregate passes.
# Set above the ~0.07 worst-block figure MXFP6 reaches on well-behaved real tensors.
DEFAULT_WORST_BLOCK_TAU = 0.15

# Block width the per-block statistics are computed over. Matches the MX block size: a block is
# the unit that shares one exponent, so it is the unit where collapse happens.
_STAT_BLOCK_SIZE = 32

# Above this many blocks, the quantile is taken over a deterministic subsample. Exact quantiles
# over ~10^9 blocks exceed torch's quantile input limit, and the seed is fixed so the reported
# number is reproducible.
_MAX_BLOCKS_FOR_QUANTILE = 1_000_000
_SUBSAMPLE_SEED = 0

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


@dataclass(frozen=True)
class ReconstructionReport:
    """Round-trip fidelity for one tensor under one precision.

    Attributes:
        relative_error: ``||dW||_F / ||W||_F``. The headline number; bounds relative output
            error up to the conditioning of the activations.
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
    worst_block_error: float
    p999_block_error: float
    collapsed_fraction: float
    max_abs_error: float
    num_elements: int

    def reconstructs(
        self,
        tau: float = DEFAULT_RECONSTRUCTION_TAU,
        worst_block_tau: float = DEFAULT_WORST_BLOCK_TAU,
    ) -> bool:
        """Whether the round trip reproduced the tensor well enough to convert it.

        Both gates must pass: the aggregate error carries the linear output-error bound, and the
        worst-block gate catches a tensor whose aggregate is fine because the damage is confined
        to a few blocks -- which is exactly what block collapse looks like.
        """
        return self.relative_error <= tau and self.worst_block_error <= worst_block_tau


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


def reconstruction_report(weight: torch.Tensor, spec: QuantSpec) -> ReconstructionReport:
    """Compress ``weight`` to ``spec``, decompress, and measure how well the original returns.

    The primary decision input: it needs no activations, so it is available the moment a model
    loads. Computed in float32 regardless of the tensor's storage dtype.

    Raises:
        ValueError: if ``weight`` is all zeros. Every relative statistic is then 0/0, and
            reporting 0.0 would read as "reconstructs perfectly, safe to convert" on no evidence.
    """
    original = weight.to(torch.float32)
    norm = original.norm()
    if not norm > 0:
        raise ValueError(
            "weight is all zeros; relative reconstruction error is undefined. Report this tensor "
            "as unmeasurable rather than as perfectly reconstructed."
        )

    rebuilt = dequantize(original, spec).to(torch.float32)
    delta = rebuilt - original

    block_errors = _block_relative_errors(original, rebuilt)
    if block_errors.numel() > _MAX_BLOCKS_FOR_QUANTILE:
        generator = torch.Generator().manual_seed(_SUBSAMPLE_SEED)
        indices = torch.randperm(block_errors.numel(), generator=generator)[:_MAX_BLOCKS_FOR_QUANTILE]
        quantile_source = block_errors[indices]
    else:
        quantile_source = block_errors

    non_zero = original != 0
    collapsed = non_zero & (rebuilt == 0)
    return ReconstructionReport(
        relative_error=float(delta.norm() / norm),
        worst_block_error=float(block_errors.max()),
        p999_block_error=float(quantile_source.quantile(0.999)),
        collapsed_fraction=float(collapsed.sum() / non_zero.sum().clamp_min(1)),
        max_abs_error=float(delta.abs().max()),
        num_elements=int(original.numel()),
    )
