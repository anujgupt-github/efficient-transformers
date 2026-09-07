# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Weight round-trip fidelity: how well ``quantize_blocks(W)`` reproduces ``W``.

On QAIC a low-precision matmul is a DDR-traffic optimization, not a compute one. The weight is
stored compressed and decompressed back to the fallback precision before the multiply, and
activations are never quantized, so the entire error a converted matmul introduces is the weight
round trip entering the output linearly::

    Y_hat - Y = X @ dW^T,   dW = dequantize(quantize(W)) - W

Hence a reconstruction test needs no calibration data, and by Cauchy-Schwarz relative weight error
bounds relative output error up to the conditioning of ``X`` -- measured across four activation
distributions the ratio is 1.00-1.05, and the adversarial extremes are 1.91x and 0.01x, so the
metric is sound to within about 2x.

**The score is ``noise_ratio``, not the raw error.** A block-scaled format's relative error is a
fixed relative step: a shared exponent plus a fixed mantissa width lands MXFP6 at 0.0284 on iid
gaussian data, within 1e-4 across every shape measured. So the absolute error says almost nothing
and the informative quantity is how far *below* the same format's error on noise a tensor falls.
A ratio near 1.0 means the format found no structure to exploit; well below 1.0 means it did.

**It orders tensors and yields no threshold.** At MXFP6 against published exclusion lists,
``noise_ratio`` reaches AUC 0.62 on ``Qwen/Qwen3.5-397B-A17B`` (1571 BF16 tensors, scored against
its FP8 sibling's 372-entry ``modules_to_not_convert``) and 0.91 on ``THUDM/GLM-4.5-Air`` against
the structural convention ``gpt-oss`` and ``Kimi-K2.5`` share. In neither case does any statistic
separate the two groups. This module therefore exposes no pass/fail predicate;
:mod:`QEfficient.quantization.exclusion` spends a byte budget down the ranking instead.

Two limits on validity. **Never score an already-quantized checkpoint**: FP8 E4M3 and MXFP6 E2M3
both carry 3 mantissa bits, so FP8-stored weights round-trip at 0.95 where the same weights in
bfloat16 score 1.00 -- an artifact of storage, not sensitivity. And treat the ratio as a
**6-and-8-bit instrument**: at MXFP4 it inverts, because gaussian stops being a valid stand-in for
"incompressible" once the grid is coarse enough to interact with distribution shape.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator, Tuple

import torch

from QEfficient.quantization.formats import MXFormat, quantize_blocks

# Rows of gaussian reference generated per shape. The reference is a *block* statistic, so it
# converges from a sample: across every GLM shape a 256-row probe reproduces the full-height figure
# to within 1e-4, against 3.8 GB for a full-height lm_head reference that OOM-killed two measurement
# passes. The last axis is never capped -- it is the axis blocks are cut along.
_REFERENCE_MAX_ROWS = 256
_REFERENCE_SEED = 0

# Block width the per-block statistics are computed over. Matches the MX block size: a block shares
# one exponent, so it is the unit where collapse happens.
_STAT_BLOCK_SIZE = 32

# Elements scored per pass over a large tensor. A pass holds the slice as float32 plus its
# reconstruction, delta, and two padded reshapes -- roughly five copies -- so 16M elements is a
# ~320 MB working set however large the tensor is. Kimi-K2.5's 163840x7168 lm_head would take
# ~23 GB unchunked.
#
# Chunking is along the first axis and never splits a row, while blocks run along the last axis, so
# no block straddles a boundary and every statistic accumulates exactly. The squared norms are
# summed in float64 because float32 chunk norms drift 4e-6 across ~2000 chunks, which would make a
# tensor's reported error depend on its chunking.
_SCORING_CHUNK_ELEMENTS = 16 * 1024 * 1024


@dataclass(frozen=True)
class ReconstructionReport:
    """Round-trip fidelity for one tensor under one format.

    Attributes:
        relative_error: ``||dW||_F / ||W||_F``.
        noise_ratio: ``relative_error`` divided by what the same format reaches on a same-shape
            gaussian tensor. The headline number, and the only one comparable across shapes.
        worst_block_error: Largest relative error over any single 32-element run; the aggregate
            hides a locally destroyed block in a large tensor.
        collapsed_fraction: Fraction of non-zero weights reconstructed as exactly zero, the
            signature of block collapse around an outlier.
        max_abs_error: Largest absolute deviation, retained for audit.
        num_elements: Elements scored.
    """

    relative_error: float
    noise_ratio: float
    worst_block_error: float
    collapsed_fraction: float
    max_abs_error: float
    num_elements: int


@lru_cache(maxsize=128)
def _noise_relative_error(shape: Tuple[int, ...], fmt: MXFormat) -> float:
    """Relative error ``fmt`` reaches on iid gaussian data of ``shape``: the incompressible floor.

    Cached because a model has thousands of weights across a handful of distinct shapes, and seeded
    so a scan is reproducible.
    """
    probe_shape = tuple(min(size, _REFERENCE_MAX_ROWS) for size in shape[:-1]) + shape[-1:]
    generator = torch.Generator().manual_seed(_REFERENCE_SEED)
    probe = torch.randn(*probe_shape, generator=generator)
    rebuilt = quantize_blocks(probe, fmt)
    return float((rebuilt - probe).norm() / probe.norm())


def _worst_block_error(weight: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Largest per-block ``||dW_block|| / ||W_block||`` over the last axis, zero-padded to blocks.

    Padding adds zeros to both operands, so it cannot change a block's ratio except for a block
    that is entirely padding, which cannot occur -- padding is under one block wide. Reduced to a
    scalar here so scoring a billion-element tensor does not retain 36M block errors.
    """
    tail = weight.shape[-1]
    pad = (-tail) % _STAT_BLOCK_SIZE
    original = torch.nn.functional.pad(weight, (0, pad)).reshape(-1, _STAT_BLOCK_SIZE)
    rebuilt = torch.nn.functional.pad(reconstructed, (0, pad)).reshape(-1, _STAT_BLOCK_SIZE)
    # An all-zero block reconstructs exactly and is reported as zero error, not as 0/0.
    denominator = original.norm(dim=1)
    numerator = (rebuilt - original).norm(dim=1)
    errors = torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30), torch.zeros_like(numerator))
    return float(errors.max())


def _row_spans(weight: torch.Tensor, chunk_elements: int) -> Iterator[Tuple[int, int]]:
    """Half-open ``[start, end)`` spans of ``weight``'s first axis, each under ``chunk_elements``.

    Rows are never split, so a span always covers whole blocks. A single row wider than
    ``chunk_elements`` yields one row per span rather than raising.
    """
    num_rows = weight.shape[0]
    row_elements = max(1, weight.numel() // max(num_rows, 1))
    rows_per_chunk = max(1, chunk_elements // row_elements)
    for start in range(0, num_rows, rows_per_chunk):
        yield start, min(num_rows, start + rows_per_chunk)


def reconstruction_report(
    weight: torch.Tensor,
    fmt: MXFormat,
    chunk_elements: int = _SCORING_CHUNK_ELEMENTS,
) -> ReconstructionReport:
    """Compress ``weight`` to ``fmt``, decompress, and measure how well the original returns.

    Needs no activations, so it is available the moment a tensor is read off disk. Computed in
    float32 regardless of storage dtype, and only against reconstructed *values* -- block scales,
    the packed byte layout, and the padding of a trailing partial block never enter the comparison.

    A tensor larger than ``chunk_elements`` is scored a slice of rows at a time; see
    :data:`_SCORING_CHUNK_ELEMENTS` for why that does not change the answer.

    Raises:
        ValueError: if ``weight`` is all zeros. Every relative statistic is then 0/0, and reporting
            0.0 would read as "reconstructs perfectly, safe to convert" on no evidence.
    """
    chunked = weight.ndim >= 2 and weight.numel() > chunk_elements
    spans = _row_spans(weight, chunk_elements) if chunked else [None]

    squared_error = 0.0
    squared_norm = 0.0
    max_abs_error = 0.0
    worst_block = 0.0
    non_zero_count = 0
    collapsed_count = 0

    for span in spans:
        original = (weight if span is None else weight[span[0] : span[1]]).to(torch.float32)
        rebuilt = quantize_blocks(original, fmt)
        delta = rebuilt - original

        squared_error += float(torch.linalg.vector_norm(delta, dtype=torch.float64)) ** 2
        squared_norm += float(torch.linalg.vector_norm(original, dtype=torch.float64)) ** 2
        max_abs_error = max(max_abs_error, float(delta.abs().max()))
        non_zero = original != 0
        non_zero_count += int(non_zero.sum())
        collapsed_count += int((non_zero & (rebuilt == 0)).sum())
        worst_block = max(worst_block, _worst_block_error(original, rebuilt))

    if not squared_norm > 0:
        raise ValueError(
            "weight is all zeros; relative reconstruction error is undefined. Report this tensor "
            "as unmeasurable rather than as perfectly reconstructed."
        )

    relative_error = (squared_error / squared_norm) ** 0.5
    noise_floor = _noise_relative_error(tuple(weight.shape), fmt)
    return ReconstructionReport(
        relative_error=relative_error,
        # A format that is lossless on noise leaves the ratio undefined; reporting 1.0 keeps the
        # tensor on the excluded side of the ranking.
        noise_ratio=relative_error / noise_floor if noise_floor > 0 else 1.0,
        worst_block_error=worst_block,
        collapsed_fraction=collapsed_count / max(non_zero_count, 1),
        max_abs_error=max_abs_error,
        num_elements=int(weight.numel()),
    )
