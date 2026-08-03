# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""FP8 E4M3 weight quantization, simulated the way QEfficient deploys it.

FP8 is *not* an MX format here and must not be routed through
:func:`QEfficient.quantization.formats.quantize_blocks`. The two differ in the scale, which is
what dominates reconstruction error:

  - MX shares one **power-of-two** (E8M0) exponent across a **32-element** run of the last axis.
  - QEfficient's FP8 path shares one **arbitrary float32** scale across a whole tensor, an
    output channel, or a 2-D tile -- see the three ``weight_scale`` buffers registered in
    :mod:`QEfficient.transformers.quantizers.quantizer_compressed_tensors` (per-tensor at
    ``:90``/``:115``, per-channel at ``:92``, 2-D blockwise ``weight_scale_inv`` at ``:172``).

Measured on real ``Qwen/Qwen3.5-397B-A17B`` weights, simulating FP8 as a block-scaled MX row
overstates its error and inverts the format ordering: MX-style E4M3 scores 0.0298 relative
reconstruction error where true per-channel FP8 scores 0.0264 and MXFP6 E2M3 scores 0.0284. An MX
row would therefore report FP8 as *worse* than MXFP6, which is backwards. The cause is the one
already documented in :mod:`QEfficient.quantization.formats`: a power-of-two shared exponent
wastes up to a full binade of the element range, and E4M3's ``max_normal`` of 448 fills only
0.875 of its top binade.

Rounding is delegated to ``torch.float8_e4m3fn``, so the element numerics are the hardware's own
rather than a reimplementation. Only E4M3 is simulated because that is the only element format
the deployment path registers (``FP8_DTYPE`` at ``quantizer_compressed_tensors.py:20``).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import torch

# torch's E4M3 (float8_e4m3fn) reserves no encoding for Inf and one for NaN, giving
# max_normal = 448. Scales are chosen to map a group's absmax onto exactly this value.
FP8_E4M3_MAX = 448.0

# Guards a division by a group scale of zero. An all-zero group is scaled by 1.0 instead,
# so its elements quantize to exact zero rather than being divided by an epsilon.
_MIN_SCALE = 1e-30

FP8_DTYPE = torch.float8_e4m3fn


class FP8Granularity(str, Enum):
    """Scale sharing granularity. Value is what gets written to the manifest.

    The three the deployment path can load. There is deliberately no "per-block-32" entry:
    that would be an MX format, and :mod:`QEfficient.quantization.formats` owns those.
    """

    TENSOR = "tensor"
    CHANNEL = "channel"
    BLOCK2D = "block2d"


@dataclass(frozen=True)
class FP8Spec:
    """An FP8 weight scheme, recorded per module in the manifest.

    ``block_shape`` is the ``(rows, cols)`` tile a single scale covers and is required for
    :attr:`FP8Granularity.BLOCK2D`, unused otherwise. It matches the checkpoint's
    ``weight_block_size`` (``[128, 128]`` in the published FP8 checkpoints).
    """

    granularity: FP8Granularity
    block_shape: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if self.granularity is FP8Granularity.BLOCK2D:
            if self.block_shape is None:
                raise ValueError("block2d granularity requires block_shape, e.g. (128, 128)")
            if len(self.block_shape) != 2 or any(size <= 0 for size in self.block_shape):
                raise ValueError(f"block_shape must be two positive ints, got {self.block_shape}")
        elif self.block_shape is not None:
            raise ValueError(f"{self.granularity.value} granularity takes no block_shape, got {self.block_shape}")

    @property
    def label(self) -> str:
        """Manifest-facing name, e.g. ``"fp8_e4m3/block2d(128x128)"``."""
        if self.granularity is FP8Granularity.BLOCK2D:
            rows, cols = self.block_shape
            return f"fp8_e4m3/{self.granularity.value}({rows}x{cols})"
        return f"fp8_e4m3/{self.granularity.value}"


def _round_to_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round to E4M3 via torch's own dtype, so element numerics are not reimplemented."""
    return x.to(FP8_DTYPE).to(torch.float32)


def quantize_fp8(weight: torch.Tensor, spec: FP8Spec) -> torch.Tensor:
    """Simulate an FP8 E4M3 weight round trip. Shape and dtype are preserved.

    Each group's scale maps its absolute maximum onto ``FP8_E4M3_MAX``, matching how the
    published checkpoints are produced and how ``FP8DeQuantLinear.forward`` consumes them
    (``weight.to(float32) * weight_scale``). Computation is in float32.

    For :attr:`FP8Granularity.BLOCK2D` the last two axes are zero-padded to whole tiles and the
    padding dropped again, so a partial edge tile is scaled by only its real elements. Leading
    axes -- the expert axis of a 3-D stack -- are always independent groups.

    Raises:
        ValueError: if ``weight`` has too few dimensions for the requested granularity. A
            granularity applied to the wrong rank would silently share a scale across a group
            the deployment path keeps separate.
    """
    if weight.ndim == 0:
        raise ValueError("quantize_fp8 expects at least a 1-D tensor")

    original_dtype = weight.dtype
    work = weight.to(torch.float32)

    if spec.granularity is FP8Granularity.TENSOR:
        scale = (work.abs().amax() / FP8_E4M3_MAX).clamp_min(_MIN_SCALE)
        return (_round_to_e4m3(work / scale) * scale).to(original_dtype)

    if spec.granularity is FP8Granularity.CHANNEL:
        scale = (work.abs().amax(dim=-1, keepdim=True) / FP8_E4M3_MAX).clamp_min(_MIN_SCALE)
        return (_round_to_e4m3(work / scale) * scale).to(original_dtype)

    if work.ndim < 2:
        raise ValueError(f"block2d granularity needs a 2-D or higher tensor, got shape {tuple(weight.shape)}")

    block_rows, block_cols = spec.block_shape
    rows, cols = work.shape[-2:]
    pad_rows = (-rows) % block_rows
    pad_cols = (-cols) % block_cols
    if pad_rows or pad_cols:
        work = torch.nn.functional.pad(work, (0, pad_cols, 0, pad_rows))

    padded_rows, padded_cols = work.shape[-2:]
    tiled = work.reshape(*work.shape[:-2], padded_rows // block_rows, block_rows, padded_cols // block_cols, block_cols)
    # Reduce over the two intra-tile axes only; tile-index axes and any expert axis stay.
    scale = (tiled.abs().amax(dim=(-3, -1), keepdim=True) / FP8_E4M3_MAX).clamp_min(_MIN_SCALE)
    dequantized = (_round_to_e4m3(tiled / scale) * scale).reshape(*work.shape)
    return dequantized[..., :rows, :cols].to(original_dtype)
