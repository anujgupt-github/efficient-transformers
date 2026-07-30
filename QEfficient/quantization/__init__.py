# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Mixed-precision sensitivity analysis for QEfficient.

Derives a per-tensor "keep in BF16" plan from measured numerical sensitivity instead of
hand-authored name globs: a per-layer local Hessian estimated from calibration activations
scores how much each candidate tensor's output moves when it is quantized, and tensors
scoring above a threshold are excluded. This module provides the OCP-MX format simulation
that every such score is computed against, the Hessian accumulation that produces the
score, and the activation-outlier statistic that vetoes tensors the score cannot judge.
"""

from QEfficient.quantization.formats import (  # noqa: F401
    FORMATS,
    MXFormat,
    get_format,
    lut_digest,
    quantize_blocks,
    quantize_elements,
    shared_exponent,
)
from QEfficient.quantization.hessian import (  # noqa: F401
    BlockDiagonalHessian,
    DiagonalHessian,
    FullHessian,
    HessianAccumulator,
    HessianMode,
    HessianSpec,
    make_accumulator,
    select_mode,
    sensitivity,
)
from QEfficient.quantization.outlier import (  # noqa: F401
    OutlierAccumulator,
    OutlierStats,
    outlier_ratio,
)

__all__ = [
    "FORMATS",
    "BlockDiagonalHessian",
    "DiagonalHessian",
    "FullHessian",
    "HessianAccumulator",
    "HessianMode",
    "HessianSpec",
    "MXFormat",
    "OutlierAccumulator",
    "OutlierStats",
    "get_format",
    "lut_digest",
    "make_accumulator",
    "outlier_ratio",
    "quantize_blocks",
    "quantize_elements",
    "select_mode",
    "sensitivity",
    "shared_exponent",
]
