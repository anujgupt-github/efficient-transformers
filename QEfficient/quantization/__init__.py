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
that every such score is computed against.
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

__all__ = [
    "FORMATS",
    "MXFormat",
    "get_format",
    "lut_digest",
    "quantize_blocks",
    "quantize_elements",
    "shared_exponent",
]
