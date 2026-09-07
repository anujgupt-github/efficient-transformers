# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Which weights to keep at source precision when a checkpoint is compressed to MX.

A loader converts the safetensors shards to MXFP6/MXFP4 once, at download time, so both the
compressed and the original shard exist on disk. This package answers which tensors
``weight_spec.json`` should point back at the original shard, making exclusion a pointer choice at
compile time rather than a re-conversion.

The metric is a weight-only round-trip test: on QAIC a converted weight is decompressed to the
fallback precision before the multiply and activations are never quantized, so
``dequantize(quantize(W))`` against ``W`` is the entire error the conversion introduces. It needs no
calibration data and no forward pass, which is what lets it run inside the converter's own loop over
a 1 TB checkpoint. It **orders** tensors and yields no absolute threshold, so the control is a byte
budget -- see :mod:`QEfficient.quantization.exclusion` for the measured evidence.
"""

from QEfficient.quantization.exclusion import (  # noqa: F401
    DEFAULT_BYTE_BUDGET,
    DEFAULT_MIN_NOISE_RATIO,
    ExclusionList,
    ExclusionListBuilder,
    Fallback,
    TensorScore,
    iter_safetensors,
    resolve_weight_sources,
    scan_checkpoint,
    shard_map,
)
from QEfficient.quantization.formats import (  # noqa: F401
    FORMATS,
    MXFormat,
    get_format,
    lut_digest,
    quantize_blocks,
    quantize_elements,
    shared_exponent,
)
from QEfficient.quantization.reconstruction import (  # noqa: F401
    ReconstructionReport,
    reconstruction_report,
)

__all__ = [
    "DEFAULT_BYTE_BUDGET",
    "DEFAULT_MIN_NOISE_RATIO",
    "FORMATS",
    "ExclusionList",
    "ExclusionListBuilder",
    "Fallback",
    "MXFormat",
    "ReconstructionReport",
    "TensorScore",
    "get_format",
    "iter_safetensors",
    "lut_digest",
    "quantize_blocks",
    "quantize_elements",
    "reconstruction_report",
    "resolve_weight_sources",
    "scan_checkpoint",
    "shard_map",
    "shared_exponent",
]
