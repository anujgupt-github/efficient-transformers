# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Mixed-precision sensitivity analysis for QEfficient.

Answers one question: given a low-precision matmul target (an OCP-MX format or an FP8 scheme) and
the fallback precision the hardware runs everything else in, which matmuls must stay in the
fallback? The answer is emitted as a ``node_precision_info`` YAML naming ONNX node outputs -- the
same file ``compile(node_precision_info=...)`` already accepts -- plus a JSON manifest recording
the evidence behind every verdict.

On QAIC a low-precision matmul is a DDR-traffic optimization: the weight is stored compressed and
decompressed to the fallback precision before the multiply, and activations are never quantized.
So the primary metric is a **weight-only compression/decompression reconstruction test** -- if the
round trip reproduces the tensor, the matmul introduces no error the kernel can see. It needs no
calibration data, which is what makes the harness usable the moment a bad run is observed.

Calibration is the refinement, not the prerequisite: activation observers add the per-channel
outlier veto (the one mechanism a weight statistic provably cannot see) and replace the
reconstruction bound with a measured local Hessian score.
"""

from QEfficient.quantization.binding import (  # noqa: F401
    MATMUL_OPS,
    NodeBinding,
    bind,
    live_fqns,
    output_names,
)
from QEfficient.quantization.calibration import (  # noqa: F401
    ActivationObserver,
    ObserverResult,
    ObserverSession,
)
from QEfficient.quantization.candidates import (  # noqa: F401
    WeightCandidate,
    enumerate_candidates,
    resolve_contract_dim,
)
from QEfficient.quantization.exclusion import (  # noqa: F401
    DEFAULT_BYTE_BUDGET,
    DEFAULT_MIN_NOISE_RATIO,
    ExclusionList,
    ExclusionListBuilder,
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
from QEfficient.quantization.fp8 import (  # noqa: F401
    FP8_E4M3_MAX,
    FP8Granularity,
    FP8Spec,
    quantize_fp8,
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
from QEfficient.quantization.manifest import (  # noqa: F401
    demoted_node_names,
    write_manifest,
    write_npi,
)
from QEfficient.quantization.outlier import (  # noqa: F401
    OutlierAccumulator,
    OutlierStats,
    outlier_ratio,
)
from QEfficient.quantization.policy import (  # noqa: F401
    Decision,
    Fallback,
    PrecisionPolicy,
    decide,
    resolve_precision,
)
from QEfficient.quantization.reconstruction import (  # noqa: F401
    DEFAULT_NOISE_RATIO_TAU,
    DEFAULT_RECONSTRUCTION_TAU,
    DEFAULT_WORST_BLOCK_TAU,
    ReconstructionReport,
    dequantize,
    reconstruction_report,
)
from QEfficient.quantization.simulate import (  # noqa: F401
    DEFAULT_CALIBRATION_SEQ_LEN,
    SimulateNumericsConfig,
    calibrate,
    score_candidate,
    simulate,
)

__all__ = [
    "DEFAULT_BYTE_BUDGET",
    "DEFAULT_CALIBRATION_SEQ_LEN",
    "DEFAULT_MIN_NOISE_RATIO",
    "DEFAULT_NOISE_RATIO_TAU",
    "DEFAULT_RECONSTRUCTION_TAU",
    "DEFAULT_WORST_BLOCK_TAU",
    "FORMATS",
    "FP8_E4M3_MAX",
    "MATMUL_OPS",
    "ActivationObserver",
    "BlockDiagonalHessian",
    "Decision",
    "DiagonalHessian",
    "ExclusionList",
    "ExclusionListBuilder",
    "FP8Granularity",
    "FP8Spec",
    "Fallback",
    "FullHessian",
    "HessianAccumulator",
    "HessianMode",
    "HessianSpec",
    "MXFormat",
    "NodeBinding",
    "ObserverResult",
    "ObserverSession",
    "OutlierAccumulator",
    "OutlierStats",
    "PrecisionPolicy",
    "ReconstructionReport",
    "SimulateNumericsConfig",
    "TensorScore",
    "WeightCandidate",
    "bind",
    "calibrate",
    "decide",
    "demoted_node_names",
    "dequantize",
    "enumerate_candidates",
    "get_format",
    "iter_safetensors",
    "live_fqns",
    "lut_digest",
    "make_accumulator",
    "output_names",
    "outlier_ratio",
    "quantize_blocks",
    "quantize_elements",
    "quantize_fp8",
    "reconstruction_report",
    "resolve_contract_dim",
    "resolve_precision",
    "resolve_weight_sources",
    "scan_checkpoint",
    "score_candidate",
    "select_mode",
    "sensitivity",
    "shard_map",
    "shared_exponent",
    "simulate",
    "write_manifest",
    "write_npi",
]
