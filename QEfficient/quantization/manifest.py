# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""The two artifacts a run produces: the compiler's YAML and the reviewer's JSON.

The YAML is a ``node_precision_info`` file, the same format
``QEFFAutoModelForCausalLM.compile(node_precision_info=...)`` already accepts -- it reaches the
compiler as ``-node-precision-info=<path>`` through the generic option loop in
:mod:`QEfficient.base.modeling_qeff`, so no compiler-side change is involved. It contains only
node names, because that is all the compiler reads.

The JSON sidecar exists because the YAML is unreviewable: a bare list of names like ``['13',
'onnx::MatMul_10']`` cannot be argued with. The manifest records, per tensor, the reconstruction
error that drove the verdict, the outlier ratio and Hessian mode when calibration ran, the
FQN-to-node mapping, and :func:`~QEfficient.quantization.formats.lut_digest` so two runs on
different numerics are not compared by mistake. A decision this harness cannot justify to a
reviewer is not one worth shipping.

Note on the format: every one of the nine hand-authored ``FP16NodeInstanceNames`` lists in this
repository pairs an *initializer* name with an *output* name (``wav2vec2-base-960h.yaml`` is 13
plus 13). This writer emits output names alone, which is the deliberate choice; the manifest
records both sides of the binding, so switching to pairs is a one-line change if the compiler
turns out to want them.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Sequence, Union

import yaml

from QEfficient.quantization.formats import lut_digest
from QEfficient.quantization.policy import Decision, PrecisionPolicy

logger = logging.getLogger(__name__)


def demoted_node_names(decisions: Sequence[Decision], binding: Dict[str, str]) -> List[str]:
    """Node output names for the tensors kept in the fallback precision, deduplicated in order.

    Several parameters can bind to one node -- a fused projection, or an expert stack scored per
    expert -- so duplicates are expected and removed with ``dict.fromkeys``, matching
    ``generate_npi_file``. Order follows ``decisions``, which follows ``named_parameters()``, so
    the file is reproducible.

    Raises:
        KeyError: if a demoted tensor has no binding. Dropping it would emit a file that demotes
            fewer nodes than the analysis called for.
    """
    names = []
    missing = []
    for decision in decisions:
        if not decision.keep_in_fallback:
            continue
        node_name = binding.get(decision.fqn)
        if node_name is None:
            missing.append(decision.fqn)
            continue
        names.append(node_name)
    if missing:
        raise KeyError(f"demoted tensors have no ONNX binding, so they cannot be written to the NPI file: {missing}")
    return list(dict.fromkeys(names))


def write_npi(
    path: Union[str, Path],
    decisions: Sequence[Decision],
    binding: Dict[str, str],
    policy: PrecisionPolicy,
) -> str:
    """Write the ``node_precision_info`` YAML and return its path.

    Logs a warning when the key is one no checked-in file uses (``BF16NodeInstanceNames``): the
    key is derived from the requested fallback and is unproven against the compiler, so a
    rejection should be diagnosable from the log rather than mysterious.

    Logs a warning when the list is empty rather than raising -- "nothing needs demoting" is a
    legitimate outcome, but it is also what a mis-scoped run looks like, so it must be visible.
    """
    node_names = demoted_node_names(decisions, binding)

    if not policy.npi_key_is_proven:
        logger.warning(
            "Emitting %s, which no checked-in node_precision_info file uses. This key is derived "
            "from fallback=%s and is unproven against the compiler; if compilation rejects the "
            "file, this is the first thing to check.",
            policy.npi_key,
            policy.fallback.value,
        )
    if not node_names:
        logger.warning(
            "No tensors were demoted at precision=%s, so %s is empty and compiling with it "
            "changes nothing. Every candidate reconstructed better than a same-shape gaussian by "
            "at least the noise_ratio_tau=%s margin.",
            policy.precision_label,
            policy.npi_key,
            policy.noise_ratio_tau,
        )

    path = Path(path)
    with open(path, "w") as handle:
        yaml.safe_dump({policy.npi_key: node_names}, handle, sort_keys=False)
    return str(path)


def write_manifest(
    path: Union[str, Path],
    decisions: Sequence[Decision],
    binding: Dict[str, str],
    policy: PrecisionPolicy,
) -> str:
    """Write the JSON audit sidecar and return its path."""
    demoted = [decision for decision in decisions if decision.keep_in_fallback]
    payload = {
        "policy": {
            "precision": policy.precision_label,
            "fallback": policy.fallback.value,
            "noise_ratio_tau": policy.noise_ratio_tau,
            "reconstruction_tau": policy.reconstruction_tau,
            "worst_block_tau": policy.worst_block_tau,
            "outlier_veto_ratio": policy.outlier_veto_ratio,
            "npi_key": policy.npi_key,
            "npi_key_is_proven": policy.npi_key_is_proven,
        },
        "numerics": {
            "lut_digest": lut_digest(),
            # Weights are decompressed to the fallback precision before the multiply on QAIC, so
            # activations are never quantized. Recorded because it is the assumption the whole
            # error model rests on, and it does not hold on two-sided-quantization hardware.
            "quantization_scope": "weight_only",
        },
        "summary": {
            "candidates": len(decisions),
            "demoted": len(demoted),
            "demoted_nodes": len(demoted_node_names(decisions, binding)),
            "reasons": _count_reasons(decisions),
        },
        "tensors": [
            {
                "fqn": decision.fqn,
                "node": binding.get(decision.fqn),
                "keep_in_fallback": decision.keep_in_fallback,
                "reason": decision.reason,
                "relative_error": decision.relative_error,
                "noise_ratio": decision.noise_ratio,
                "worst_block_error": decision.worst_block_error,
                "collapsed_fraction": decision.collapsed_fraction,
                "outlier_ratio": decision.outlier_ratio,
                "sensitivity": decision.sensitivity,
                "hessian": decision.hessian_label,
            }
            for decision in decisions
        ],
    }

    path = Path(path)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return str(path)


def _count_reasons(decisions: Sequence[Decision]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for decision in decisions:
        counts[decision.reason] = counts.get(decision.reason, 0) + 1
    return counts
