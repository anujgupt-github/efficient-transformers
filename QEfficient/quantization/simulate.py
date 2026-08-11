# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""``simulate_numerics``: the single entry point from a bad low-precision run to a fallback list.

The workflow: a model is onboarded, run as ``fp16 + mxfp6-matmul``, and the output is bad. The
user turns on ``simulate_numerics``, names the matmul precision and the fallback, and gets back a
``node_precision_info`` YAML naming the ONNX nodes that must stay in the fallback precision.

The whole flow lives here rather than spread through ``modeling_auto.py``, so the ordering
constraint is visible in one place: candidates come from the live torch model (weights must not be
offloaded yet), bindings come from the exported ONNX graph (so export must have happened), and
calibration -- when requested -- runs on the torch model before either.

Without a calibration stream the run is still complete: the reconstruction gate is weight-only,
which on QAIC is the entire error model, and needs no data. Calibration adds the outlier veto and
replaces the reconstruction bound with a measured Hessian score.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import onnx
import torch
from torch import nn

from QEfficient.quantization.binding import NodeBinding, bind, live_fqns, output_names
from QEfficient.quantization.calibration import ObserverSession
from QEfficient.quantization.candidates import WeightCandidate
from QEfficient.quantization.hessian import sensitivity
from QEfficient.quantization.manifest import write_manifest, write_npi
from QEfficient.quantization.policy import Decision, PrecisionPolicy, decide
from QEfficient.quantization.reconstruction import (
    dequantize,
    reconstruction_report,
)

logger = logging.getLogger(__name__)

# qaic_config sub-dict keys. Anything else raises, so a typo does not silently disable a threshold
# the user believed they had set.
_CONFIG_KEYS = frozenset(
    {
        "precision",
        "fallback",
        "fp8_block_shape",
        "noise_ratio_tau",
        "reconstruction_tau",
        "worst_block_tau",
        "outlier_veto_ratio",
        "hessian_budget_bytes",
        "calibration_prompts",
        "calibration_seq_len",
    }
)

# Calibration prompt length. Long enough that a decoder layer sees a non-degenerate activation
# covariance (the Hessian is rank-limited by token count), short enough to run on CPU.
DEFAULT_CALIBRATION_SEQ_LEN = 32


@dataclass(frozen=True)
class SimulateNumericsConfig:
    """Parsed ``qaic_config["simulate_numerics"]``."""

    policy: PrecisionPolicy
    calibration_prompts: Optional[Tuple[str, ...]] = None
    calibration_seq_len: int = DEFAULT_CALIBRATION_SEQ_LEN

    @classmethod
    def from_qaic_config(cls, config: Any) -> "SimulateNumericsConfig":
        """Parse and validate the ``simulate_numerics`` sub-dict.

        Raises:
            ValueError: on a non-dict, a missing ``precision``/``fallback``, or an unknown key.
        """
        if not isinstance(config, dict):
            raise ValueError(
                f"qaic_config['simulate_numerics'] must be a dict with at least 'precision' and "
                f"'fallback', got {type(config).__name__}"
            )
        unknown = sorted(set(config) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"Unknown simulate_numerics key(s) {unknown}. Available: {sorted(_CONFIG_KEYS)}")
        for required in ("precision", "fallback"):
            if required not in config:
                raise ValueError(
                    f"simulate_numerics requires '{required}'. Give the matmul precision and the "
                    "precision a demoted matmul should keep running in, e.g. "
                    "{'precision': 'mxfp6_e2m3', 'fallback': 'float16'}"
                )

        thresholds = {
            key: config[key]
            for key in (
                "noise_ratio_tau",
                "reconstruction_tau",
                "worst_block_tau",
                "outlier_veto_ratio",
                "hessian_budget_bytes",
            )
            if key in config
        }
        return cls(
            policy=PrecisionPolicy.build(
                precision=config["precision"],
                fallback=config["fallback"],
                fp8_block_shape=config.get("fp8_block_shape"),
                **thresholds,
            ),
            calibration_prompts=_parse_calibration_prompts(config.get("calibration_prompts")),
            calibration_seq_len=int(config.get("calibration_seq_len", DEFAULT_CALIBRATION_SEQ_LEN)),
        )


def _parse_calibration_prompts(prompts: Any) -> Optional[Tuple[str, ...]]:
    """Normalize ``calibration_prompts`` to a tuple, accepting a path to a prompts file.

    Absent, the run is still complete on the weight-only reconstruction gate; given, it enables the
    outlier veto and the measured Hessian score. Kept a tuple because the config is frozen and
    hashable.
    """
    if prompts is None:
        return None
    if isinstance(prompts, str):
        path = Path(prompts)
        if not path.is_file():
            raise ValueError(
                f"calibration_prompts={prompts!r} is neither a readable file nor a list of prompts. "
                "Pass a path to a newline-separated prompts file, or a list of strings."
            )
        lines = tuple(line.strip() for line in path.read_text().splitlines() if line.strip())
        if not lines:
            raise ValueError(f"calibration_prompts file {prompts} contains no non-empty lines.")
        return lines
    if isinstance(prompts, (list, tuple)) and all(isinstance(prompt, str) for prompt in prompts):
        if not prompts:
            raise ValueError("calibration_prompts is empty; omit the key to score without calibration.")
        return tuple(prompts)
    raise ValueError(
        f"calibration_prompts must be a list of strings or a path to a prompts file, got {type(prompts).__name__}"
    )


def score_candidate(
    candidate: WeightCandidate,
    policy: PrecisionPolicy,
    observation=None,
) -> Decision:
    """Reach a verdict for one candidate from the reconstruction test, refined by observation.

    An expert stack is scored over its worst expert and demoted whole: the stack is one ONNX node,
    so a per-expert verdict has nowhere to go in an NPI file. Taking the worst rather than the mean
    is the conservative direction, and it is also the honest one -- an expert whose weights do not
    survive the round trip is not rescued by its neighbours that do.

    Anything the reconstruction test raises on -- an all-zero weight -- becomes ``unmeasurable``,
    which keeps the tensor in the fallback.
    """
    worst_report = None
    try:
        for index in range(candidate.num_experts):
            report = reconstruction_report(candidate.expert_slice(index), policy.precision)
            if worst_report is None or report.relative_error > worst_report.relative_error:
                worst_report = report
    except ValueError as failure:
        logger.debug("%s: unmeasurable reconstruction (%s)", candidate.fqn, failure)
        worst_report = None

    outlier_stats = None
    sensitivity_score = None
    hessian_label = None
    if observation is not None and observation.hessian is not None:
        outlier_stats = observation.outlier_stats
        hessian_label = observation.hessian.spec.label
        sensitivity_score = _worst_sensitivity(candidate, policy, observation.hessian)

    return decide(
        fqn=candidate.fqn,
        policy=policy,
        report=worst_report,
        outlier_stats=outlier_stats,
        sensitivity_score=sensitivity_score,
        hessian_label=hessian_label,
    )


def _worst_sensitivity(candidate: WeightCandidate, policy: PrecisionPolicy, accumulator) -> Optional[float]:
    """Largest ``s_L`` over the candidate's experts, or ``None`` if it is undefined.

    Recorded for the manifest rather than used as a gate: the reconstruction test is the primary
    metric, and ``s_L`` is the refinement that says whether the bound was loose for this layer.
    """
    worst = None
    for index in range(candidate.num_experts):
        weight = candidate.expert_slice(index)
        try:
            score = sensitivity(weight, dequantize(weight, policy.precision), accumulator)
        except ValueError:
            continue
        worst = score if worst is None else max(worst, score)
    return worst


def calibrate(
    model: nn.Module,
    candidates: Sequence[WeightCandidate],
    policy: PrecisionPolicy,
    batches: Iterable[Dict[str, Any]],
    forward: Optional[Callable[[nn.Module, Any], Any]] = None,
) -> Dict[str, Any]:
    """Run the calibration stream through ``model`` with observers attached.

    ``batches`` yields kwargs dicts for ``model(**batch)``. ``forward`` overrides how a batch is
    applied, for wrappers whose call signature differs. Returns the per-FQN observations, or an
    empty dict if the stream was empty -- in which case scoring proceeds on the reconstruction
    gate alone.
    """
    with ObserverSession(model, candidates, policy) as session:
        if session.unhooked_fqns:
            logger.warning(
                "%d candidate(s) had no locatable owning module and will be scored without activation evidence: %s",
                len(session.unhooked_fqns),
                session.unhooked_fqns,
            )
        seen = 0
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                for batch in batches:
                    if forward is not None:
                        forward(model, batch)
                    else:
                        model(**batch)
                    seen += 1
        finally:
            model.train(was_training)

        if seen == 0:
            logger.warning(
                "Calibration stream was empty; scoring falls back to the weight-only "
                "reconstruction test, which needs no activations but cannot apply the outlier veto."
            )
            return {}
        return session.results()


def simulate(
    model: nn.Module,
    onnx_path: Union[str, Path],
    config: SimulateNumericsConfig,
    batches: Optional[Iterable[Dict[str, Any]]] = None,
    forward: Optional[Callable[[nn.Module, Any], Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, str]:
    """Score every candidate tensor and write the NPI YAML plus its manifest.

    Args:
        model: The live torch model, post-QEff-transforms, weights **not** offloaded. Scoring
            reads weight values, so an offloaded (meta-device) model cannot be scored.
        onnx_path: The exported artifact whose node names the YAML must use.
        config: Parsed ``simulate_numerics`` settings.
        batches: Optional calibration stream. Omitted, the run uses the reconstruction test only.
        forward: Optional custom application of a batch to the model.
        output_dir: Where the artifacts land. Defaults to the ONNX file's directory.

    Returns:
        ``(npi_path, manifest_path)``.

    Raises:
        ValueError: if no scorable candidate survives, or if any candidate cannot be bound to an
            ONNX node. Both would otherwise produce a YAML that silently demotes nothing.
    """
    onnx_path = Path(onnx_path)
    graph = onnx.load(str(onnx_path), load_external_data=False)

    parameters = {fqn: parameter for fqn, parameter in model.named_parameters() if parameter.ndim in (2, 3)}
    live = live_fqns(graph, parameters)
    if not live:
        raise ValueError(
            f"No 2-D or 3-D parameter of the model appears in {onnx_path.name}. The graph does not "
            "correspond to this model, so no precision decision can be bound to it."
        )

    # Binding first: it reports the contracted axis observed from the graph, which is what makes a
    # square weight decidable. resolve_contract_dim correctly refuses to choose between the two
    # axes of a (64, 64) tensor, and q_proj/o_proj are square in most attention blocks -- so the
    # axis is taken from the export graph, which is what that refusal instructs a caller to do.
    bindings = bind(graph, live)
    candidates = _candidates_from_bindings(parameters, bindings)
    if not candidates:
        raise ValueError("No scorable weight tensors were enumerated; there is nothing to decide about.")

    _reject_offloaded(candidates)

    observations = {}
    if batches is not None:
        observations = calibrate(model, candidates, config.policy, batches, forward)

    decisions = [score_candidate(candidate, config.policy, observations.get(candidate.fqn)) for candidate in candidates]
    binding = output_names(bindings)

    directory = Path(output_dir) if output_dir is not None else onnx_path.parent
    stem = f"{onnx_path.stem}_simulate_numerics"
    npi_path = write_npi(directory / f"{stem}_npi.yaml", decisions, binding, config.policy)
    manifest_path = write_manifest(directory / f"{stem}_manifest.json", decisions, binding, config.policy)

    demoted = sum(decision.keep_in_fallback for decision in decisions)
    logger.info(
        "simulate_numerics: precision=%s fallback=%s -> %d of %d tensors kept in fallback; %s",
        config.policy.precision_label,
        config.policy.fallback.value,
        demoted,
        len(decisions),
        npi_path,
    )
    return npi_path, manifest_path


def _candidates_from_bindings(
    parameters: Dict[str, torch.Tensor],
    bindings: Dict[str, NodeBinding],
) -> List[WeightCandidate]:
    """Build candidates using the contracted axis the export graph reports.

    Preserves ``named_parameters()`` order so the emitted file is reproducible. The alternative --
    :func:`~QEfficient.quantization.candidates.enumerate_candidates` with observed widths -- cannot
    resolve a square weight, and refuses to guess; this path supplies the axis that refusal asks
    for. The expert axis of a 3-D stack is axis 0, which is the layout ``torch.bmm`` requires and
    the only one the wrappers produce.
    """
    candidates = []
    for fqn, parameter in parameters.items():
        binding = bindings.get(fqn)
        if binding is None:
            continue
        rank = parameter.ndim
        candidates.append(
            WeightCandidate(
                fqn=fqn,
                parameter=parameter,
                contract_dim=binding.contract_dim % rank,
                group_axis=0 if rank == 3 else None,
            )
        )
    return candidates


def _reject_offloaded(candidates: Sequence[WeightCandidate]) -> None:
    """Fail early if weights were offloaded to meta, rather than deep inside a norm computation."""
    offloaded = [candidate.fqn for candidate in candidates if candidate.parameter.is_meta]
    if offloaded:
        raise ValueError(
            f"{len(offloaded)} candidate tensor(s) are on the meta device, so their values cannot "
            f"be scored (first few: {offloaded[:5]}). simulate_numerics needs live weights: pass "
            "offload_pt_weights=False to export/compile."
        )
