# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""The precision/fallback pair the user asks for, and the rule that turns evidence into a verdict.

The workflow this serves: a model runs as ``fp16 + mxfp6-matmul`` and the output is bad. The user
names the matmul precision they want (``mxfp6_e2m3``, or an FP8 scheme) and the fallback the
hardware runs everything else in (``float16`` on current parts, ``bfloat16`` on newer ones), and
the harness answers which matmuls must stay in the fallback.

Two rules, in priority order, and only rules that have measurement behind them:

1. **Reconstruction gate** (:mod:`QEfficient.quantization.reconstruction`). Weight-only, no
   calibration needed, and on QAIC it is the whole error model -- weights are decompressed to the
   fallback precision before the multiply, so a round trip that reproduces the tensor introduces
   no error the matmul can see. This is the "functionality first" gate: it is what is available
   the moment the model loads. The discriminating threshold is ``noise_ratio_tau``, on the error
   measured *relative to a same-shape gaussian*, because an absolute error level does not transfer
   between models: on the published ``zai-org/GLM-5.2-FP8`` checkpoint the ratio separates the
   authors' own ``modules_to_not_convert`` list from the matmuls they converted under a single
   threshold in both FP8 and MXFP6 numerics, where the absolute gaps sit in two different places
   and both far below the default absolute tau.
2. **Outlier veto** (:mod:`QEfficient.quantization.outlier`), when calibration ran. Activation
   outliers are the one mechanism a weight statistic provably cannot see, and the one that
   discriminates by bit width: at a 20x channel outlier, 47.4% of a 32-element block's neighbours
   flush to zero in MXFP4 against 14.4% in MXFP6.

The Hessian score (:mod:`QEfficient.quantization.hessian`) refines rule 1 when calibration data
exists -- it replaces the ``||X|| ||dW||`` bound with the measured curvature -- but it is not
required for a verdict, which is why a policy is usable with no calibration stream at all.

There is deliberately **no name-based rule**. A published exclusion list such as
``nvidia/Qwen3.5-397B-A17B-NVFP4``'s 184-entry ``ignore`` list is structural (whole layer classes
plus ``lm_head``, 1.7% of parameters) and produced for two-sided-quantization hardware; encoding
it as a prior would make the harness agree with a decision it did not measure.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

from QEfficient.quantization.formats import FORMATS, MXFormat, get_format
from QEfficient.quantization.fp8 import FP8Granularity, FP8Spec
from QEfficient.quantization.outlier import DEFAULT_OUTLIER_VETO_RATIO, OutlierStats
from QEfficient.quantization.reconstruction import (
    DEFAULT_NOISE_RATIO_TAU,
    DEFAULT_RECONSTRUCTION_TAU,
    DEFAULT_WORST_BLOCK_TAU,
    QuantSpec,
    ReconstructionReport,
)

# Default Hessian memory ceiling per accumulator, 256 MB. Holds a full Hessian to n=8192 and
# degrades to blockdiag above that; see QEfficient.quantization.hessian.select_mode.
DEFAULT_HESSIAN_BUDGET_BYTES = 256 * 1024 * 1024


class Fallback(str, Enum):
    """The precision a demoted matmul keeps running in. Value is a torch dtype name."""

    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"


# node_precision_info key per fallback. FP16NodeInstanceNames is used by nine checked-in YAML
# files; BF16NodeInstanceNames appears in none, so it is unproven against the compiler and
# emitting it warns.
_NPI_KEYS = {
    Fallback.FLOAT16: "FP16NodeInstanceNames",
    Fallback.BFLOAT16: "BF16NodeInstanceNames",
}

_PROVEN_NPI_KEYS = frozenset({"FP16NodeInstanceNames", "FP32NodeInstanceNames"})


def resolve_precision(precision: Union[str, QuantSpec], fp8_block_shape: Optional[tuple] = None) -> QuantSpec:
    """Resolve a user-facing precision name to the spec that simulates it.

    Accepts an already-built :class:`MXFormat`/:class:`FP8Spec` unchanged. String names are the
    MX registry keys (``mxfp6_e2m3``, ``mxfp4_e2m1``, ...) plus the FP8 schemes
    ``fp8_e4m3_tensor``, ``fp8_e4m3_channel``, and ``fp8_e4m3_block2d``.

    FP8 is resolved here rather than through :func:`~QEfficient.quantization.formats.get_format`
    because it is not block-scaled: routing it through the MX path would overstate its error and
    report FP8 as worse than MXFP6, which is measurably backwards.

    Raises:
        KeyError: listing the available names, so a typo fails immediately instead of silently
            selecting a default precision.
    """
    if isinstance(precision, (MXFormat, FP8Spec)):
        return precision

    fp8_granularities = {f"fp8_e4m3_{member.value}": member for member in FP8Granularity}
    granularity = fp8_granularities.get(precision)
    if granularity is not None:
        if granularity is FP8Granularity.BLOCK2D:
            if fp8_block_shape is None:
                raise ValueError(
                    "fp8_e4m3_block2d requires fp8_block_shape, e.g. (128, 128), matching the "
                    "checkpoint's weight_block_size"
                )
            return FP8Spec(granularity, tuple(fp8_block_shape))
        if fp8_block_shape is not None:
            raise ValueError(f"{precision} takes no fp8_block_shape, got {fp8_block_shape}")
        return FP8Spec(granularity)

    try:
        return get_format(precision)
    except KeyError:
        raise KeyError(
            f"Unknown precision {precision!r}. Available: {sorted(list(fp8_granularities) + list(FORMATS))}"
        ) from None


def spec_label(spec: QuantSpec) -> str:
    """Manifest-facing name for either quantizer family."""
    return spec.label if isinstance(spec, FP8Spec) else spec.name


@dataclass(frozen=True)
class PrecisionPolicy:
    """What the user asked for, plus the thresholds a verdict is reached against.

    ``precision`` is the low-precision matmul target; ``fallback`` is what a demoted matmul keeps
    running in, and on QAIC also what every converted weight is decompressed *to* before the
    multiply.
    """

    precision: QuantSpec
    fallback: Fallback
    noise_ratio_tau: float = DEFAULT_NOISE_RATIO_TAU
    reconstruction_tau: float = DEFAULT_RECONSTRUCTION_TAU
    worst_block_tau: float = DEFAULT_WORST_BLOCK_TAU
    outlier_veto_ratio: float = DEFAULT_OUTLIER_VETO_RATIO
    hessian_budget_bytes: int = DEFAULT_HESSIAN_BUDGET_BYTES

    def __post_init__(self):
        for name in ("noise_ratio_tau", "reconstruction_tau", "worst_block_tau", "outlier_veto_ratio"):
            value = getattr(self, name)
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.hessian_budget_bytes <= 0:
            raise ValueError(f"hessian_budget_bytes must be positive, got {self.hessian_budget_bytes}")

    @classmethod
    def build(
        cls,
        precision: Union[str, QuantSpec],
        fallback: Union[str, Fallback],
        fp8_block_shape: Optional[tuple] = None,
        **thresholds,
    ) -> "PrecisionPolicy":
        """Build from user-facing strings, validating both names up front."""
        try:
            resolved_fallback = Fallback(fallback)
        except ValueError:
            raise ValueError(
                f"Unknown fallback {fallback!r}. Available: {[member.value for member in Fallback]}"
            ) from None
        return cls(
            precision=resolve_precision(precision, fp8_block_shape),
            fallback=resolved_fallback,
            **thresholds,
        )

    @property
    def precision_label(self) -> str:
        return spec_label(self.precision)

    @property
    def npi_key(self) -> str:
        """The ``node_precision_info`` key demoted nodes are listed under."""
        return _NPI_KEYS[self.fallback]

    @property
    def npi_key_is_proven(self) -> bool:
        """Whether this key appears in a checked-in NPI file the compiler already accepts."""
        return self.npi_key in _PROVEN_NPI_KEYS


@dataclass(frozen=True)
class Decision:
    """The verdict for one candidate tensor, with the evidence that produced it.

    Every field a reviewer needs to disagree with the outcome is kept, which is the point: the
    harness's job is to make a precision decision auditable, not merely to emit a list.
    """

    fqn: str
    keep_in_fallback: bool
    reason: str
    relative_error: Optional[float] = None
    noise_ratio: Optional[float] = None
    worst_block_error: Optional[float] = None
    collapsed_fraction: Optional[float] = None
    outlier_ratio: Optional[float] = None
    sensitivity: Optional[float] = None
    hessian_label: Optional[str] = None


def decide(
    fqn: str,
    policy: PrecisionPolicy,
    report: Optional[ReconstructionReport] = None,
    outlier_stats: Optional[OutlierStats] = None,
    sensitivity_score: Optional[float] = None,
    hessian_label: Optional[str] = None,
) -> Decision:
    """Reach a verdict for one tensor from whatever evidence was collected.

    ``report`` absent means the tensor could not be measured at all -- an all-zero weight, or a
    round trip that raised. That is reported as ``unmeasurable`` and kept in the fallback, the
    conservative direction: a tensor nobody could score must not be silently converted.

    ``outlier_stats`` absent simply means calibration did not run; the reconstruction gate alone
    still yields a verdict.
    """
    common = dict(
        relative_error=None if report is None else report.relative_error,
        noise_ratio=None if report is None else report.noise_ratio,
        worst_block_error=None if report is None else report.worst_block_error,
        collapsed_fraction=None if report is None else report.collapsed_fraction,
        outlier_ratio=None if outlier_stats is None else outlier_stats.ratio,
        sensitivity=sensitivity_score,
        hessian_label=hessian_label,
    )

    if report is None:
        return Decision(fqn=fqn, keep_in_fallback=True, reason="unmeasurable", **common)

    if outlier_stats is not None and outlier_stats.vetoes(policy.outlier_veto_ratio):
        return Decision(fqn=fqn, keep_in_fallback=True, reason="outlier_veto", **common)

    # The absolute bound is checked before the ratio, though the ratio is the discriminating
    # gate. A format too coarse for the model *at all* fails absolutely, and reporting that as
    # "incompressible" would misattribute it: at MXFP4 on GLM-5.2-FP8 every tensor exceeds the
    # absolute tau, and the ratio ordering there is not merely weak but inverted, because a
    # 4-bit grid interacts with distribution shape and gaussian stops being a valid baseline.
    # Testing absolutely first means that case reports the reason that actually applies.
    if report.relative_error > policy.reconstruction_tau:
        return Decision(fqn=fqn, keep_in_fallback=True, reason="reconstruction_error", **common)

    if report.noise_ratio > policy.noise_ratio_tau:
        return Decision(fqn=fqn, keep_in_fallback=True, reason="incompressible", **common)

    if report.worst_block_error > policy.worst_block_tau:
        return Decision(fqn=fqn, keep_in_fallback=True, reason="worst_block_error", **common)

    return Decision(fqn=fqn, keep_in_fallback=False, reason="reconstructs", **common)
