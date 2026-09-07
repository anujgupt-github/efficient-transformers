# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Which weights to read at source precision when every shard has been compressed to MX.

**Where this sits.** A loader converts the safetensors shards to MXFP6/MXFP4 once, at download
time. *Every* target tensor is compressed, so both a compressed shard and the original shard exist
on disk. This module decides which tensors ``weight_spec.json`` should point back at the original
shard; everything else points at the compressed one. Exclusion is therefore a pointer choice made
at compile time, not a re-conversion, and a list can be revised without touching the shards.

**How it is driven.** The loader pushes each source tensor into :class:`ExclusionListBuilder` as it
converts it -- one tensor is already in hand at that moment, which is the only point in the pipeline
that holds both the original and its reconstruction at O(1) memory, with no model instantiated and
no forward pass. :func:`scan_checkpoint` is the same thing for a checkpoint already on disk.

**What the score does.** ``dequantize(quantize(W))`` against ``W`` is the entire error a converted
matmul introduces on QAIC, where weights are decompressed to the fallback precision before the
multiply and activations are never quantized. It **orders** tensors and yields **no** absolute
threshold: measured at MXFP6, ``noise_ratio`` reaches AUC 0.62 against
``Qwen/Qwen3.5-397B-A17B-FP8``'s published ``modules_to_not_convert`` and 0.91 against the
structural convention ``gpt-oss`` and ``Kimi-K2.5`` share, and no value of any statistic separates
either partition. A block-scaled format's relative error is set by mantissa width, so every
continuous weight distribution lands within a few percent of the same value.

So the control here is a **byte budget** rather than a threshold, which is also the real cost: an
excluded tensor is fetched at source width instead of MX width, and nothing else about it changes.
``min_noise_ratio`` is the floor that stops a healthy model from spending its budget anyway.

**Encoder convention.** Scoring uses the OCP Microscaling rule in
:mod:`QEfficient.quantization.formats`, shared exponent ``floor(log2(block_absmax)) - emax``. The
phase-1 conversion spec circulated for Gerrit 320277 uses ``frexp(block_absmax)[1] - 2`` instead,
one binade larger for E2M3 and scale byte 125 rather than 127 on an all-zero block. The two do not
produce the same error; a list built here is only valid for a converter that encodes the OCP way.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple, Union

import torch
from safetensors import safe_open

from QEfficient.quantization.formats import lut_digest
from QEfficient.quantization.policy import PrecisionPolicy
from QEfficient.quantization.reconstruction import reconstruction_report

logger = logging.getLogger(__name__)

# Fraction of observed weight bytes allowed to stay at source precision. 3% is the order the
# published lists occupy once their norms and biases are set aside, and it is a starting point
# rather than a validated setting -- the budget is what a caller is expected to tune.
DEFAULT_BYTE_BUDGET = 0.03

# A tensor scoring below this reconstructs better than same-shape gaussian noise, meaning the
# format found structure to exploit, and is never excluded however much budget is left. Zero
# disables the floor and lets the ranking alone spend the budget.
DEFAULT_MIN_NOISE_RATIO = 1.0

# Rank 2 is a projection, rank 3 a stacked expert block; the last axis is the contracted one in
# both, which is what the MX layout blocks along. Rank 1 is a bias or a norm scale, which no
# converter targets.
_SCORABLE_RANKS = (2, 3)

# An already-quantized tensor stores codes, not values, so a round trip against it measures the
# wrong thing. Measured: FP8 E4M3 and MXFP6 E2M3 both carry 3 mantissa bits, so FP8-stored weights
# score 0.95 where the same weights in bfloat16 score 1.00 -- a difference with no relation to
# sensitivity. Only float storage is scorable.
_SCORABLE_DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)

_INDEX_FILENAME = "model.safetensors.index.json"
_SINGLE_FILENAME = "model.safetensors"


@dataclass(frozen=True)
class TensorScore:
    """One tensor's reconstruction score and what excluding it would cost.

    ``noise_ratio`` is ``None`` when the tensor could not be scored at all -- an all-zero weight,
    where every relative statistic is 0/0. Such a tensor is excluded first rather than reported as
    a perfect reconstruction.
    """

    name: str
    num_bytes: int
    noise_ratio: Optional[float]


@dataclass(frozen=True)
class ExclusionList:
    """The tensors to read from the original shards, and the evidence behind that.

    ``numerics`` is recorded because the list is only valid for the encoder that produced it: a
    converter using a different shared-exponent rule reconstructs differently, so a stale
    ``lut_digest`` means the scores no longer describe the shards on disk.
    """

    exclude: FrozenSet[str]
    precision: str
    fallback: str
    lut_digest: str
    byte_budget: float
    min_noise_ratio: float
    observed: int
    excluded_bytes: int
    observed_bytes: int

    def excludes(self, name: str) -> bool:
        return name in self.exclude

    @property
    def excluded_fraction(self) -> float:
        return self.excluded_bytes / self.observed_bytes if self.observed_bytes else 0.0

    def to_dict(self) -> Dict[str, object]:
        """Serializable form, with ``exclude`` sorted so two runs produce identical bytes."""
        return {
            "exclude": sorted(self.exclude),
            "numerics": {
                "precision": self.precision,
                "fallback": self.fallback,
                "lut_digest": self.lut_digest,
                "scale_convention": "ocp_mx_v1.0",
                "quantization_scope": "weight_only",
            },
            "selection": {
                "byte_budget": self.byte_budget,
                "min_noise_ratio": self.min_noise_ratio,
                "observed": self.observed,
                "excluded_bytes": self.excluded_bytes,
                "observed_bytes": self.observed_bytes,
            },
        }

    def save(self, path: Union[str, Path]) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")
        return str(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExclusionList":
        """Read a list back, warning if the encoder has changed since it was written.

        A different shared-exponent rule reconstructs differently, so the scores behind a list with
        a stale digest no longer describe the shards the converter produced.
        """
        with open(path) as handle:
            payload = json.load(handle)
        numerics, selection = payload["numerics"], payload["selection"]
        if numerics["lut_digest"] != lut_digest():
            logger.warning(
                "%s was built against lut_digest %s but this build encodes %s. The scores behind "
                "it were measured with a different quantizer.",
                path,
                numerics["lut_digest"],
                lut_digest(),
            )
        return cls(
            exclude=frozenset(payload["exclude"]),
            precision=numerics["precision"],
            fallback=numerics["fallback"],
            lut_digest=numerics["lut_digest"],
            byte_budget=selection["byte_budget"],
            min_noise_ratio=selection["min_noise_ratio"],
            observed=selection["observed"],
            excluded_bytes=selection["excluded_bytes"],
            observed_bytes=selection["observed_bytes"],
        )


class ExclusionListBuilder:
    """Scores tensors as a converter hands them over, then selects the list under a byte budget.

    Selection is deferred to :meth:`build` because a byte budget is global: spent shard by shard it
    would be exhausted on whichever shard happened to be converted first. Only one float and one
    name are retained per tensor, so a 200k-tensor checkpoint costs a few MB of state while peak
    memory stays bounded by the largest single tensor.

    The policy supplies the precision and fallback; its thresholds are not used, since the measured
    result is that no absolute threshold separates a published partition.
    """

    def __init__(
        self,
        policy: PrecisionPolicy,
        byte_budget: float = DEFAULT_BYTE_BUDGET,
        min_noise_ratio: float = DEFAULT_MIN_NOISE_RATIO,
    ):
        if not 0.0 <= byte_budget <= 1.0:
            raise ValueError(f"byte_budget is a fraction of observed weight bytes, got {byte_budget}")
        if min_noise_ratio < 0.0:
            raise ValueError(f"min_noise_ratio must be non-negative, got {min_noise_ratio}")
        self.policy = policy
        self.byte_budget = byte_budget
        self.min_noise_ratio = min_noise_ratio
        self._scores: List[TensorScore] = []

    def observe(self, name: str, weight: torch.Tensor) -> Optional[TensorScore]:
        """Score one tensor the converter is about to compress.

        Returns ``None``, and records nothing, for a tensor no conversion targets: rank 1, or
        storage that is not a float. The caller does not need to pre-filter, so a loader can push
        its whole stream through.
        """
        if weight.dtype not in _SCORABLE_DTYPES or weight.dim() not in _SCORABLE_RANKS:
            return None

        try:
            noise_ratio = reconstruction_report(weight, self.policy.precision).noise_ratio
        except ValueError:
            noise_ratio = None

        score = TensorScore(name, weight.numel() * weight.element_size(), noise_ratio)
        self._scores.append(score)
        return score

    @property
    def scores(self) -> Tuple[TensorScore, ...]:
        """Every score observed so far, for a caller that wants to threshold differently."""
        return tuple(self._scores)

    def build(self) -> ExclusionList:
        """Select the worst-reconstructing tensors that fit the budget."""
        observed_bytes = sum(score.num_bytes for score in self._scores)
        if not self._scores:
            logger.warning(
                "No tensor was scorable, so the exclusion list is empty. Every observed tensor was "
                "rank 1 or non-float storage; an already-quantized checkpoint is not a conversion "
                "input and cannot be scored."
            )

        budget = int(self.byte_budget * observed_bytes)
        # Unmeasurable first, then worst reconstruction first: a tensor nobody could score must not
        # be silently compressed.
        ranked = sorted(self._scores, key=lambda score: (score.noise_ratio is not None, -(score.noise_ratio or 0.0)))

        exclude: List[str] = []
        spent = 0
        for score in ranked:
            if score.noise_ratio is not None and score.noise_ratio < self.min_noise_ratio:
                break
            # A tensor too large for the remaining budget is skipped rather than ending selection,
            # so the budget still buys the smaller tensors below it in the ranking.
            if spent + score.num_bytes > budget:
                continue
            exclude.append(score.name)
            spent += score.num_bytes

        logger.info(
            "%s: %d of %d scored tensors excluded, %.2f%% of %.1f GB observed (budget %.2f%%, floor %.3f).",
            self.policy.precision_label,
            len(exclude),
            len(self._scores),
            100.0 * spent / observed_bytes if observed_bytes else 0.0,
            observed_bytes / 2**30,
            100.0 * self.byte_budget,
            self.min_noise_ratio,
        )
        return ExclusionList(
            exclude=frozenset(exclude),
            precision=self.policy.precision_label,
            fallback=self.policy.fallback.value,
            lut_digest=lut_digest(),
            byte_budget=self.byte_budget,
            min_noise_ratio=self.min_noise_ratio,
            observed=len(self._scores),
            excluded_bytes=spent,
            observed_bytes=observed_bytes,
        )


def shard_map(checkpoint_dir: Union[str, Path]) -> Dict[str, List[str]]:
    """Map shard filename to the tensor names it holds, both sorted for reproducibility.

    Reads ``model.safetensors.index.json`` when present, else falls back to a single
    ``model.safetensors``.

    Raises:
        FileNotFoundError: if the directory holds neither, which is what a ``.bin``-only checkpoint
            looks like.
    """
    directory = Path(checkpoint_dir)
    index_path = directory / _INDEX_FILENAME
    if index_path.is_file():
        with open(index_path) as handle:
            weight_map = json.load(handle)["weight_map"]
        grouped: Dict[str, List[str]] = {}
        for name, shard in weight_map.items():
            grouped.setdefault(shard, []).append(name)
        return {shard: sorted(names) for shard, names in sorted(grouped.items())}

    if (directory / _SINGLE_FILENAME).is_file():
        with safe_open(directory / _SINGLE_FILENAME, framework="pt") as handle:
            return {_SINGLE_FILENAME: sorted(handle.keys())}

    raise FileNotFoundError(f"{directory} has neither {_INDEX_FILENAME} nor {_SINGLE_FILENAME}")


def iter_safetensors(
    checkpoint_dir: Union[str, Path],
    name_filter: Optional[Callable[[str], bool]] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` from a checkpoint, one live tensor at a time.

    Each shard is opened once. ``name_filter`` is applied before any tensor data is read, so a
    filtered-out tensor costs nothing.
    """
    directory = Path(checkpoint_dir)
    for shard, names in shard_map(directory).items():
        selected = [name for name in names if name_filter is None or name_filter(name)]
        if not selected:
            continue
        with safe_open(directory / shard, framework="pt") as handle:
            for name in selected:
                yield name, handle.get_tensor(name)


def scan_checkpoint(
    checkpoint_dir: Union[str, Path],
    policy: PrecisionPolicy,
    name_filter: Optional[Callable[[str], bool]] = None,
    byte_budget: float = DEFAULT_BYTE_BUDGET,
    min_noise_ratio: float = DEFAULT_MIN_NOISE_RATIO,
) -> ExclusionList:
    """Build an exclusion list for a checkpoint on disk, for callers with no converter to hook.

    Equivalent to pushing every tensor through :class:`ExclusionListBuilder`. ``name_filter``
    narrows what is scored -- a layer prefix is usually enough to place a budget, since on
    GLM-4.5-Air a cut calibrated on layers 0-3 classified all 88 held-out tensors the same way.
    """
    builder = ExclusionListBuilder(policy, byte_budget, min_noise_ratio)
    for name, weight in iter_safetensors(checkpoint_dir, name_filter):
        builder.observe(name, weight)
    return builder.build()


def resolve_weight_sources(
    exclusion: ExclusionList,
    compressed: Mapping[str, str],
    original: Mapping[str, str],
) -> Dict[str, str]:
    """Map every tensor to the shard ``weight_spec.json`` should read it from.

    An excluded tensor resolves to its ``original`` shard, everything else to its ``compressed``
    one. Both arguments are tensor name to shard, which is the shape a safetensors index's
    ``weight_map`` already has.

    Raises:
        KeyError: if an excluded tensor has no original shard. Falling through to the compressed
            shard would drop the exclusion with no signal, which is the one failure that would
            look like the list working.
    """
    resolved: Dict[str, str] = {}
    for name, shard in compressed.items():
        if not exclusion.excludes(name):
            resolved[name] = shard
        elif name in original:
            resolved[name] = original[name]
        else:
            raise KeyError(f"{name} is excluded but absent from the original weight map")

    unknown = exclusion.exclude - set(compressed)
    if unknown:
        logger.warning(
            "%d excluded tensors are not in the compressed weight map, e.g. %s. The list was "
            "probably built for a different checkpoint or a different converter target set.",
            len(unknown),
            sorted(unknown)[0],
        )
    return resolved
