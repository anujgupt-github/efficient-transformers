# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Per-channel activation outlier ratio -- the veto the Hessian metric cannot supply.

:mod:`QEfficient.quantization.hessian` scores a layer by the *average* curvature of its
input distribution. That average is exactly what hides the failure mode MX block scaling
is most exposed to: a single activation channel two orders of magnitude larger than its
neighbours. Averaged over thousands of tokens and thousands of channels, one such channel
barely moves ``trace(W^T H W)``, so ``s_L`` stays below ``tau`` and the layer is marked
convertible -- while in the deployed kernel that channel sets the shared exponent for its
whole 32-element block and flushes the other 31 values toward zero.

Emergent per-channel outliers of exactly this kind are documented above roughly 6.7B
parameters in LLM.int8() (arXiv:2208.07339), and are the motivation for the migration
approach in SmoothQuant (arXiv:2211.10438). This module measures them directly:

    outlier_ratio = max_j ||X[:, j]||_inf / mean_j ||X[:, j]||_inf

A ratio near 1 means a flat channel profile. A ratio above ``outlier_veto_ratio``
(default 20.0, per LLM.int8()'s observed regime) fires decision-lattice rule 4 and forces
the tensor to BF16 regardless of its measured ``s_L``.

Two properties the callers rely on, both pinned by tests:

* The ratio is **scale-invariant**: it is a quotient of two quantities homogeneous of
  degree one in ``X``, so it does not depend on layer width or activation units. That is
  what allows one threshold across an entire model.
* It is accumulated **streaming and order-independent**: per-channel infinity norms
  combine by ``max``, which is associative and commutative, so unlike the Hessian this
  statistic is exactly reproducible under any batching of the same calibration stream.
"""

from dataclasses import dataclass

import torch

# LLM.int8() (arXiv:2208.07339) reports emergent outlier features roughly 20x the typical
# channel magnitude at the scales where INT8 degrades. Used as the veto threshold in the
# decision lattice rule 4.
DEFAULT_OUTLIER_VETO_RATIO = 20.0


@dataclass(frozen=True)
class OutlierStats:
    """Per-channel activation profile for one layer.

    Attributes:
        ratio: ``max`` over ``mean`` of per-channel infinity norms. 1.0 for a perfectly
            flat profile; grows with channel imbalance.
        max_abs: Largest absolute activation seen, i.e. ``max_j ||X[:, j]||_inf``.
        mean_abs: Mean of the per-channel infinity norms.
        argmax_channel: Index of the dominant channel, kept for human audit -- an outlier
            that lands on the same channel index across layers is a model property worth
            reporting, not noise.
        num_samples: Rows of ``X`` folded in, i.e. ``K``.
        num_channels: Layer input width ``n``.
    """

    ratio: float
    max_abs: float
    mean_abs: float
    argmax_channel: int
    num_samples: int
    num_channels: int

    def vetoes(self, threshold: float = DEFAULT_OUTLIER_VETO_RATIO) -> bool:
        """Whether this profile trips the force-BF16 veto (lattice rule 4)."""
        return self.ratio > threshold


class OutlierAccumulator:
    """Streaming per-channel infinity norm over a calibration stream.

    Memory is ``O(n)`` regardless of token count, so unlike the Hessian this statistic
    needs no mode ladder: it is always affordable, including on ``lm_head``.

    Usage is ``update(...)* -> stats()``. ``stats()`` may be called repeatedly and does
    not close the accumulator, which lets a caller watch the ratio converge and decide
    whether more calibration is warranted.
    """

    def __init__(self, num_channels: int):
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        self.num_channels = num_channels
        self._channel_max = torch.zeros(num_channels, dtype=torch.float32)
        self._num_samples = 0

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def update(self, activations: torch.Tensor) -> None:
        """Fold one batch of layer inputs into the running per-channel maxima.

        Args:
            activations: Any shape whose last axis is ``num_channels``; leading axes are
                flattened, so ``(batch, seq, n)`` and ``(batch * seq, n)`` are equivalent.
                Non-finite values are rejected rather than silently propagated -- a NaN
                would poison the max and mark every layer as an outlier layer.
        """
        if activations.ndim < 1 or activations.shape[-1] != self.num_channels:
            raise ValueError(
                f"expected activations with last dim {self.num_channels}, got shape {tuple(activations.shape)}"
            )

        flat = activations.reshape(-1, self.num_channels).to(torch.float32)
        if flat.shape[0] == 0:
            return
        if not torch.isfinite(flat).all():
            raise ValueError("activations contain NaN or Inf; a non-finite max would veto every layer")

        torch.maximum(self._channel_max, flat.abs().amax(dim=0), out=self._channel_max)
        self._num_samples += flat.shape[0]

    def stats(self) -> OutlierStats:
        """Summarize the profile seen so far.

        Raises:
            RuntimeError: if no samples were seen, or if every activation was exactly
                zero. Either would give a 0/0 ratio; returning a placeholder such as 1.0
                would read as "flat profile, safe to convert" on evidence that does not
                exist.
        """
        if self._num_samples == 0:
            raise RuntimeError("stats() with no samples; there is no profile to report")

        mean_abs = float(self._channel_max.mean())
        if mean_abs == 0.0:
            raise RuntimeError(
                "all activations were exactly zero; the outlier ratio is undefined. "
                "Report this layer as unmeasurable rather than as flat."
            )

        argmax_channel = int(torch.argmax(self._channel_max))
        max_abs = float(self._channel_max[argmax_channel])
        return OutlierStats(
            ratio=max_abs / mean_abs,
            max_abs=max_abs,
            mean_abs=mean_abs,
            argmax_channel=argmax_channel,
            num_samples=self._num_samples,
            num_channels=self.num_channels,
        )


def outlier_ratio(activations: torch.Tensor) -> float:
    """One-shot per-channel outlier ratio for an already-materialized activation tensor.

    Convenience for tests and single-batch analysis. Production calibration should use
    :class:`OutlierAccumulator`, which never holds the whole stream.
    """
    accumulator = OutlierAccumulator(activations.shape[-1])
    accumulator.update(activations)
    return accumulator.stats().ratio
