# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Per-layer local Hessian accumulation and the sensitivity metric it feeds.

The harness scores a candidate tensor by how much the layer's *output* moves when the
tensor is quantized, measured in the metric induced by the layer's own input
distribution:

    H   = (1 / K) * X^T X                      (n x n, n = in_features, K = tokens seen)
    s_L = trace(dW @ H @ dW^T) / trace(W @ H @ W^T)

with ``dW = quantize(W) - W``. This is GPTQ's metric (arXiv:2210.17323) used as a
*score* rather than as the objective of a solver -- no weight update is performed.

``H`` is the reason this module needs care rather than three lines: it is O(n^2) and it
is accumulated for every candidate tensor. At n=4096 that is 64 MB, and a fused QKV
projection on a wide model reaches n=16384, or 1 GB -- per layer. So the accumulator is
not a single implementation but three, selected by an explicit memory rule
(:func:`select_mode`) and recorded per module in the manifest:

* :class:`FullHessian` -- exact.
* :class:`BlockDiagonalHessian` -- exact within ``block_size``-column blocks. The
  default floor of 32 is not arbitrary: MX quantization error is *correlated inside a
  32-element block* because the block shares one E8M0 exponent, and much less so across
  blocks, so block-diagonal curvature retains the dominant term of ``dW^T H dW`` for
  this specific quantizer.
* :class:`DiagonalHessian` -- per-channel curvature only.

Two invariants the callers depend on, and which the tests pin:

* ``s_L`` is scale-free in ``W`` and in ``H``: it is a ratio of two quadratic forms in
  the same metric, so doubling either leaves it unchanged. This is what makes a single
  ``tau`` meaningful across layers of different widths.
* ``s_L`` values from *different* modes are not comparable to each other. Extrapolation
  groups are therefore keyed on the mode as well as the role, and a mode change inside a
  group forces that group to be measured rather than extrapolated.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import torch

# Ridge coefficient for H += lam * trace(H)/n * I. Keeps H positive definite when the
# calibration set is smaller than n (H is then rank-deficient and the denominator of
# s_L can be zero for weights lying in the null space).
DEFAULT_RIDGE = 1e-2

# Smallest block-diagonal width worth keeping. Matches the MX block size, below which
# block-diagonal curvature no longer spans a shared-exponent group and the mode has no
# advantage over plain diagonal.
MIN_BLOCK_SIZE = 32

_BYTES_PER_FP32 = 4


class HessianMode(str, Enum):
    """Accumulation strategy. Value is what gets written to the manifest."""

    FULL = "full"
    BLOCKDIAG = "blockdiag"
    DIAG = "diag"


@dataclass(frozen=True)
class HessianSpec:
    """A selected mode plus the parameters needed to reproduce the choice.

    Recorded per module in the manifest so a reviewer can see not just which mode ran
    but why it was the one that fit.
    """

    mode: HessianMode
    n: int
    block_size: Optional[int]
    bytes_required: int
    budget_bytes: int

    @property
    def label(self) -> str:
        """Manifest-facing name, e.g. ``"blockdiag(64)"``."""
        if self.mode is HessianMode.BLOCKDIAG:
            return f"{self.mode.value}({self.block_size})"
        return self.mode.value


def select_mode(n: int, budget_bytes: int, min_block_size: int = MIN_BLOCK_SIZE) -> HessianSpec:
    """Choose the highest-fidelity accumulation mode that fits ``budget_bytes``.

    Deterministic and total: the same ``(n, budget_bytes)`` always yields the same spec,
    which is what lets the manifest record a mode instead of a memory measurement.

    Args:
        n: Input width of the layer, i.e. the side length of the full Hessian.
        budget_bytes: Per-layer ceiling on Hessian storage.
        min_block_size: Block-diagonal widths below this degrade to ``diag``.

    Returns:
        The selected :class:`HessianSpec`.

    Raises:
        ValueError: if ``n`` is not positive, or if even the diagonal exceeds the
            budget. The diagonal is the floor of this ladder, so a budget below it is a
            configuration error -- quietly overrunning a stated ceiling is the failure
            this selection rule exists to prevent.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    full_bytes = n * n * _BYTES_PER_FP32
    if full_bytes <= budget_bytes:
        return HessianSpec(HessianMode.FULL, n, None, full_bytes, budget_bytes)

    # Largest power of two b <= n whose block-diagonal fits. Powers of two keep the
    # choice coarse and reproducible rather than tuned to the exact budget.
    block_size = 1 << max(0, (budget_bytes // (n * _BYTES_PER_FP32)).bit_length() - 1)
    block_size = min(block_size, n)
    if block_size >= min_block_size:
        blocks = -(-n // block_size)  # ceil, the trailing block is padded
        return HessianSpec(
            HessianMode.BLOCKDIAG,
            n,
            block_size,
            blocks * block_size * block_size * _BYTES_PER_FP32,
            budget_bytes,
        )

    diag_bytes = n * _BYTES_PER_FP32
    if diag_bytes > budget_bytes:
        raise ValueError(
            f"budget_bytes={budget_bytes} cannot hold even a diagonal Hessian for n={n} "
            f"({diag_bytes} bytes). Raise the budget; there is no lower-memory mode."
        )
    return HessianSpec(HessianMode.DIAG, n, None, diag_bytes, budget_bytes)


class HessianAccumulator(ABC):
    """Streaming accumulator for one layer's local Hessian.

    Usage is strictly ``update(...)* -> finalize() -> quadratic_form(...)*``. Calling
    :meth:`quadratic_form` before :meth:`finalize` raises rather than silently returning
    an unnormalized, unregularized number that would look plausible and be wrong.

    Accumulation is in float32 and in the order ``update`` is called. That order is part
    of what the calibration fingerprint pins: float32 summation is not associative, so a
    reordered calibration stream can move a borderline ``s_L``.
    """

    def __init__(self, n: int):
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        self.n = n
        self._num_samples = 0
        self._finalized = False

    @property
    @abstractmethod
    def spec(self) -> HessianSpec:
        """The mode this accumulator implements."""

    @property
    def num_samples(self) -> int:
        """Rows of ``X`` seen so far, i.e. ``K``."""
        return self._num_samples

    def update(self, activations: torch.Tensor) -> None:
        """Fold one batch of layer inputs into the accumulator.

        Args:
            activations: Any shape whose last axis is ``n``; leading axes are flattened,
                so ``(batch, seq, n)`` and ``(batch * seq, n)`` are equivalent.
        """
        if self._finalized:
            raise RuntimeError("update() after finalize(); create a new accumulator instead")
        if activations.ndim < 1 or activations.shape[-1] != self.n:
            raise ValueError(f"expected activations with last dim {self.n}, got shape {tuple(activations.shape)}")

        flat = activations.reshape(-1, self.n).to(torch.float32)
        if flat.shape[0] == 0:
            return
        self._accumulate(flat)
        self._num_samples += flat.shape[0]

    def finalize(self, ridge: float = DEFAULT_RIDGE) -> "HessianAccumulator":
        """Normalize by token count and apply ridge regularization.

        Ridge is ``H += ridge * trace(H) / n * I``, which is scale-relative and so does
        not change ``s_L`` for a well-conditioned ``H``; it exists to keep the
        denominator non-zero when the calibration set is rank-deficient.

        Returns:
            ``self``, so ``acc.finalize().quadratic_form(dW)`` reads in one line.

        Raises:
            RuntimeError: if no samples were seen. An empty calibration stream must not
                produce a Hessian of zeros that scores every tensor as insensitive.
        """
        if self._finalized:
            raise RuntimeError("finalize() called twice")
        if self._num_samples == 0:
            raise RuntimeError("finalize() with no samples; a zero Hessian would score everything insensitive")
        if ridge < 0:
            raise ValueError(f"ridge must be non-negative, got {ridge}")

        self._scale(1.0 / self._num_samples)
        if ridge:
            self._add_to_diagonal(ridge * self._trace() / self.n)
        self._finalized = True
        return self

    def quadratic_form(self, delta: torch.Tensor) -> torch.Tensor:
        """``trace(delta @ H @ delta.T)``, computed without forming an ``out x out`` matrix.

        Args:
            delta: ``(out_features, n)``, or ``(n,)`` for a single row.

        Returns:
            Scalar float32 tensor. Non-negative up to float32 rounding, since ``H`` is
            positive semi-definite by construction.
        """
        if not self._finalized:
            raise RuntimeError("quadratic_form() before finalize(); the Hessian is not yet normalized")
        matrix = delta.reshape(1, -1) if delta.ndim == 1 else delta
        if matrix.ndim != 2 or matrix.shape[-1] != self.n:
            raise ValueError(f"expected delta with last dim {self.n}, got shape {tuple(delta.shape)}")
        return self._quadratic_form(matrix.to(torch.float32))

    @abstractmethod
    def _accumulate(self, flat: torch.Tensor) -> None:
        """Add ``flat.T @ flat`` in whatever representation this mode stores."""

    @abstractmethod
    def _scale(self, factor: float) -> None: ...

    @abstractmethod
    def _trace(self) -> float: ...

    @abstractmethod
    def _add_to_diagonal(self, value: float) -> None: ...

    @abstractmethod
    def _quadratic_form(self, matrix: torch.Tensor) -> torch.Tensor: ...


class FullHessian(HessianAccumulator):
    """Exact ``n x n`` local Hessian. ``n**2 * 4`` bytes."""

    def __init__(self, n: int, budget_bytes: Optional[int] = None):
        super().__init__(n)
        required = n * n * _BYTES_PER_FP32
        self._spec = HessianSpec(HessianMode.FULL, n, None, required, budget_bytes if budget_bytes else required)
        self.hessian = torch.zeros(n, n, dtype=torch.float32)

    @property
    def spec(self) -> HessianSpec:
        return self._spec

    def _accumulate(self, flat: torch.Tensor) -> None:
        self.hessian.addmm_(flat.T, flat)

    def _scale(self, factor: float) -> None:
        self.hessian.mul_(factor)

    def _trace(self) -> float:
        return float(self.hessian.diagonal().sum())

    def _add_to_diagonal(self, value: float) -> None:
        self.hessian.diagonal().add_(value)

    def _quadratic_form(self, matrix: torch.Tensor) -> torch.Tensor:
        return ((matrix @ self.hessian) * matrix).sum()


class BlockDiagonalHessian(HessianAccumulator):
    """Exact curvature within ``block_size``-column blocks, zero across them.

    Stored as ``(num_blocks, block_size, block_size)``. The trailing block is
    zero-padded when ``block_size`` does not divide ``n``; padding contributes nothing to
    the quadratic form because the corresponding ``delta`` columns are padded with zeros
    too.
    """

    def __init__(self, n: int, block_size: int, budget_bytes: Optional[int] = None):
        super().__init__(n)
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.block_size = block_size
        self.num_blocks = -(-n // block_size)
        self._padded_n = self.num_blocks * block_size
        required = self.num_blocks * block_size * block_size * _BYTES_PER_FP32
        self._spec = HessianSpec(
            HessianMode.BLOCKDIAG, n, block_size, required, budget_bytes if budget_bytes else required
        )
        self.blocks = torch.zeros(self.num_blocks, block_size, block_size, dtype=torch.float32)

    @property
    def spec(self) -> HessianSpec:
        return self._spec

    def _pad(self, matrix: torch.Tensor) -> torch.Tensor:
        if self._padded_n == self.n:
            return matrix
        return torch.nn.functional.pad(matrix, (0, self._padded_n - self.n))

    def _accumulate(self, flat: torch.Tensor) -> None:
        blocked = self._pad(flat).reshape(-1, self.num_blocks, self.block_size)
        self.blocks.add_(torch.einsum("kbi,kbj->bij", blocked, blocked))

    def _scale(self, factor: float) -> None:
        self.blocks.mul_(factor)

    def _trace(self) -> float:
        return float(self.blocks.diagonal(dim1=-2, dim2=-1).sum())

    def _add_to_diagonal(self, value: float) -> None:
        self.blocks.diagonal(dim1=-2, dim2=-1).add_(value)

    def _quadratic_form(self, matrix: torch.Tensor) -> torch.Tensor:
        blocked = self._pad(matrix).reshape(-1, self.num_blocks, self.block_size)
        return torch.einsum("obi,bij,obj->", blocked, self.blocks, blocked)


class DiagonalHessian(HessianAccumulator):
    """Per-channel curvature only: ``diag(H)``, ``n * 4`` bytes.

    Discards every cross-channel term, so it cannot see the "one bad channel wrecks the
    shared scale" interaction. :mod:`QEfficient.quantization.outlier` covers that case
    independently, which is why this mode remains usable as a floor rather than being an
    outright failure.
    """

    def __init__(self, n: int, budget_bytes: Optional[int] = None):
        super().__init__(n)
        required = n * _BYTES_PER_FP32
        self._spec = HessianSpec(HessianMode.DIAG, n, None, required, budget_bytes if budget_bytes else required)
        self.diagonal = torch.zeros(n, dtype=torch.float32)

    @property
    def spec(self) -> HessianSpec:
        return self._spec

    def _accumulate(self, flat: torch.Tensor) -> None:
        self.diagonal.add_(flat.pow(2).sum(dim=0))

    def _scale(self, factor: float) -> None:
        self.diagonal.mul_(factor)

    def _trace(self) -> float:
        return float(self.diagonal.sum())

    def _add_to_diagonal(self, value: float) -> None:
        self.diagonal.add_(value)

    def _quadratic_form(self, matrix: torch.Tensor) -> torch.Tensor:
        return (matrix.pow(2) * self.diagonal).sum()


def make_accumulator(n: int, budget_bytes: int, min_block_size: int = MIN_BLOCK_SIZE) -> HessianAccumulator:
    """Build the highest-fidelity accumulator for ``n`` that fits ``budget_bytes``.

    The one entry point callers should use: it keeps the memory rule in
    :func:`select_mode` and never in the call sites, so a layer's mode cannot silently
    depend on where it was constructed.
    """
    spec = select_mode(n, budget_bytes, min_block_size)
    if spec.mode is HessianMode.FULL:
        return FullHessian(n, budget_bytes)
    if spec.mode is HessianMode.BLOCKDIAG:
        return BlockDiagonalHessian(n, spec.block_size, budget_bytes)
    return DiagonalHessian(n, budget_bytes)


def sensitivity(weight: torch.Tensor, quantized_weight: torch.Tensor, accumulator: HessianAccumulator) -> float:
    """Relative Hessian-weighted output error from quantizing ``weight``.

    ``s_L = trace(dW H dW^T) / trace(W H W^T)`` with ``dW = quantized_weight - weight``.
    Scale-free in both ``weight`` and ``H``, which is what makes one ``tau`` comparable
    across layers of different widths.

    Args:
        weight: ``(out_features, in_features)`` original weight.
        quantized_weight: Same shape, after a fake-quant round trip.
        accumulator: A finalized accumulator for this layer's inputs.

    Returns:
        Non-negative float. ``0.0`` exactly when the quantization is lossless.

    Raises:
        ValueError: on a shape mismatch, or if the denominator is non-positive -- that
            means the weight lies in the null space of the measured curvature, so no
            ratio is defined and the layer must be reported as unmeasurable rather than
            handed a fabricated score.
    """
    if weight.shape != quantized_weight.shape:
        raise ValueError(f"shape mismatch: weight {tuple(weight.shape)} vs quantized {tuple(quantized_weight.shape)}")

    denominator = float(accumulator.quadratic_form(weight))
    if not denominator > 0.0:
        raise ValueError(
            "trace(W H W^T) is not positive: the weight lies in the null space of the measured "
            "curvature, so relative sensitivity is undefined. Report this layer as unmeasurable."
        )
    numerator = float(accumulator.quadratic_form(quantized_weight - weight))
    return max(0.0, numerator / denominator)
