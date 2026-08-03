# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Enumeration of the weight tensors a sensitivity run must decide about.

The walk is over ``named_parameters()`` rather than ``isinstance(m, nn.Linear)`` because the
MoE wrappers hold expert weights as 3-D parameters on modules that are not ``nn.Linear`` and
have no ``.weight`` (consumed by ``torch.bmm``), and hold routers as bare parameters reached
through ``F.linear``. A module-centric walk misses both.

``named_parameters()`` over-reports: ``__qeff_init__`` registers derived projections beside the
checkpoint parameters they replace, as views in some wrappers and ``.clone()`` copies in others.
Liveness therefore comes from the exported graph via ``live_fqns``, not from storage identity.

The contracted axis is observed per tensor, never assumed: QEff's ``.transpose(1, 2)`` moves it,
and siblings in one expert block consume different widths (``gate_proj`` sees hidden size,
``down_proj_t`` sees the intermediate size), so a rule keyed on ``hidden_size`` is silently
wrong on the third tensor.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

# 1-D parameters (biases, norm scales) are not matmul weights; rank > 3 has no precedent in the
# wrappers in scope and is rejected rather than guessed at.
_SCORABLE_RANKS = (2, 3)


@dataclass(frozen=True)
class WeightCandidate:
    """One tensor the harness must reach a precision decision about.

    ``fqn`` matches ``ExportedProgram.graph_signature.inputs_to_parameters``. ``contract_dim`` is
    the axis contracted against activations, normalized non-negative. ``group_axis`` indexes
    experts for a 3-D stack and is ``None`` for a plain 2-D weight.
    """

    fqn: str
    parameter: torch.Tensor
    contract_dim: int
    group_axis: Optional[int]

    def __post_init__(self):
        rank = self.parameter.ndim
        if rank not in _SCORABLE_RANKS:
            raise ValueError(f"{self.fqn}: rank {rank} is not scorable, expected one of {_SCORABLE_RANKS}")
        if not 0 <= self.contract_dim < rank:
            raise ValueError(f"{self.fqn}: contract_dim {self.contract_dim} out of range for rank {rank}")
        if rank == 3 and self.group_axis is None:
            raise ValueError(f"{self.fqn}: a 3-D candidate must name its expert axis via group_axis")
        if rank == 2 and self.group_axis is not None:
            raise ValueError(f"{self.fqn}: a 2-D candidate has no expert axis, got group_axis={self.group_axis}")
        if self.group_axis is not None and not 0 <= self.group_axis < rank:
            raise ValueError(f"{self.fqn}: group_axis {self.group_axis} out of range for rank {rank}")
        if self.group_axis == self.contract_dim:
            raise ValueError(f"{self.fqn}: group_axis and contract_dim cannot both be {self.contract_dim}")

    @property
    def contract_size(self) -> int:
        """Length of the contracted axis, i.e. the ``n`` a Hessian for this tensor needs."""
        return int(self.parameter.shape[self.contract_dim])

    @property
    def num_experts(self) -> int:
        """Independent sub-problems sharing one Hessian. ``1`` for a plain 2-D weight."""
        return 1 if self.group_axis is None else int(self.parameter.shape[self.group_axis])

    def expert_slice(self, index: int) -> torch.Tensor:
        """The 2-D weight for one expert as an ``(out, contract)`` matrix.

        Scoring is defined on ``(out_features, in_features)``, so this normalizes away both the
        expert axis and the wrapper's axis order.
        """
        if self.group_axis is None:
            if index != 0:
                raise IndexError(f"{self.fqn}: 2-D candidate has one slice, asked for {index}")
            matrix, contract_dim = self.parameter, self.contract_dim
        else:
            if not 0 <= index < self.num_experts:
                raise IndexError(f"{self.fqn}: expert {index} out of range for {self.num_experts}")
            matrix = self.parameter.select(self.group_axis, index)
            contract_dim = self.contract_dim - (1 if self.contract_dim > self.group_axis else 0)
        return matrix if contract_dim == 1 else matrix.transpose(0, 1)


def resolve_contract_dim(
    parameter: torch.Tensor,
    activation_width: int,
    group_axis: Optional[int] = None,
) -> int:
    """Find the axis of ``parameter`` contracted against an activation of ``activation_width``.

    ``activation_width`` is the width *this* tensor consumes, not the model's hidden size.
    Ambiguity raises rather than resolving to a default: when two axes share a width the shape
    alone cannot distinguish them, and guessing wrong is silent.
    """
    if activation_width <= 0:
        raise ValueError(f"activation_width must be positive, got {activation_width}")

    normalized_group = None if group_axis is None else group_axis % parameter.ndim
    matches = [
        axis for axis, size in enumerate(parameter.shape) if size == activation_width and axis != normalized_group
    ]
    if not matches:
        raise ValueError(
            f"no axis of shape {tuple(parameter.shape)} has width {activation_width}; "
            "the recorded activation width does not belong to this tensor"
        )
    if len(matches) > 1:
        raise ValueError(
            f"axes {matches} of shape {tuple(parameter.shape)} all have width {activation_width}, "
            "so the contracted axis is ambiguous from shape alone. Supply the axis from the "
            "torch.export graph instead of guessing."
        )
    return matches[0]


def enumerate_candidates(
    model: nn.Module,
    activation_widths: Dict[str, int],
    live_fqns: Optional[Sequence[str]] = None,
) -> List[WeightCandidate]:
    """Enumerate every tensor the harness must decide about, in ``named_parameters()`` order.

    Args:
        model: The module tree after QEff PyTorch transforms; the derived expert projections
            only exist post-transform, and they are what the exported graph contains.
        activation_widths: FQN -> width of the activation that tensor consumes, from the
            calibration hooks. Per tensor, because siblings in one expert block differ.
        live_fqns: Tensors present in the exported artifact. Parameters outside it are dropped
            as dead aliases; without it every over-reported alias is scored.

    Raises:
        ValueError: if ``live_fqns`` names an absent parameter, if an enumerated tensor has no
            recorded width, or if its contracted axis is ambiguous.
    """
    named = list(model.named_parameters())
    available = {fqn for fqn, _ in named}

    if live_fqns is None:
        keep = available
    else:
        unknown = sorted(set(live_fqns) - available)
        if unknown:
            raise ValueError(f"live_fqns names parameters absent from the model: {unknown}")
        keep = set(live_fqns)

    candidates: List[WeightCandidate] = []
    for fqn, parameter in named:
        if fqn not in keep or parameter.ndim not in _SCORABLE_RANKS:
            continue
        if fqn not in activation_widths:
            raise ValueError(
                f"{fqn}: no recorded activation width. Every enumerated tensor needs one, "
                "because the contracted axis is observed rather than assumed."
            )
        group_axis = 0 if parameter.ndim == 3 else None
        candidates.append(
            WeightCandidate(
                fqn=fqn,
                parameter=parameter,
                contract_dim=resolve_contract_dim(parameter, activation_widths[fqn], group_axis),
                group_axis=group_axis,
            )
        )
    return candidates
