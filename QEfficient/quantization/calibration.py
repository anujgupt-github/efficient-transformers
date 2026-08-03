# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Activation observers -- the optional refinement that turns a bound into a measurement.

The reconstruction gate in :mod:`QEfficient.quantization.reconstruction` needs no data and is
what produces a verdict on its own. What it cannot do is see the activation distribution, and
that costs it in two specific ways:

  - it bounds output error by ``||X|| ||dW||`` rather than measuring it. Measured, the bound is
    nearly tight (ratio 1.000-1.047 over four activation distributions) but reaches 1.91x when
    activations align with ``dW``'s leading right-singular vector.
  - it cannot see a per-channel activation outlier, which is the one mechanism that discriminates
    by bit width: at a 20x outlier, 47.4% of a 32-element block's neighbours flush to zero in
    MXFP4 against 14.4% in MXFP6.

Observers close both gaps by watching real activations flow through the model: an
:class:`~QEfficient.quantization.hessian.HessianAccumulator` for the curvature and an
:class:`~QEfficient.quantization.outlier.OutlierAccumulator` for the channel profile. Naming
follows the torch-quantizer and ModelOpt convention, where the object attached to a module to
watch tensors during calibration is an *observer*.

Hooks are registered on the module that *owns* each candidate parameter and record the tensor the
parameter actually consumes, which is also how ``activation_widths`` is discovered: the contracted
axis is observed rather than assumed, because QEff's ``.transpose(1, 2)`` moves it and siblings in
one expert block consume different widths.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from QEfficient.quantization.candidates import WeightCandidate
from QEfficient.quantization.hessian import DEFAULT_RIDGE, HessianAccumulator, make_accumulator
from QEfficient.quantization.outlier import OutlierAccumulator, OutlierStats
from QEfficient.quantization.policy import PrecisionPolicy


@dataclass
class ObserverResult:
    """What one observer measured, or why it could not.

    ``hessian`` is ``None`` when the accumulator saw no samples or the layer proved unmeasurable;
    the caller then falls back to the reconstruction gate alone rather than fabricating a score.
    """

    fqn: str
    num_samples: int
    hessian: Optional[HessianAccumulator] = None
    outlier_stats: Optional[OutlierStats] = None
    unmeasurable_reason: Optional[str] = None


class ActivationObserver:
    """Watches the activation one weight tensor consumes.

    Owns both accumulators for a single candidate. The width is fixed at construction from the
    candidate's contracted axis, so an activation of the wrong width raises inside the
    accumulator rather than being silently reshaped.
    """

    def __init__(self, candidate: WeightCandidate, policy: PrecisionPolicy):
        self.fqn = candidate.fqn
        self.width = candidate.contract_size
        self._hessian = make_accumulator(self.width, policy.hessian_budget_bytes)
        self._outlier = OutlierAccumulator(self.width)
        self._failure: Optional[str] = None

    @property
    def hessian_label(self) -> str:
        return self._hessian.spec.label

    def observe(self, activation: torch.Tensor) -> None:
        """Fold one activation batch into both accumulators.

        A batch that either accumulator rejects (a NaN, a wrong width) disables this observer
        rather than aborting the run: one bad layer must not cost the whole calibration pass, and
        a disabled observer is reported as unmeasurable, which decides conservatively.
        """
        if self._failure is not None:
            return
        try:
            self._hessian.update(activation)
            self._outlier.update(activation)
        except (ValueError, RuntimeError) as failure:
            self._failure = str(failure)

    def result(self) -> ObserverResult:
        """Finalize and report. Safe to call once per observer."""
        if self._failure is not None:
            return ObserverResult(self.fqn, self._hessian.num_samples, unmeasurable_reason=self._failure)
        try:
            hessian = self._hessian.finalize(ridge=DEFAULT_RIDGE)
            stats = self._outlier.stats()
        except (ValueError, RuntimeError) as failure:
            return ObserverResult(self.fqn, self._hessian.num_samples, unmeasurable_reason=str(failure))
        return ObserverResult(self.fqn, hessian.num_samples, hessian=hessian, outlier_stats=stats)


class ObserverSession:
    """Observers attached to a live model, and the hooks keeping them fed.

    Used as a context manager so hooks are always removed, including on an exception mid-stream:
    a leaked forward hook would keep accumulating during export and silently change later results.
    """

    def __init__(self, model: nn.Module, candidates: Sequence[WeightCandidate], policy: PrecisionPolicy):
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self.observers: Dict[str, ActivationObserver] = {}
        self._unhooked: List[str] = []

        modules = dict(model.named_modules())
        by_module: Dict[str, List[ActivationObserver]] = {}
        for candidate in candidates:
            observer = ActivationObserver(candidate, policy)
            self.observers[candidate.fqn] = observer
            owner = candidate.fqn.rsplit(".", 1)[0] if "." in candidate.fqn else ""
            if owner not in modules:
                self._unhooked.append(candidate.fqn)
                continue
            by_module.setdefault(owner, []).append(observer)

        for module_name, observers in by_module.items():
            self._handles.append(modules[module_name].register_forward_pre_hook(_make_hook(observers)))

    @property
    def unhooked_fqns(self) -> List[str]:
        """Candidates whose owning module could not be found, hence never observed."""
        return list(self._unhooked)

    def __enter__(self) -> "ObserverSession":
        return self

    def __exit__(self, *exc_info) -> None:
        self.detach()

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def results(self) -> Dict[str, ObserverResult]:
        """Finalize every observer. Call after the calibration stream is exhausted."""
        return {fqn: observer.result() for fqn, observer in self.observers.items()}


def _make_hook(observers: Sequence[ActivationObserver]):
    """A forward pre-hook feeding each observer the positional input matching its width.

    One module can own several candidates of different widths (an expert block's ``gate_proj``
    sees the hidden size while ``down_proj`` sees the intermediate size), so each observer takes
    the input whose last axis is its own width. An observer finding no matching input is left
    alone and reported as unmeasurable, rather than fed a tensor of the wrong shape.
    """

    def hook(_module, args):
        tensors = [arg for arg in args if isinstance(arg, torch.Tensor) and arg.ndim >= 1]
        for observer in observers:
            for tensor in tensors:
                if tensor.shape[-1] == observer.width:
                    observer.observe(tensor.detach())
                    break

    return hook
