# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Bind a torch parameter FQN to the ONNX value name ``node_precision_info`` expects.

The harness scores torch parameters; the compiler accepts graph value names. Bridging the two is
not a string transformation, and the reason is worth stating because it rules out the two obvious
approaches. Exporting a module at opset 17 with all four weight shapes that occur in the target
models gives:

===========================  ====================  ==========================  =======================
torch construct              ``node.name``         initializer                 ``node.output[0]``
===========================  ====================  ==========================  =======================
``Linear(bias=False)``       ``/q_proj/MatMul``    ``onnx::MatMul_24`` (anon)   ``/q_proj/MatMul_output_0``
``Linear(bias=True)``        ``/o_proj/Gemm``      ``o_proj.weight`` (kept)     ``onnx::MatMul_8`` (anon)
``F.linear`` on a parameter  ``/MatMul``           ``onnx::MatMul_25`` (anon)   ``10`` (anon)
3-D ``bmm`` expert stack     ``/experts/MatMul``   ``experts.gate_proj``        ``23`` (anon)
===========================  ====================  ==========================  =======================

So matching on the **initializer** name fails for bias-free ``Linear`` (the exporter folds the
transpose into a fresh anonymous initializer), and matching on the **output** name fails for
``Gemm`` and ``bmm`` (the output is a bare counter). Only ``node.name`` carries the module path in
every case, and it does so as ``/<module.path.with.slashes>/<OpType>``. Hence the route taken
here: ``fqn -> node (by name path, or by initializer when it survived) -> node.output[0]``.

Two consequences. First, nothing reads weight *bytes*, so this works on a graph loaded with
``load_external_data=False`` and is unaffected by transforms that rewrite initializer data.
Second, ``node.output[0]`` being anonymous is fine -- it is still a valid graph value name, which
is what the NPI file names -- but it means a substring heuristic over output names would have
missed three of the four shapes above.

Nodes are collected from ``graph.node`` **and** every ``model.functions`` body, because
subfunction export -- the default going forward -- places decoder-layer nodes inside functions
rather than the main graph. A binder that walked only ``graph.node`` would silently return an
empty list for exactly the layers that matter.

Weights are recognised as graph **initializers or graph inputs**, not initializers alone. Under
weight-free export the exporter deletes each weight initializer and appends a graph input of the
same name, leaving the compiler to fetch the bytes from the original checkpoint at compile time.
The consuming node is unchanged, so the ``fqn -> node -> node.output[0]`` route still holds --
but a binder that tested only ``graph.initializer`` would classify every weight operand as an
activation and bind nothing at all. Treating both as "stored weight" makes one binder serve both
export modes, and it is strictly more accurate about what a non-activation operand is.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from onnx import ModelProto, NodeProto

# Ops that consume a weight as a second input and are worth demoting. Everything the low-precision
# matmul path applies to; other op types never appear in a weight-to-node binding.
MATMUL_OPS = frozenset({"MatMul", "Gemm", "MatMulInteger", "Conv"})


def _iter_nodes(model: ModelProto) -> Iterator[Tuple[NodeProto, str]]:
    """Every node in the main graph and in every function body, with its container name.

    The container is recorded so a diagnostic can say *where* an ambiguous match came from;
    subfunction and main-graph nodes are otherwise indistinguishable by name alone.
    """
    for node in model.graph.node:
        yield node, "graph"
    for function in model.functions:
        for node in function.node:
            yield node, function.name


def _node_path(node: NodeProto) -> Optional[str]:
    """The dotted module path implied by ``node.name``, or ``None`` if it carries none.

    ``/model/layers.0/q_proj/MatMul`` -> ``model.layers.0.q_proj``. The exporter already encodes
    dots inside a segment for indexed children, so segments join on dots directly.

    ``/MatMul`` -> ``""``: a node on the root module, which is what a bare root-level parameter
    reached through ``F.linear`` produces. That empty string is a real path and must match, so it
    is kept distinct from ``None``, which means the node was exported unnamed and carries no
    binding information at all.
    """
    if not node.name:
        return None
    segments = [segment for segment in node.name.split("/") if segment]
    return ".".join(segments[:-1])


@dataclass(frozen=True)
class NodeBinding:
    """Where a parameter is consumed in the graph, and how.

    Attributes:
        node_name: ``node.name``, for diagnostics.
        op_type: The consuming op, one of :data:`MATMUL_OPS`.
        output_name: ``node.output[0]`` -- the value name a ``node_precision_info`` entry holds.
        input_index: Which operand of the node the parameter is. ``1`` for a normal weight.
        transposed: Whether the op transposes that operand (``Gemm`` with ``transB=1``).
    """

    node_name: str
    op_type: str
    output_name: str
    input_index: int
    transposed: bool

    @property
    def contract_dim(self) -> int:
        """Axis of the parameter contracted against the activation, as a negative index.

        A matmul's right operand contracts over its second-to-last axis, so ``-2``. ``Gemm`` with
        ``transB=1`` -- which is how the exporter emits a bias-carrying ``nn.Linear``, keeping the
        weight in torch's ``(out, in)`` order -- contracts over the last axis instead.

        This is read off the graph rather than inferred from the parameter's shape, which is what
        makes a square weight decidable: ``resolve_contract_dim`` correctly refuses to guess
        between the two axes of a ``(64, 64)`` tensor, and ``q_proj``/``o_proj`` are square in
        most attention blocks.
        """
        return -1 if self.transposed else -2


def _transposes_weight(node: NodeProto, input_index: int) -> bool:
    """Whether ``node`` transposes the operand at ``input_index`` via a ``transA``/``transB`` attr."""
    attribute_name = {0: "transA", 1: "transB"}.get(input_index)
    if attribute_name is None:
        return False
    for attribute in node.attribute:
        if attribute.name == attribute_name:
            return bool(attribute.i)
    return False


def _owning_path(fqn: str) -> str:
    """Module path owning ``fqn``, or ``""`` for a parameter held directly on the root module.

    A root-level bare parameter (``router_weight``, reached through ``F.linear``) has no owning
    module, and its consuming node is named ``/MatMul`` -- also path-less. The empty string is
    therefore a real path that must match, not a sentinel for "no information".
    """
    return fqn.rsplit(".", 1)[0] if "." in fqn else ""


def live_fqns(model: ModelProto, parameter_fqns: Iterable[str]) -> List[str]:
    """Which of ``parameter_fqns`` the exported graph consumes as a **matmul** weight.

    Feeds :func:`~QEfficient.quantization.candidates.enumerate_candidates`'s ``live_fqns``, whose
    purpose is to drop the derived projections ``__qeff_init__`` registers beside the checkpoint
    parameters they replace. Liveness is read from the artifact rather than inferred from storage
    identity, because some wrappers register views and others ``.clone()`` copies.

    A parameter is live if its FQN survived as an initializer that a matmul-family node consumes, or
    if some matmul node's name path matches its owning module. Both conditions require a matmul:
    plenty of 2-D parameters reach the graph through other ops -- an embedding table feeds ``Gather``
    and the rope caches feed ``Slice`` -- and those have no matmul to demote, so a
    ``node_precision_info`` entry naming them would be meaningless. An uncalled module contributes
    neither condition.
    """
    parameter_fqns = list(parameter_fqns)
    initializers = _stored_weight_names(model, parameter_fqns)
    matmul_weights = set(_index_by_initializer(model, initializers))

    node_paths = {
        path for node, _ in _iter_nodes(model) if node.op_type in MATMUL_OPS and (path := _node_path(node)) is not None
    }

    return [fqn for fqn in parameter_fqns if fqn in matmul_weights or _owning_path(fqn) in node_paths]


def _stored_weight_names(model: ModelProto, fqns: Iterable[str] = ()) -> set:
    """Every name that denotes a **stored weight**: initializers, plus graph inputs that are weights.

    Initializers always qualify. Graph and function inputs qualify only when the name is one of
    ``fqns`` -- the parameter names the caller is asking about. That restriction is what makes this
    safe: weight-free export promotes a weight initializer to a graph input carrying the *same
    torch FQN*, so a promoted weight is recognised, while ``Q @ K^T`` inside attention -- where
    operand 1 is a genuine activation arriving as a formal function input -- is not mistaken for a
    weight and stays unbound, exactly as it does under the initializer-only rule.
    """
    names = {tensor.name for tensor in model.graph.initializer}
    for function in model.functions:
        names.update(tensor.name for tensor in getattr(function, "initializer", ()))

    requested = set(fqns)
    if requested:
        names.update(value.name for value in model.graph.input if value.name in requested)
        for function in model.functions:
            names.update(name for name in function.input if name in requested)
    return names


def _weight_operand(node: NodeProto, initializers: set) -> Optional[int]:
    """Index of the node input that is a stored weight rather than a live activation.

    The exporter always places the weight second in a matmul, but that is checked against the
    initializer set rather than assumed, so a graph that does otherwise is reported as unbindable
    instead of silently binding the activation.
    """
    for index, input_name in enumerate(node.input):
        if index == 0:
            continue  # operand 0 is the activation in every op in MATMUL_OPS
        if input_name in initializers:
            return index
    return None


def _make_binding(node: NodeProto, initializers: set) -> Optional[NodeBinding]:
    """Build a :class:`NodeBinding` for ``node``, or ``None`` if it is unusable."""
    if not node.output or not node.output[0]:
        return None
    index = _weight_operand(node, initializers)
    if index is None:
        return None
    return NodeBinding(
        node_name=node.name,
        op_type=node.op_type,
        output_name=node.output[0],
        input_index=index,
        transposed=_transposes_weight(node, index),
    )


def _index_by_initializer(model: ModelProto, initializers: set) -> Dict[str, NodeBinding]:
    """Initializer name -> binding for the matmul-family node consuming it."""
    index: Dict[str, NodeBinding] = {}
    for node, _ in _iter_nodes(model):
        if node.op_type not in MATMUL_OPS:
            continue
        binding = _make_binding(node, initializers)
        if binding is None:
            continue
        for input_name in node.input:
            index.setdefault(input_name, binding)
    return index


def _index_by_path(model: ModelProto, initializers: set) -> Dict[str, List[NodeBinding]]:
    """Module path -> bindings for matmul-family nodes whose ``node.name`` sits under it."""
    index: Dict[str, List[NodeBinding]] = {}
    for node, _ in _iter_nodes(model):
        if node.op_type not in MATMUL_OPS:
            continue
        path = _node_path(node)
        binding = _make_binding(node, initializers)
        if path is not None and binding is not None:
            index.setdefault(path, []).append(binding)
    return index


def bind(model: ModelProto, fqns: Sequence[str]) -> Dict[str, NodeBinding]:
    """Map each parameter FQN to the graph node that consumes it.

    Tries the initializer index first -- an exact, unambiguous hit when the exporter kept the
    parameter's name -- then falls back to the module-path index. The binding carries
    ``output_name`` (what a ``node_precision_info`` entry holds) and ``contract_dim`` (which axis
    of the parameter the graph contracts, so a square weight need not be guessed at).

    Raises:
        ValueError: listing every FQN that could not be bound, and every FQN whose module path
            matched more than one node. Both are hard errors by design: a silently dropped FQN
            produces an NPI file that demotes fewer nodes than the analysis called for, which is
            the failure mode where the harness appears to work and changes nothing.
    """
    initializers = _stored_weight_names(model, fqns)
    by_initializer = _index_by_initializer(model, initializers)
    by_path = _index_by_path(model, initializers)

    bound: Dict[str, NodeBinding] = {}
    unbound: List[str] = []
    ambiguous: List[str] = []

    for fqn in fqns:
        binding = by_initializer.get(fqn)
        if binding is None:
            matches = by_path.get(_owning_path(fqn), [])
            if len(matches) > 1:
                ambiguous.append(f"{fqn} -> {[match.node_name for match in matches]}")
                continue
            binding = matches[0] if matches else None

        if binding is None:
            unbound.append(fqn)
            continue
        bound[fqn] = binding

    problems = []
    if unbound:
        problems.append(
            f"could not bind {len(unbound)} parameter(s) to an ONNX node: {sorted(unbound)}. "
            "Their matmuls are absent from the graph, or the exporter named them in a way this "
            "binder does not recognise; either way the demotion list would be incomplete."
        )
    if ambiguous:
        problems.append(
            f"{len(ambiguous)} parameter(s) matched more than one node, so the output name is "
            f"ambiguous: {sorted(ambiguous)}. Bind these from the export graph explicitly."
        )
    if problems:
        raise ValueError(" ".join(problems))

    return bound


def output_names(bindings: Dict[str, NodeBinding]) -> Dict[str, str]:
    """Reduce bindings to the ``fqn -> node output name`` map the manifest and NPI writer use."""
    return {fqn: binding.output_name for fqn, binding in bindings.items()}
