# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Pick the matmuls that must skip MXFP6 and keep running in the fallback precision.

The situation this answers: a model compiled with ``mxfp6_matmul=True`` produces bad output, and
the question is *which* matmuls are responsible. Compiling everything in the fallback gives up the
DDR-traffic win; guessing from layer names is not measurement. This script measures every weight
tensor and emits a ``node_precision_info`` YAML naming only the nodes that need to stay behind,
which is the same file ``compile(node_precision_info=...)`` already accepts.

The metric and its threshold
----------------------------
On Cloud AI 100 a low-precision matmul is a *weight-only* optimization: the weight is stored
compressed and decompressed to the fallback precision before the multiply, and activations are
never quantized. So the accuracy question reduces to a weight round trip -- if quantize/dequantize
reproduces the tensor, the matmul introduces no error the kernel can see, and no calibration data
is required to find that out.

The headline number is ``noise_ratio``::

    noise_ratio = relative_error(W) / relative_error(gaussian of the same shape)

A ratio near 1.0 means the format did no better on this tensor than it does on pure noise, i.e.
the tensor has no structure to compress -- demote it. Well below 1.0 means the format captured
real structure -- convert it. Dividing by the same-shape noise floor is what makes the threshold
portable: an absolute error level does not transfer between models or shapes, and a ratio does.

``--noise-ratio-tau`` is that threshold, and ``--tau-sweep`` shows how the demoted set grows and
shrinks around it before you commit to a value. Two coarser bounds are also exposed
(``--reconstruction-tau`` on absolute error, ``--worst-block-tau`` on the worst single block) and
are checked first, so a format that is simply too coarse for the model reports that rather than
being attributed to tensor structure.

Two ways to run it
------------------
1. **Score only** (the default). Loads, exports, scores, and writes the YAML plus a JSON manifest
   holding the evidence behind every verdict. Runs on CPU, needs no accelerator, and is the mode
   to use while choosing a threshold::

       python examples/quantization/mixed_precision_fallback.py --fallback bfloat16

2. **Score and compile** (``--compile``, needs Cloud AI 100 hardware). Arms the analysis through
   ``qaic_config`` so ``compile()`` generates the YAML and hands it to the compiler itself, paired
   with ``mxfp6_matmul=True``::

       python examples/quantization/mixed_precision_fallback.py --compile

Note on ``--fallback bfloat16``: demoted nodes are then listed under ``BF16NodeInstanceNames``,
a key no checked-in ``node_precision_info`` file in this repository uses. It is derived from the
requested fallback and is unproven against the compiler, so it is the first thing to check if
compilation rejects the file. ``--fallback float16`` uses ``FP16NodeInstanceNames``, which is
proven.
"""

import argparse
import json
import logging
import math
from pathlib import Path

from QEfficient import QEFFAutoModelForCausalLM
from QEfficient.quantization import (
    DEFAULT_NOISE_RATIO_TAU,
    DEFAULT_RECONSTRUCTION_TAU,
    DEFAULT_WORST_BLOCK_TAU,
    OutlierStats,
    PrecisionPolicy,
    ReconstructionReport,
    SimulateNumericsConfig,
    decide,
    simulate,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Emit a node_precision_info YAML naming the matmuls that must skip MXFP6.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct", help="HuggingFace causal LM ID")
    parser.add_argument(
        "--precision",
        default="mxfp6_e2m3",
        help="Low-precision matmul target being evaluated, e.g. mxfp6_e2m3, mxfp4_e2m1, fp8_e4m3_channel",
    )
    parser.add_argument(
        "--fallback",
        default="bfloat16",
        choices=["float16", "bfloat16"],
        help="Precision a demoted matmul keeps running in",
    )

    thresholds = parser.add_argument_group("accuracy thresholds")
    thresholds.add_argument(
        "--noise-ratio-tau",
        type=float,
        default=DEFAULT_NOISE_RATIO_TAU,
        help="Demote above this error-vs-same-shape-noise ratio. The discriminating threshold",
    )
    thresholds.add_argument(
        "--reconstruction-tau",
        type=float,
        default=DEFAULT_RECONSTRUCTION_TAU,
        help="Absolute ||dW||/||W|| sanity bound, checked before the ratio",
    )
    thresholds.add_argument(
        "--worst-block-tau",
        type=float,
        default=DEFAULT_WORST_BLOCK_TAU,
        help="Bound on the worst single block, which an aggregate error hides",
    )
    thresholds.add_argument(
        "--tau-sweep",
        type=float,
        nargs="*",
        default=None,
        help="Replay the recorded metrics at these noise_ratio_tau values. "
        "Default: quantiles of the observed distribution, which bracket the boundary on any model",
    )
    thresholds.add_argument("--no-sweep", action="store_true", help="Skip the threshold sweep")
    thresholds.add_argument(
        "--calibration-prompt",
        action="append",
        dest="calibration_prompts",
        help="Repeatable. Adds the activation outlier veto, which no weight statistic can see. "
        "Check the reported activation-evidence count: coverage is currently partial",
    )

    parser.add_argument("--export-dir", default=None, help="Where the ONNX graph and artifacts land")
    parser.add_argument("--top", type=int, default=12, help="Rows of the ranked table to print")
    parser.add_argument("--verbose", action="store_true", help="Show the harness INFO log")

    compile_group = parser.add_argument_group("compile (requires Cloud AI 100 hardware)")
    compile_group.add_argument("--compile", action="store_true", help="Compile with the generated YAML applied")
    compile_group.add_argument("--prefill-seq-len", type=int, default=32)
    compile_group.add_argument("--ctx-len", type=int, default=128)
    compile_group.add_argument("--num-cores", type=int, default=16)
    compile_group.add_argument("--num-devices", type=int, default=1)

    return parser.parse_args()


def build_settings(args) -> dict:
    """The ``qaic_config["simulate_numerics"]`` sub-dict, shared by both run modes.

    Building it once is the point: the score-only path feeds it to
    :meth:`SimulateNumericsConfig.from_qaic_config` directly, and the compile path hands the very
    same dict to ``from_pretrained``, so the two modes cannot drift apart.
    """
    settings = {
        "precision": args.precision,
        "fallback": args.fallback,
        "noise_ratio_tau": args.noise_ratio_tau,
        "reconstruction_tau": args.reconstruction_tau,
        "worst_block_tau": args.worst_block_tau,
    }
    if args.calibration_prompts:
        settings["calibration_prompts"] = args.calibration_prompts
    return settings


def score_only(args, settings):
    """Load, export, and score without an accelerator. Returns ``(npi_path, manifest_path)``."""
    print(f"\n## STEP 1 -- load {args.model_name}")
    # Armed through qaic_config even though this path never compiles: arming is what validates the
    # settings eagerly, and it is also what lets the model build a calibration stream below.
    qeff = QEFFAutoModelForCausalLM.from_pretrained(
        args.model_name,
        qaic_config={"simulate_numerics": settings},
    )

    # Scoring reads weight *values*, and the default export moves them to the meta device. Arming
    # already defers that offload, but passing False states the requirement rather than relying on
    # it, so the example does not break if the deferral is ever narrowed.
    print("\n## STEP 2 -- export to ONNX, keeping the torch weights live for scoring")
    onnx_path = qeff.export(export_dir=args.export_dir, offload_pt_weights=False)
    print(f"  graph: {onnx_path}")

    print(f"\n## STEP 3 -- score every weight tensor at precision={args.precision}")
    config = SimulateNumericsConfig.from_qaic_config(settings)
    # Building the stream is the model's job -- it needs the tokenizer and the model's own KV-cache
    # object -- and compile() is what calls this in production. There is no public accessor, so an
    # offline run reaches for it directly; without it, calibration_prompts would be parsed and then
    # silently ignored.
    batches = qeff._simulate_numerics_batches() if config.calibration_prompts else None
    print(f"  calibration: {len(batches)} batch(es)" if batches else "  calibration: none (the round trip needs none)")
    return simulate(model=qeff.model, onnx_path=onnx_path, config=config, batches=batches)


def score_and_compile(args, settings):
    """Arm the analysis through ``qaic_config`` and let ``compile()`` drive the whole sequence."""
    print(f"\n## STEP 1 -- load {args.model_name} with simulate_numerics armed")
    # Armed at load time, so a bad threshold name is reported here rather than after an export has
    # already run.
    qeff = QEFFAutoModelForCausalLM.from_pretrained(
        args.model_name,
        qaic_config={"simulate_numerics": settings},
    )

    print("\n## STEP 2 -- compile: export, score, then apply the generated YAML")
    # mxfp6_matmul=True is what actually asks for the low-precision matmul; the generated
    # node_precision_info is the exception list carved out of it. The two belong together -- the
    # YAML alone changes nothing, and the flag alone is the run that was already bad.
    qpc_path = qeff.compile(
        prefill_seq_len=args.prefill_seq_len,
        ctx_len=args.ctx_len,
        num_cores=args.num_cores,
        num_devices=args.num_devices,
        mxfp6_matmul=True,
        offload_pt_weights=False,
    )
    print(f"  qpc: {qpc_path}")

    # compile() writes both artifacts beside the ONNX graph and passes the YAML to the compiler
    # itself, so they are found rather than returned.
    export_dir = Path(qeff.onnx_path).parent
    stem = f"{Path(qeff.onnx_path).stem}_simulate_numerics"
    return str(export_dir / f"{stem}_npi.yaml"), str(export_dir / f"{stem}_manifest.json")


def report(manifest_path, npi_path, top):
    """Print the ranked evidence table and the resulting node list."""
    manifest = json.loads(Path(manifest_path).read_text())
    summary, policy = manifest["summary"], manifest["policy"]

    print(f"\n## STEP 4 -- verdicts ({manifest_path})")
    print(
        f"  {summary['demoted']} of {summary['candidates']} tensors stay in "
        f"{policy['fallback']}, covering {summary['demoted_nodes']} ONNX node(s)"
    )
    print(f"  reasons: {summary['reasons']}")

    # Calibration degrades silently when an observer is never fed -- the run still produces a
    # complete weight-only verdict, so the only way to notice is to count. Reported rather than
    # assumed, because "I passed prompts" and "the prompts reached the scorer" are different facts.
    observed = sum(tensor["outlier_ratio"] is not None for tensor in manifest["tensors"])
    if observed:
        print(f"  activation evidence: {observed} of {summary['candidates']} tensors")

    # Ranked by the metric the threshold is set on, so the tensors nearest the decision boundary
    # are the ones a reviewer sees first.
    ranked = sorted(
        manifest["tensors"],
        key=lambda tensor: (tensor["noise_ratio"] is not None, tensor["noise_ratio"] or 0.0),
        reverse=True,
    )
    print(f"\n  {'tensor':<44} {'rel_err':>9} {'noise':>7} {'worst':>7}  verdict")
    for tensor in ranked[:top]:
        print(f"  {_row(tensor)}")
    if len(ranked) > top:
        print(f"  ... {len(ranked) - top} more in the manifest")
        # The other end matters as much as the head: these are the tensors nearest to being
        # convertible, so they are what a lower threshold would release first.
        print("\n  most compressible (what a tighter threshold would convert first):")
        for tensor in ranked[-min(3, len(ranked) - top) :]:
            print(f"  {_row(tensor)}")

    print(f"\n  node_precision_info: {npi_path}")
    proven = "" if policy["npi_key_is_proven"] else "   <-- unproven, see module docstring"
    print(f"  key: {policy['npi_key']}{proven}")


def _row(tensor):
    keep = "FALLBACK" if tensor["keep_in_fallback"] else "convert "
    return (
        f"{tensor['fqn'][:44]:<44} {_fmt(tensor['relative_error']):>9} "
        f"{_fmt(tensor['noise_ratio']):>7} {_fmt(tensor['worst_block_error']):>7}  "
        f"{keep} {tensor['reason']}"
    )


def sweep(manifest_path, taus):
    """Re-decide every tensor at each candidate threshold, without rescoring anything.

    The sweep is exact rather than approximate: ``decide`` reads only ``relative_error``,
    ``noise_ratio``, ``worst_block_error`` and ``collapsed_fraction``, and the manifest records all
    four per tensor. So replaying the recorded evidence through the real decision function gives
    the same verdicts a fresh run at that threshold would, at no quantization cost -- which is what
    makes it practical to look at the neighbourhood of a threshold instead of one point.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    recorded = manifest["policy"]
    if not taus:
        taus = _bracketing_taus(manifest, recorded["noise_ratio_tau"])

    print("\n## STEP 5 -- threshold sweep on noise_ratio_tau")
    print(f"  {'tau':>6}  {'demoted':>7}  {'converted':>9}  reasons")
    counts = {}
    for tau in sorted(taus):
        policy = PrecisionPolicy.build(
            precision=recorded["precision"],
            fallback=recorded["fallback"],
            noise_ratio_tau=tau,
            reconstruction_tau=recorded["reconstruction_tau"],
            worst_block_tau=recorded["worst_block_tau"],
            outlier_veto_ratio=recorded["outlier_veto_ratio"],
            fp8_block_shape=None,
        )
        decisions = [decide(tensor["fqn"], policy, *_evidence(tensor)) for tensor in manifest["tensors"]]
        demoted = sum(decision.keep_in_fallback for decision in decisions)
        counts[tau] = demoted
        reasons = sorted({decision.reason for decision in decisions if decision.keep_in_fallback})
        marker = "  <-- selected" if math.isclose(tau, recorded["noise_ratio_tau"]) else ""
        print(f"  {tau:>6.3f}  {demoted:>7}  {len(decisions) - demoted:>9}  {','.join(reasons) or '-'}{marker}")

    _interpret(manifest, recorded, counts)


def _interpret(manifest, recorded, counts):
    """Say what the sweep means, since "demote everything" and "demote nothing" both look like bugs.

    Both extremes are legitimate outcomes and both are also what a mis-set threshold produces, so
    the distinguishing information -- where the measured distribution actually sits relative to the
    chosen threshold -- is worth stating rather than leaving the reader to infer from the table.
    """
    total = len(manifest["tensors"])
    selected = counts.get(recorded["noise_ratio_tau"])
    if selected is None or not counts:
        return

    if selected == total and min(counts.values()) < total:
        release = min(tau for tau, demoted in counts.items() if demoted < total)
        print(
            f"\n  Note: at the selected tau={recorded['noise_ratio_tau']} every candidate demotes, so "
            f"compiling with\n  this list is equivalent to not requesting {recorded['precision']} at all. The "
            f"measured ratios all\n  sit above it -- the distribution starts to split near tau={release}. Real "
            "weights are\n  heavier-tailed than a gaussian, so a ratio slightly above 1.0 is expected rather "
            "than\n  anomalous; a threshold below the whole distribution cannot discriminate within it."
        )
    elif selected == total:
        print(
            f"\n  Note: every candidate demotes at every threshold tried, and the reasons column says why.\n"
            f"  If it reads 'reconstruction_error' the absolute bound is gating ahead of the ratio, and\n"
            f"  --reconstruction-tau is the knob; if it reads 'incompressible', {recorded['precision']} is\n"
            "  genuinely too coarse for this model."
        )
    elif selected == 0:
        print(
            "\n  Note: nothing demoted, so the generated file is empty and compiling with it changes\n"
            "  nothing. That is a legitimate result -- every weight survived the round trip -- but it is\n"
            "  also what a mis-scoped run looks like, so confirm the candidate count above is plausible."
        )


def _bracketing_taus(manifest, selected):
    """Quantiles of the observed ``noise_ratio``, plus the threshold actually used.

    A fixed grid is the wrong default here: where the interesting thresholds lie depends on the
    model and the format, and a grid chosen for one lands entirely on one side of the distribution
    for another. Sampling the distribution the run just measured puts the boundary on screen
    whatever the model turns out to look like.
    """
    ratios = sorted(tensor["noise_ratio"] for tensor in manifest["tensors"] if tensor["noise_ratio"] is not None)
    if not ratios:
        return [selected]
    quantiles = [ratios[int(fraction * (len(ratios) - 1))] for fraction in (0.02, 0.25, 0.5, 0.75, 0.98)]
    return sorted({round(tau, 3) for tau in quantiles + [selected]})


def _evidence(tensor):
    """Rebuild the ``(report, outlier_stats)`` pair ``decide`` needs from a manifest row.

    ``relative_error`` absent means the tensor was never measurable -- an all-zero weight -- and a
    ``None`` report is exactly how that is expressed, so it keeps reporting as ``unmeasurable`` at
    every threshold instead of quietly becoming convertible.

    The fields left as ``nan``/``0`` below are audit-only: the manifest does not record them and
    ``decide`` does not read them.
    """
    if tensor["relative_error"] is None:
        report = None
    else:
        report = ReconstructionReport(
            relative_error=tensor["relative_error"],
            noise_ratio=tensor["noise_ratio"],
            worst_block_error=tensor["worst_block_error"],
            collapsed_fraction=tensor["collapsed_fraction"],
            p999_block_error=math.nan,
            max_abs_error=math.nan,
            num_elements=0,
        )

    outlier_stats = None
    if tensor["outlier_ratio"] is not None:
        outlier_stats = OutlierStats(
            ratio=tensor["outlier_ratio"],
            max_abs=math.nan,
            argmax_channel=-1,
            num_samples=0,
        )
    return report, outlier_stats


def _fmt(value):
    return "-" if value is None else f"{value:.4f}"


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = build_settings(args)
    npi_path, manifest_path = score_and_compile(args, settings) if args.compile else score_only(args, settings)

    report(manifest_path, npi_path, args.top)
    if not args.no_sweep:
        sweep(manifest_path, args.tau_sweep)

    if not args.compile:
        print("\n## STEP 6 -- compile with the list applied (needs Cloud AI 100 hardware)")
        print(
            f"  model.compile(prefill_seq_len={args.prefill_seq_len}, ctx_len={args.ctx_len}, "
            f"num_cores={args.num_cores}, mxfp6_matmul=True,\n"
            f"                node_precision_info={npi_path!r})"
        )
        print("  ...or re-run this script with --compile to have compile() do it for you.")


if __name__ == "__main__":
    main()
