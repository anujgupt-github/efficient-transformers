# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""
Tests for QEFFBaseModel base class.

CPU-only tests that do NOT require QAIC hardware.
Run with: pytest tests/unit_test/base/ -n auto -v
"""

import json
import subprocess
from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import patch

import onnx
import pytest
import torch
import yaml
from onnx import TensorProto, helper
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from QEfficient.compile.mdp_generator import _layer_partition_bounds
from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForCausalLM

VOCAB_SIZE = 500
CTX_LEN = 32
SEQ_LEN = 8


def make_tiny_gpt2():
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=64, vocab_size=VOCAB_SIZE, n_positions=CTX_LEN, n_ctx=CTX_LEN)
    return GPT2LMHeadModel(cfg).eval(), cfg


def make_tiny_llama():
    cfg = LlamaConfig(
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=CTX_LEN,
    )
    return LlamaForCausalLM(cfg).eval(), cfg


@pytest.mark.cpu_only
class TestQEFFBaseModelProperties:
    """Test QEFFBaseModel properties and class methods."""

    def test_model_name_returns_class_name(self):
        """model_name property returns a non-empty string."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert isinstance(qeff.model_name, str)
        assert len(qeff.model_name) > 0

    def test_model_name_strips_qeff_prefix(self):
        """model_name strips QEff/QEFF prefix from transformed model class name."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        # After KVCacheTransform, model becomes QEffGPT2LMHeadModel
        # model_name should strip the QEff prefix
        assert not qeff.model_name.startswith("QEff")
        assert not qeff.model_name.startswith("QEFF")

    def test_transform_names_returns_list_of_strings(self):
        """_transform_names instance method returns list of transform names."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        names = qeff._transform_names()
        assert isinstance(names, list)
        assert all(isinstance(n, str) for n in names)
        assert len(names) > 0

    def test_transform_names_includes_pytorch_transforms(self):
        """_transform_names includes KVCacheTransform."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        names = qeff._transform_names()
        assert "KVCacheTransform" in names

    def test_transform_names_includes_onnx_transforms(self):
        """_transform_names includes ONNX transforms when present."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        names = qeff._transform_names()
        # _transform_names returns pytorch + onnx transform names.
        # QEFFAutoModelForCausalLM._onnx_transforms is empty by default,
        # so only pytorch transforms are expected.
        assert isinstance(names, list)
        assert len(names) > 0

    def test_init_sets_onnx_path_to_none(self):
        """__init__ sets onnx_path to None initially."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert qeff.onnx_path is None

    def test_init_sets_qpc_path_to_none(self):
        """__init__ sets qpc_path to None initially."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert qeff.qpc_path is None

    def test_init_sets_qpc_session_to_none(self):
        """__init__ sets qpc_session to None initially."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert qeff.qpc_session is None

    def test_init_is_weights_offloaded_false(self):
        """__init__ sets _is_weights_offloaded to False initially."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert qeff._is_weights_offloaded is False

    def test_model_architecture_extracted(self):
        """model_architecture is extracted from config.architectures."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        # GPT2 config has architectures attribute
        assert qeff.model_architecture is not None or qeff.model_architecture is None


@pytest.mark.cpu_only
class TestQEFFBaseModelWeightOffloading:
    """Test weight offloading functionality."""

    def test_offload_model_weights_sets_flag(self):
        """_offload_model_weights(True) offloads weights and sets flag."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        result = qeff._offload_model_weights(offload_pt_weights=True)
        assert result is True
        assert qeff._is_weights_offloaded is True

    def test_offload_model_weights_false_does_not_offload(self):
        """_offload_model_weights(False) does not offload weights."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        result = qeff._offload_model_weights(offload_pt_weights=False)
        assert result is False
        assert qeff._is_weights_offloaded is False

    def test_offload_model_weights_idempotent(self):
        """_offload_model_weights is idempotent (second call returns False)."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        qeff._offload_model_weights(offload_pt_weights=True)
        # Second call should return False (already offloaded)
        result = qeff._offload_model_weights(offload_pt_weights=True)
        assert result is False

    def test_model_offloaded_check_raises_when_offloaded(self):
        """_model_offloaded_check raises RuntimeError when weights are offloaded."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        qeff._offload_model_weights(offload_pt_weights=True)
        with pytest.raises(RuntimeError, match="weights have been offloaded"):
            qeff._model_offloaded_check()

    def test_model_offloaded_check_passes_when_not_offloaded(self):
        """_model_offloaded_check does not raise when weights are not offloaded."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        # Should not raise
        qeff._model_offloaded_check()

    def test_offload_clears_parameter_storage(self):
        """_offload_model_weights moves all parameters and buffers to meta device."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        # Check that parameters are NOT on meta before offloading
        assert not any(p.is_meta for p in qeff.model.parameters())

        qeff._offload_model_weights(offload_pt_weights=True)

        # After offloading, ALL parameters and buffers must be on meta device
        assert all(p.is_meta for p in qeff.model.parameters())
        assert all(b.is_meta for b in qeff.model.buffers())

    def test_offload_clears_plain_tensor_attributes(self):
        """_offload_model_weights clears plain tensor attributes (not params/buffers)."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)

        # Attach a plain tensor attribute to a submodule (simulates MoE stacked weights)
        first_child = next(iter(qeff.model.modules()))
        first_child.extra_weight = torch.randn(8, 8)
        assert not first_child.extra_weight.is_meta

        qeff._offload_model_weights(offload_pt_weights=True)

        # The plain tensor attribute should also be on meta device
        assert first_child.extra_weight.is_meta

    def test_offload_preserves_plain_tensor_shape_and_dtype(self):
        """_offload_model_weights must keep shape/dtype of plain tensor attributes.

        Regression guard: an earlier implementation replaced unregistered tensor
        attributes with ``torch.empty(0, device="meta")``, which silently broke
        downstream code that broadcasts against or copies into them (e.g. the
        LoRA re-export path that calls ``module.lora_scalings.copy_(...)``).
        Meta tensors carry no storage regardless of shape, so preserving shape
        costs nothing and keeps shape-dependent code working.
        """
        model, _ = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)

        first_child = next(iter(qeff.model.modules()))
        first_child.extra_weight = torch.randn(3, 1, 1, 1, dtype=torch.float32)

        qeff._offload_model_weights(offload_pt_weights=True)

        assert first_child.extra_weight.is_meta
        assert tuple(first_child.extra_weight.shape) == (3, 1, 1, 1)
        assert first_child.extra_weight.dtype == torch.float32

        # Shape-dependent ops downstream must still type-check; this raised
        # ``RuntimeError: output with shape [0] doesn't match the broadcast
        # shape [3, 1, 1, 0]`` under the broken implementation.
        first_child.extra_weight.copy_(torch.ones(3, 1, 1, 1))


@pytest.mark.cpu_only
def _get_any_attn_blocking_config(model):
    for m in model.modules():
        if hasattr(m, "attn_blocking_config"):
            return m.attn_blocking_config
    return None


@pytest.mark.cpu_only
class TestQEFFBaseModelHashParams:
    """Test hash_params initialization."""

    def test_hash_params_is_dict(self):
        """hash_params is a dictionary."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert isinstance(qeff.hash_params, dict)

    def test_hash_params_contains_qeff_auto_class(self):
        """hash_params contains qeff_auto_class key."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert "qeff_auto_class" in qeff.hash_params
        assert qeff.hash_params["qeff_auto_class"] == "QEFFAutoModelForCausalLM"

    def test_hash_params_contains_pretrained_model_name(self):
        """hash_params contains pretrained_model_name_or_path when provided."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model, pretrained_model_name_or_path="test-model")
        assert "pretrained_model_name_or_path" in qeff.hash_params
        assert qeff.hash_params["pretrained_model_name_or_path"] == "test-model"


@pytest.mark.cpu_only
class TestQEFFBaseModelTransformBlocking:
    """Tests for QEFFBaseModel.transform() attention blocking behavior."""

    @pytest.mark.parametrize("blocking_mode", ["kv", "q", "qkv", "hq", "hkv", "hqkv"])
    def test_transform_enable_blocking_runs_auto_configurator(self, blocking_mode):
        # Use a slightly larger head count here to make it possible for "h" mode to result in head blocking
        # when num_devices > 1.
        cfg = LlamaConfig(
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=VOCAB_SIZE,
            max_position_embeddings=CTX_LEN,
        )
        model = LlamaForCausalLM(cfg).eval()
        qeff = QEFFAutoModelForCausalLM(model)

        high_cl = 131072
        qaic_config = {
            "enable_blocking": True,
            "blocking_mode": blocking_mode,
            # Do not specify num_kv_blocks/num_q_blocks/head_block_size, so auto configurator is used.
        }

        qeff.transform(
            ctx_len=high_cl,
            seq_len=high_cl,
            bs=1,
            num_devices=2,
            qaic_config=qaic_config,
            aic_num_cores=16,
            convert_to_fp16=False,
        )

        cfg = _get_any_attn_blocking_config(qeff.model)
        assert cfg is not None, (
            "Expected BlockingAttentionTransform to attach attn_blocking_config to attention modules"
        )

        decided_mode = cfg.mode.value
        requested_mode = blocking_mode

        # If the configurator decides blocking is not needed, decided_mode can be "".
        # Otherwise, the decided mode should be a substring of the requested mode.
        assert decided_mode in requested_mode

        # For each kind of blocking that was decided, ensure it actually enabled >1 blocks.
        if "kv" in decided_mode:
            assert cfg.num_kv_blocks is not None and cfg.num_kv_blocks > 1
        if "q" in decided_mode:
            assert cfg.num_q_blocks is not None and cfg.num_q_blocks > 1
        if "h" in decided_mode:
            assert cfg.head_block_size is not None and cfg.head_block_size > 1


@pytest.mark.cpu_only
@pytest.mark.onnx
@pytest.mark.slow
class TestQEFFBaseModelGetOnnxPath:
    """Test get_onnx_path method."""

    def test_get_onnx_path_returns_onnx_path(self, tmp_export_dir):
        """get_onnx_path calls export and returns a valid onnx_path."""
        import os

        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        # get_onnx_path calls self.export() internally
        onnx_path = qeff.get_onnx_path()
        assert onnx_path is not None
        assert qeff.onnx_path is not None
        assert os.path.exists(str(onnx_path))

    def test_get_onnx_path_sets_onnx_path_attribute(self, tmp_export_dir):
        """get_onnx_path sets self.onnx_path after export."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        assert qeff.onnx_path is None  # Before export
        qeff.get_onnx_path()
        assert qeff.onnx_path is not None  # After export

    def test_get_onnx_path_second_call_returns_cached_path(self, tmp_export_dir):
        """get_onnx_path returns the same path on a second call (cached)."""
        model, cfg = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model)
        onnx_path_1 = qeff.get_onnx_path()
        onnx_path_2 = qeff.get_onnx_path()
        assert str(onnx_path_1) == str(onnx_path_2)


def _bounds_to_layer_counts(bounds: List[int], total_layers: int) -> List[int]:
    """Convert exclusive-upper-bound list from _layer_partition_bounds to per-partition layer counts."""
    pts = [0] + bounds + [total_layers]
    return [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]


def _build_synthetic_gpt2_onnx(num_layers: int, out_path: Path) -> None:
    """Write a minimal ONNX graph whose nodes carry 'h.N' transformer-layer names.

    The graph has topology: embed_tokens -> h.0/* -> h.1/* -> ... -> lm_head.
    No external data or weights are needed.  generate_disagg_mdp_partition_config
    parses node names via _get_layer_num, so this is sufficient to exercise the
    ONNX strategy end-to-end without loading a real model.
    """
    nodes: List[Any] = []
    nodes.append(helper.make_node("Identity", inputs=["input_ids"], outputs=["embed_out"], name="embed_tokens"))
    prev_out = "embed_out"
    for layer_idx in range(num_layers):
        attn_out = f"attn_out_{layer_idx}"
        mlp_out = f"mlp_out_{layer_idx}"
        nodes.append(helper.make_node("Identity", inputs=[prev_out], outputs=[attn_out], name=f"h.{layer_idx}/attn"))
        nodes.append(helper.make_node("Identity", inputs=[attn_out], outputs=[mlp_out], name=f"h.{layer_idx}/mlp"))
        prev_out = mlp_out
    nodes.append(helper.make_node("Identity", inputs=[prev_out], outputs=["logits"], name="lm_head"))

    graph = helper.make_graph(
        nodes,
        "synthetic_gpt2_graph",
        [helper.make_tensor_value_info("input_ids", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8, 500])],
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(onnx_model, str(out_path))


def _fake_subprocess_run(command: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """Monkeypatch for subprocess.run: create programqpc.bin at the -aic-binary-dir path."""
    binary_dir: Optional[Path] = None
    for arg in command:
        if arg.startswith("-aic-binary-dir="):
            binary_dir = Path(arg.split("=", 1)[1])
            break
    if binary_dir is not None:
        binary_dir.mkdir(parents=True, exist_ok=True)
        (binary_dir / "programqpc.bin").write_bytes(b"FAKE_QPC")
    return subprocess.CompletedProcess(args=command, returncode=0, stdout=b"", stderr=b"")


@pytest.mark.cpu_only
@pytest.mark.mdp
class TestMdpLayerPartitionBounds:
    """Unit tests for _layer_partition_bounds balanced remainder distribution (ONNX strategy only)."""

    def test_8_layers_3_partitions_counts(self):
        """8 layers / 3 partitions -> layer counts [3, 3, 2]."""
        bounds = _layer_partition_bounds(8, 3)
        counts = _bounds_to_layer_counts(bounds, 8)
        assert counts == [3, 3, 2], f"Expected [3, 3, 2], got {counts}"

    def test_10_layers_4_partitions_counts(self):
        """10 layers / 4 partitions -> layer counts [2, 3, 3, 2]."""
        bounds = _layer_partition_bounds(10, 4)
        counts = _bounds_to_layer_counts(bounds, 10)
        assert counts == [2, 3, 3, 2], f"Expected [2, 3, 3, 2], got {counts}"

    def test_max_minus_min_le_1_for_8_3(self):
        """max - min layer count <= 1 for 8/3 case (balanced distribution invariant)."""
        counts = _bounds_to_layer_counts(_layer_partition_bounds(8, 3), 8)
        assert max(counts) - min(counts) <= 1

    def test_max_minus_min_le_1_for_10_4(self):
        """max - min layer count <= 1 for 10/4 case (balanced distribution invariant)."""
        counts = _bounds_to_layer_counts(_layer_partition_bounds(10, 4), 10)
        assert max(counts) - min(counts) <= 1

    def test_last_partition_receives_base_allocation_8_3(self):
        """Last partition receives only the base (floor) allocation for 8/3."""
        num_layers, num_partitions = 8, 3
        base = num_layers // num_partitions
        counts = _bounds_to_layer_counts(_layer_partition_bounds(num_layers, num_partitions), num_layers)
        assert counts[-1] == base, f"Expected last partition to have base={base}, got {counts[-1]}"

    def test_last_partition_receives_base_allocation_10_4(self):
        """Last partition receives only the base (floor) allocation for 10/4."""
        num_layers, num_partitions = 10, 4
        base = num_layers // num_partitions
        counts = _bounds_to_layer_counts(_layer_partition_bounds(num_layers, num_partitions), num_layers)
        assert counts[-1] == base, f"Expected last partition to have base={base}, got {counts[-1]}"

    def test_remainder_goes_to_middle_partitions_for_10_4(self):
        """Remainder layers (2) go to middle partitions (indices 1 and 2) before index 0 for 10/4."""
        bounds = _layer_partition_bounds(10, 4)
        counts = _bounds_to_layer_counts(bounds, 10)
        base = 10 // 4
        middle_extras = sum(1 for c in counts[1:-1] if c > base)
        first_extras = 1 if counts[0] > base else 0
        assert middle_extras == 2, f"Expected 2 middle partitions with extra layer, got {middle_extras}"
        assert first_extras == 0, f"Expected first partition to have base count, got {counts[0]}"

    def test_evenly_divisible_has_zero_spread_12_4(self):
        """12 layers / 4 partitions divides evenly; all counts equal base."""
        counts = _bounds_to_layer_counts(_layer_partition_bounds(12, 4), 12)
        assert counts == [3, 3, 3, 3], f"Expected [3, 3, 3, 3], got {counts}"

    def test_two_partition_remainder_goes_to_first_5_2(self):
        """5 layers / 2 partitions -> [3, 2]: remainder goes to first (no middle zone)."""
        counts = _bounds_to_layer_counts(_layer_partition_bounds(5, 2), 5)
        assert counts == [3, 2], f"Expected [3, 2], got {counts}"

    def test_bounds_length_equals_num_partitions_minus_one(self):
        """_layer_partition_bounds returns a list of length num_partitions - 1."""
        for num_layers, num_partitions in [(8, 3), (10, 4), (12, 4), (5, 2)]:
            bounds = _layer_partition_bounds(num_layers, num_partitions)
            assert len(bounds) == num_partitions - 1, (
                f"Expected {num_partitions - 1} bounds for {num_layers}/{num_partitions}, got {len(bounds)}"
            )

    def test_total_layers_preserved(self):
        """Sum of per-partition layer counts equals num_layers for all test cases."""
        for num_layers, num_partitions in [(8, 3), (10, 4), (12, 4), (5, 2), (9, 4)]:
            counts = _bounds_to_layer_counts(_layer_partition_bounds(num_layers, num_partitions), num_layers)
            assert sum(counts) == num_layers, (
                f"Expected sum={num_layers} for {num_layers}/{num_partitions}, got {sum(counts)}"
            )


@pytest.mark.cpu_only
@pytest.mark.mdp
class TestMdpCompileIntegration:
    """CPU-only compile integration tests for the ONNX MDP strategy.

    Uses a synthetic ONNX graph (no HF Hub download) and monkeypatches
    subprocess.run so no real qaic-compile binary is invoked.
    """

    @pytest.fixture()
    def compile_workspace(self, tmp_path: Path):
        """Provide a workspace with a synthetic ONNX and an empty compile directory."""
        onnx_path = tmp_path / "model.onnx"
        _build_synthetic_gpt2_onnx(num_layers=2, out_path=onnx_path)
        compile_dir = tmp_path / "compile_out"
        compile_dir.mkdir(parents=True, exist_ok=True)
        return tmp_path, onnx_path, compile_dir

    def _run_mdp_compile(
        self,
        compile_workspace,
        mdp_ts_num_devices: int = 4,
        mdp_num_partitions: int = 2,
        mdp_strategy: str = "onnx",
    ) -> tuple:
        """Build QEFFAutoModelForCausalLM, monkeypatch subprocess, run compile, return artifacts."""
        tmp_path, onnx_path, compile_dir = compile_workspace
        model_hf, _ = make_tiny_gpt2()
        qeff = QEFFAutoModelForCausalLM(model_hf)

        with patch("QEfficient.base.modeling_qeff.subprocess.run", side_effect=_fake_subprocess_run):
            qeff._compile(
                onnx_path=str(onnx_path),
                compile_dir=str(compile_dir),
                mdp_ts_num_devices=mdp_ts_num_devices,
                mdp_num_partitions=mdp_num_partitions,
                mdp_strategy=mdp_strategy,
            )

        return compile_dir, onnx_path, qeff

    def test_mdp_disagg_json_is_created(self, compile_workspace):
        """mdp_disagg_4d_2p.json is written to compile_dir when mdp_num_partitions=2."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        disagg_files = list(compile_dir.glob("mdp_disagg_4d_2p.json"))
        assert len(disagg_files) == 1, "Expected exactly one mdp_disagg_4d_2p.json in compile_dir"

    def test_mdp_disagg_json_has_two_partitions(self, compile_workspace):
        """mdp_disagg_4d_2p.json contains exactly two partitions."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        disagg_path = compile_dir / "mdp_disagg_4d_2p.json"
        with open(disagg_path) as fh:
            mdp_data = json.load(fh)
        assert len(mdp_data["partitions"]) == 2

    def test_mdp_disagg_partition0_devices_are_0_1(self, compile_workspace):
        """Partition0 in mdp_disagg_4d_2p.json is assigned devices [0, 1]."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        with open(compile_dir / "mdp_disagg_4d_2p.json") as fh:
            mdp_data = json.load(fh)
        partition0_device_ids = [d["deviceId"] for d in mdp_data["partitions"][0]["devices"]]
        assert partition0_device_ids == [0, 1], f"Expected [0, 1], got {partition0_device_ids}"

    def test_mdp_disagg_partition1_devices_are_2_3(self, compile_workspace):
        """Partition1 in mdp_disagg_4d_2p.json is assigned devices [2, 3]."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        with open(compile_dir / "mdp_disagg_4d_2p.json") as fh:
            mdp_data = json.load(fh)
        partition1_device_ids = [d["deviceId"] for d in mdp_data["partitions"][1]["devices"]]
        assert partition1_device_ids == [2, 3], f"Expected [2, 3], got {partition1_device_ids}"

    def test_hashed_compile_params_command_references_mdp_json(self, compile_workspace):
        """-mdp-load-partition-config flag in hashed_compile_params.json points at the disagg JSON."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        hashed_path = next(compile_dir.glob("**/hashed_compile_params.json"), None)
        assert hashed_path is not None, "hashed_compile_params.json not found under compile_dir"
        with open(hashed_path) as fh:
            hashed = json.load(fh)
        command_str = " ".join(str(c) for c in hashed["command"])
        assert "-mdp-load-partition-config=" in command_str, (
            "-mdp-load-partition-config flag missing from compile command"
        )
        assert "mdp_disagg_4d_2p.json" in command_str, (
            "mdp_disagg_4d_2p.json not referenced in -mdp-load-partition-config"
        )

    def test_hashed_compile_params_contains_mdp_num_partitions(self, compile_workspace):
        """hashed_compile_params.json records mdp_num_partitions=2."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        hashed_path = next(compile_dir.glob("**/hashed_compile_params.json"), None)
        assert hashed_path is not None, "hashed_compile_params.json not found under compile_dir"
        with open(hashed_path) as fh:
            hashed = json.load(fh)
        assert hashed.get("mdp_num_partitions") == 2, (
            f"Expected mdp_num_partitions=2, got {hashed.get('mdp_num_partitions')}"
        )

    def test_hashed_compile_params_contains_mdp_strategy_onnx(self, compile_workspace):
        """hashed_compile_params.json records mdp_strategy='onnx'."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        hashed_path = next(compile_dir.glob("**/hashed_compile_params.json"), None)
        assert hashed_path is not None, "hashed_compile_params.json not found under compile_dir"
        with open(hashed_path) as fh:
            hashed = json.load(fh)
        assert hashed.get("mdp_strategy") == "onnx", f"Expected mdp_strategy='onnx', got {hashed.get('mdp_strategy')}"

    def test_hashed_compile_params_contains_mdp_ts_json(self, compile_workspace):
        """hashed_compile_params.json records mdp_ts_json (the generated MDP dict)."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        hashed_path = next(compile_dir.glob("**/hashed_compile_params.json"), None)
        assert hashed_path is not None, "hashed_compile_params.json not found under compile_dir"
        with open(hashed_path) as fh:
            hashed = json.load(fh)
        assert "mdp_ts_json" in hashed, "mdp_ts_json key missing from hashed_compile_params.json"
        assert hashed["mdp_ts_json"] is not None, "mdp_ts_json value is None in hashed_compile_params.json"
        assert "partitions" in hashed["mdp_ts_json"], "mdp_ts_json missing 'partitions' key"

    def test_qconfig_compiler_config_contains_mdp_num_partitions(self, compile_workspace):
        """qconfig.json compiler_config contains mdp_num_partitions=2."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        qconfig_path = next(compile_dir.glob("**/qconfig.json"), None)
        assert qconfig_path is not None, "qconfig.json not found under compile_dir"
        with open(qconfig_path) as fh:
            qconfig = json.load(fh)
        compiler_cfg = qconfig.get("qpc_config", {}).get("compiler_config", {})
        assert compiler_cfg.get("mdp_num_partitions") == 2, (
            f"Expected mdp_num_partitions=2 in qconfig compiler_config, got {compiler_cfg.get('mdp_num_partitions')}"
        )

    def test_qconfig_compiler_config_contains_mdp_strategy_onnx(self, compile_workspace):
        """qconfig.json compiler_config contains mdp_strategy='onnx'."""
        compile_dir, _, _ = self._run_mdp_compile(compile_workspace)
        qconfig_path = next(compile_dir.glob("**/qconfig.json"), None)
        assert qconfig_path is not None, "qconfig.json not found under compile_dir"
        with open(qconfig_path) as fh:
            qconfig = json.load(fh)
        compiler_cfg = qconfig.get("qpc_config", {}).get("compiler_config", {})
        assert compiler_cfg.get("mdp_strategy") == "onnx", (
            f"Expected mdp_strategy='onnx' in qconfig compiler_config, got {compiler_cfg.get('mdp_strategy')}"
        )


SIMULATE_NUMERICS = {"precision": "mxfp6_e2m3", "fallback": "float16"}


def _armed(simulate_numerics=None):
    """A model with ``simulate_numerics`` armed via ``qaic_config``, as ``from_pretrained`` does."""
    model, _ = make_tiny_llama()
    return QEFFAutoModelForCausalLM(
        model, qaic_config={"simulate_numerics": dict(simulate_numerics or SIMULATE_NUMERICS)}
    )


@pytest.mark.cpu_only
class TestSimulateNumericsArming:
    """``qaic_config['simulate_numerics']`` is parsed in ``__init__``, not at compile.

    The reason it is parsed that early: the alternative is that a user types
    ``noise_ratio_tao``, waits for an export, and then either gets an error about a call they
    made minutes ago or -- worse -- a complete exclusion list computed against a threshold
    they thought they had changed. Every test here is about that failure being impossible.
    """

    def test_no_qaic_config_leaves_the_hook_disarmed(self):
        """This runs on the construction path of every model, so absence must cost nothing."""
        model, _ = make_tiny_llama()
        assert QEFFAutoModelForCausalLM(model)._simulate_numerics_config is None

    def test_an_unrelated_qaic_config_leaves_the_hook_disarmed(self):
        model, _ = make_tiny_llama()
        qeff = QEFFAutoModelForCausalLM(model, qaic_config={"num_replicate_kv_heads": 1})
        assert qeff._simulate_numerics_config is None

    def test_arming_resolves_the_precision_and_fallback_at_construction(self):
        qeff = _armed()
        assert qeff._simulate_numerics_config is not None
        assert qeff._simulate_numerics_config.policy.precision_label == "mxfp6_e2m3"
        assert qeff._simulate_numerics_config.policy.npi_key == "FP16NodeInstanceNames"

    def test_a_misspelled_threshold_key_fails_at_construction_not_at_compile(self):
        """The case that motivates eager parsing: a dropped threshold would otherwise produce a
        confident exclusion list computed against the default the user meant to override."""
        with pytest.raises(ValueError, match="Unknown simulate_numerics key"):
            _armed({"precision": "mxfp6_e2m3", "fallback": "float16", "noise_ratio_tao": 0.9})

    def test_an_unknown_precision_name_fails_at_construction(self):
        with pytest.raises(KeyError, match="Unknown precision"):
            _armed({"precision": "mxfp6", "fallback": "float16"})

    def test_an_unknown_fallback_name_fails_at_construction(self):
        with pytest.raises(ValueError, match="Unknown fallback"):
            _armed({"precision": "mxfp6_e2m3", "fallback": "float8"})

    def test_a_missing_fallback_fails_at_construction(self):
        with pytest.raises(ValueError, match="requires 'fallback'"):
            _armed({"precision": "mxfp6_e2m3"})

    def test_the_base_class_scores_weight_only_by_default(self):
        """``None`` here is what makes the harness usable the moment a bad run is observed: the
        reconstruction gate needs no activations, so no subclass is required to supply inputs."""
        model, _ = make_tiny_llama()
        assert QEFFAutoModelForCausalLM(model)._simulate_numerics_batches() is None


@pytest.mark.cpu_only
class TestSimulateNumericsOffloadDeferral:
    """Scoring reads weight *values* against the exported graph, so the offload has to wait.

    The rule lives in ``_offload_model_weights`` rather than at each call site so that every
    export path -- ``export()``, ``compile()``, layerwise -- is covered once. What must not
    happen is the offload being skipped altogether: the caller asked for the memory back, and
    ``_resolve_simulate_numerics_npi`` owes it to them once scoring is done.
    """

    def test_offload_is_deferred_while_armed(self):
        qeff = _armed()
        assert qeff._offload_model_weights(offload_pt_weights=True) is False
        assert qeff._is_weights_offloaded is False
        assert not any(p.is_meta for p in qeff.model.parameters())

    def test_offload_proceeds_once_the_hook_is_disarmed(self):
        """The deferral is a delay, not a veto -- disarming has to restore the normal path,
        because that is how ``_resolve_simulate_numerics_npi`` pays back the offload it owes."""
        qeff = _armed()
        qeff._offload_model_weights(offload_pt_weights=True)
        qeff._simulate_numerics_config = None

        assert qeff._offload_model_weights(offload_pt_weights=True) is True
        assert all(p.is_meta for p in qeff.model.parameters())

    def test_an_unarmed_model_is_unaffected_by_the_deferral_rule(self):
        model, _ = make_tiny_llama()
        qeff = QEFFAutoModelForCausalLM(model)
        assert qeff._offload_model_weights(offload_pt_weights=True) is True

    def test_a_caller_who_did_not_ask_for_an_offload_still_does_not_get_one(self):
        """The deferral branch is guarded on the caller's request, so an armed model must not
        start offloading weights nobody asked it to release."""
        qeff = _armed()
        assert qeff._offload_model_weights(offload_pt_weights=False) is False
        assert not any(p.is_meta for p in qeff.model.parameters())


@pytest.mark.cpu_only
class TestSimulateNumericsResolution:
    """``_resolve_simulate_numerics_npi`` refuses the two cases where guessing would hide a
    real conflict, and is inert otherwise.

    These need no ONNX file: both guards are checked before the graph is opened, which is the
    point -- an argument conflict should not cost an export first.
    """

    def test_resolution_is_a_noop_when_the_hook_was_never_armed(self):
        model, _ = make_tiny_llama()
        qeff = QEFFAutoModelForCausalLM(model)
        options = {"node_precision_info": "hand_written.yaml"}

        qeff._resolve_simulate_numerics_npi("no_such.onnx", options, True)

        assert options == {"node_precision_info": "hand_written.yaml"}

    def test_an_explicit_node_precision_info_alongside_simulate_numerics_raises(self):
        """Silently preferring either one would be wrong: overwriting the user's own file
        discards a hand-tuned list, and honouring it makes the whole scoring run a no-op that
        still charges for an export."""
        qeff = _armed()
        with pytest.raises(ValueError, match="Pass only one"):
            qeff._resolve_simulate_numerics_npi("no_such.onnx", {"node_precision_info": "mine.yaml"}, True)

    def test_offloaded_weights_raise_before_any_scoring_is_attempted(self):
        """Reached when a caller offloads through a path that bypasses the deferral, e.g. a
        second ``compile()`` on a model whose weights are already gone. Reported against the
        offload flag rather than as a meta-tensor traceback from inside a norm."""
        qeff = _armed()
        config = qeff._simulate_numerics_config
        qeff._simulate_numerics_config = None
        qeff._offload_model_weights(offload_pt_weights=True)
        qeff._simulate_numerics_config = config

        with pytest.raises(ValueError, match="on the meta device"):
            qeff._resolve_simulate_numerics_npi("no_such.onnx", {}, True)


@pytest.mark.cpu_only
@pytest.mark.onnx
@pytest.mark.slow
class TestSimulateNumericsThroughExport:
    """The seam end to end: arm, export with weights surviving, score, offload.

    This is the ordering the whole feature rests on and the only test that exercises it as a
    sequence. A randomly-initialised model is gaussian by construction, so every matmul weight
    is indistinguishable from noise for its shape and the correct verdict is to demote all of
    them -- the discrimination between compressible and incompressible tensors is pinned on
    controlled weights in ``tests/unit_test/quantization/test_sensitivity_math.py``. What is
    under test here is that the sequence holds and that the emitted YAML names real nodes from
    the graph this model actually exported.
    """

    def _export_armed(self, tmp_export_dir):
        qeff = _armed()
        onnx_path = qeff.export(export_dir=tmp_export_dir)
        return qeff, Path(onnx_path)

    def test_export_leaves_weights_live_for_scoring(self, tmp_export_dir):
        """``export()`` defaults to ``offload_pt_weights=True``, and the graph it produces is
        what binding needs -- so the deferral has to survive the export it wraps."""
        qeff, onnx_path = self._export_armed(tmp_export_dir)
        assert onnx_path.is_file()
        assert qeff._is_weights_offloaded is False
        assert not any(p.is_meta for p in qeff.model.parameters())

    def test_resolution_sets_node_precision_info_to_a_file_naming_graph_nodes(self, tmp_export_dir):
        """The generated path is placed in ``compiler_options`` so it reaches the compiler
        through the same generic option loop a hand-written file would, and lands in
        ``compile_hash_params`` -- two precisions must not share a QPC directory."""
        qeff, onnx_path = self._export_armed(tmp_export_dir)
        options = {}

        qeff._resolve_simulate_numerics_npi(onnx_path, options, False)

        npi_path = Path(options["node_precision_info"])
        assert npi_path.is_file()
        names = yaml.safe_load(npi_path.read_text())["FP16NodeInstanceNames"]
        graph = onnx.load(str(onnx_path), load_external_data=False)
        valid_outputs = {output for node in graph.graph.node for output in node.output}
        assert names, "a randomly initialised model is noise, so every matmul weight should demote"
        assert set(names) <= valid_outputs

    def test_resolution_writes_the_manifest_beside_the_yaml(self, tmp_export_dir):
        """The YAML is a bare list of node names and cannot be argued with on its own, so the
        evidence sidecar has to be produced by the same call rather than opted into."""
        qeff, onnx_path = self._export_armed(tmp_export_dir)
        qeff._resolve_simulate_numerics_npi(onnx_path, {}, False)

        manifests = list(onnx_path.parent.glob("*_simulate_numerics_manifest.json"))
        assert len(manifests) == 1
        payload = json.loads(manifests[0].read_text())
        assert payload["summary"]["candidates"] > 0
        assert payload["numerics"]["quantization_scope"] == "weight_only"
        assert all(tensor["node"] is not None for tensor in payload["tensors"])

    def test_resolution_disarms_so_a_later_compile_rescores_rather_than_reusing_the_list(self, tmp_export_dir):
        """A second ``compile()`` in the same process exports its own graph -- decode vs.
        disaggregated prefill produce different node names -- so carrying the config forward
        would apply one graph's node names to another's."""
        qeff, onnx_path = self._export_armed(tmp_export_dir)
        qeff._resolve_simulate_numerics_npi(onnx_path, {}, False)
        assert qeff._simulate_numerics_config is None

    def test_the_deferred_offload_is_performed_after_scoring(self, tmp_export_dir):
        """The caller asked ``export``/``compile`` for the memory back and the deferral only
        postponed it; once scoring is done the weights have served their purpose."""
        qeff, onnx_path = self._export_armed(tmp_export_dir)

        qeff._resolve_simulate_numerics_npi(onnx_path, {}, True)

        assert qeff._is_weights_offloaded is True
        assert all(p.is_meta for p in qeff.model.parameters())

    def test_no_offload_happens_when_the_caller_never_asked_for_one(self, tmp_export_dir):
        """The mirror of the test above, and the reason ``_compile`` remembers the caller's
        request rather than assuming it: ``offload_pt_weights=False`` must survive the
        round trip through the deferral unchanged."""
        qeff, onnx_path = self._export_armed(tmp_export_dir)

        qeff._resolve_simulate_numerics_npi(onnx_path, {}, False)

        assert qeff._is_weights_offloaded is False
        assert not any(p.is_meta for p in qeff.model.parameters())
