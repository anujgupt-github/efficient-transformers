<p align="center">
  <img src="./docs/image/Qualcomm-Dragonfly-Logo-1068x601.png" alt="Qualcomm Dragonfly logo" width="420" />
</p>

<p align="center">
  <img src="./docs/image/QualcommAIRack.png" alt="Qualcomm Cloud AI rack" width="640" />
</p>


---
# Efficient Transformers: Hugging Face Model Inference on Qualcomm Cloud AI
---

<p align="center">
  <a href="https://quic.github.io/efficient-transformers/">
    <img src="https://img.shields.io/badge/Documentation-Read%20the%20Docs-blue" alt="Documentation" />
  </a>
  <a href="https://quic.github.io/efficient-transformers/source/quick_start.html">
    <img src="https://img.shields.io/badge/Quick%20Start-Get%20Started-green" alt="Quick Start" />
  </a>
  <a href="https://quic.github.io/efficient-transformers/source/validate.html">
    <img src="https://img.shields.io/badge/Validated%20Models-Model%20Coverage-orange" alt="Validated Models" />
  </a>
  <a href="examples">
    <img src="https://img.shields.io/badge/Examples-Browse-purple" alt="Examples" />
  </a>
  <a href="https://www.qualcomm.com/data-center">
    <img src="https://img.shields.io/badge/Qualcomm-Data%20Center-red" alt="Qualcomm Data Center" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-BSD--3--Clause-lightgrey" alt="License: BSD-3-Clause" />
  </a>
</p>

Efficient Transformers adapts Hugging Face Transformers models for efficient inference on Qualcomm Cloud AI Accelerators. It keeps model authoring close to upstream Transformers while handling the PyTorch to ONNX
export, ahead-of-time compile, and on-device runtime path needed for production deployments.

## Why Efficient Transformers?

- **Bring your HF models**: transform supported LLM, VLM, embedding, audio, and diffusion models into Efficient Transformers wrappers.
- **Deploy on Qualcomm Cloud AI**: export ONNX graphs, compile accelerator artifacts, and run generated models on Qualcomm Cloud AI Accelerators.
- **Stay close to upstream**: preserve PyTorch behavior while adding cache, graph, precision, and runtime optimizations.
- **Validate the path**: compare HF PyTorch, Efficient Transformers PyTorch, ONNXRuntime, and device outputs before deployment.

## Deployment Flow

```text
Hugging Face model
      |
      v
Efficient Transformers transform + cache/runtime adaptation
      |
      v
ONNX export -> AOT compile -> Qualcomm Cloud AI inference
```

## Quick Start

Install the library, then use the Python APIs for model transformation, export, compile, and execution control.
Cloud AI Apps SDK setup and device visibility are covered in the [Linux Installation Guide](https://quic.github.io/efficient-transformers/source/installation.html).

```bash
python3.12 -m venv qeff_env
source qeff_env/bin/activate
pip install -U pip
pip install git+https://github.com/quic/efficient-transformers
```

```python
from QEfficient import QEFFAutoModelForCausalLM

model_name = "gpt2"
qeff_model = QEFFAutoModelForCausalLM.from_pretrained(model_name)

qpc_path = qeff_model.compile(
    num_cores=16,
    mxfp6_matmul=True,
)
```

For end-to-end examples, execution snippets, and CLI alternatives, see the [Quick Start Guide](https://quic.github.io/efficient-transformers/source/quick_start.html).

## Model Coverage Snapshot

| Workload | Example model families | Start with |
| --- | --- | --- |
| Text generation | Llama, Qwen, Qwen MoE, Gemma, GLM, GPT-OSS, Mistral, Mixtral | [Text generation examples](examples/text_generation) |
| Vision-language | Qwen VL, Llama vision, InternVL, Molmo, Mistral vision | [Image-text-to-text examples](examples/image_text_to_text) |
| Embeddings and reranking | Text embeddings, Qwen3-VL embedding, Qwen3-VL reranker | [Embedding examples](examples/embeddings), [reranker examples](examples/reranker) |
| Audio | Whisper, wav2vec2 | [Audio examples](examples/audio) |
| Diffusion | WAN video, FLUX image generation | [Diffusers examples](examples/diffusers) |

See [Validated Models](https://quic.github.io/efficient-transformers/source/validate.html) for the full support matrix.

## Explore by Use Case

- **Run LLM inference**: start with [basic text generation](examples/text_generation/basic_inference.py) or the [text generation guide](examples/text_generation).
- **Serve disaggregated workloads**: use the [disaggregated serving examples](examples/disagg_serving) for supported large-model flows.
- **Run multimodal models**: use [image-text-to-text examples](examples/image_text_to_text) for VLM inference and compile flows.
- **Generate embeddings or rerank results**: use [embeddings](examples/embeddings) and [reranker](examples/reranker) examples.
- **Run diffusion and audio workloads**: use [diffusers](examples/diffusers) and [audio](examples/audio) examples.
- **Onboard new model support**: follow the [onboarding guide examples](examples/onboarding_guide) and [contribution guide](CONTRIBUTING.md).

## Contributor Skills

Efficient Transformers includes local skill guides for AI-assisted development workflows under [skills_studio/skills](skills_studio/skills):

- [Model onboarding](skills_studio/skills/qeff-model-onboarding/SKILL.md): classify a new architecture, reuse the closest wrapper family, wire export/runtime/cache, and validate support.
- [Transform authoring](skills_studio/skills/qeff-transform-authoring/SKILL.md): add or review module mappers, mutators, external method mappers, and transform tests.
- [Transformers mainline rebase](skills_studio/skills/transformers-mainline-rebase/SKILL.md): rebase downstream wrappers while preserving PyTorch, ONNX, and runtime parity.

These skills are contributor workflows, not runtime APIs. For human-facing contribution rules, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Latest News :fire:

- [07/2026] Added `dynamo` flag to `QEFFAutoModelForCausalLM.export()` to support `torch.onnx.export` dynamo-based ONNX export for CausalLM models
- [06/2026] Added support for Gemma4 models, [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B), [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- [06/2026] Added support for Qwen3.6 model [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- [06/2026] Added support for Qwen3.5 model[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [06/2026] Added support for Qwen3 VL and Qwen3 MoE VL models, [Qwen/Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct), [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct)
- [06/2026] Added support for GLM-4.5 MoE model and enabled its disaggregated mode [zai-org/GLM-4.5](https://huggingface.co/zai-org/GLM-4.5)
- [06/2026] Enabled disaggregated support for Qwen3 MoE model
- [04/2026] Added WAN non-unified execution support in `QEffWanPipeline` with separate `transformer_high` and `transformer_low` modules
- [04/2026] Added first-block-cache support for WAN non-unified mode and FLUX (`QEffWanPipeline`, `QEffFluxPipeline`)

<details>
<summary>More updates</summary>

- [12/2025] Enabled [disaggregated serving](examples/disagg_serving) for GPT-OSS model
- [12/2025] Added support for wav2vec2 Audio Model [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h)
- [12/2025] Added support for diffuser video generation model [WAN 2.2 Model Card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)
- [12/2025] Added support for diffuser image generation model [FLUX.1 Model Card](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
- [12/2025] Added support for [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)
- [12/2025] Added support for [OpenGVLab/InternVL3_5-1B](https://huggingface.co/OpenGVLab/InternVL3_5-1B)
- [12/2025] Added support for Olmo Model [allenai/OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B)
- [10/2025] Added support for Qwen3 MOE Model [Qwen/Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
- [10/2025] Added support for Qwen2.5VL Multi-Model [Qwen/Qwen2.5-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct)
- [10/2025] Added support for Mistral3 Multi-Model [mistralai/Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)
- [10/2025] Added support for Molmo Multi-Model [allenai/Molmo-7B-D-0924](https://huggingface.co/allenai/Molmo-7B-D-0924)
- [06/2025] Added support for Llama4 Multi-Model [meta-llama/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)
- [06/2025] Added support for Gemma3 Multi-Modal-Model [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)
- [06/2025] Added support of model `hpcai-tech/grok-1` [hpcai-tech/grok-1](https://huggingface.co/hpcai-tech/grok-1)
- [06/2025] Added support for sentence embedding which improves efficiency, Flexible/Custom Pooling configuration and compilation with multiple sequence lengths, [Embedding model](https://github.com/quic/efficient-transformers/pull/424)
- [04/2025] Support for [SpD, multiprojection heads](https://quic.github.io/efficient-transformers/source/quick_start.html#draft-based-speculative-decoding). Implemented post-attention hidden size projections to speculate tokens ahead of the base model
- [04/2025] [QNN Compilation support](https://github.com/quic/efficient-transformers/pull/374) for AutoModel classes. QNN compilation capabilities for multi-models, embedding models and causal models.
- [04/2025] Added support for separate prefill and decode compilation for encoder (vision) and language models. This feature will be utilized for [disaggregated serving](https://github.com/quic/efficient-transformers/pull/365).
- [04/2025] SwiftKV Support for both [continuous and non-continuous batching execution](https://github.com/quic/efficient-transformers/pull/367) in SwiftKV.
- [04/2025] Support for [GGUF model execution](https://github.com/quic/efficient-transformers/pull/368) (without quantized weights)
- [04/2025] Enabled FP8 model support on [replicate_kv_heads script](https://github.com/quic/efficient-transformers/tree/main/scripts/replicate_kv_head)
- [04/2025] Added support for [gradient checkpointing](https://github.com/quic/efficient-transformers/pull/338) in the finetuning script
- [03/2025] Added support for swiftkv model [Snowflake/Llama-3.1-SwiftKV-8B-Instruct](https://huggingface.co/Snowflake/Llama-3.1-SwiftKV-8B-Instruct)
- [02/2025] [VLMs support](https://github.com/quic/efficient-transformers/pull/267) added for the models [InternVL-1B](https://huggingface.co/OpenGVLab/InternVL2_5-1B), [Llava](https://huggingface.co/llava-hf/llava-1.5-7b-hf) and [Mllama](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) *(Mllama support is deprecated — please migrate to Llama-4)*
- [01/2025] [FP8 models support](https://huggingface.co/collections/neuralmagic/fp8-llms-for-vllm-666742ed2b78b7ac8df13127) Added support for inference of FP8 models.
- [01/2025] Added support for [Ibm-Granite] (https://huggingface.co/ibm-granite/granite-3.1-8b-instruct)
- [01/2025] Added support for [Ibm-Granite-Guardian] (https://huggingface.co/ibm-granite/granite-guardian-3.1-8b)
- [11/2024] [finite adapters support](https://github.com/quic/efficient-transformers/pull/153) allows mixed adapter usage for peft models.
- [11/2024] [Speculative decoding TLM](https://github.com/quic/efficient-transformers/pull/119) QEFFAutoModelForCausalLM model can be compiled for returning more than 1 logits during decode for TLM.
- [11/2024] Added support for [Meta-Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct), [Meta-Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) and [Meta-Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B)
- [09/2024] [AWQ](https://arxiv.org/abs/2306.00978)/[GPTQ](https://arxiv.org/abs/2210.17323) 4-bit quantized models are supported <br>
- [09/2024] Now we support [PEFT](https://huggingface.co/docs/peft/index) models
- [09/2024] Added support for [Gemma-2-Family](https://huggingface.co/collections/google/gemma-2-release-667d6600fd5220e7b967f315)<br>
- [09/2024] Added support for [CodeGemma-Family](https://huggingface.co/collections/google/codegemma-release-66152ac7b683e2667abdee11)
- [09/2024] Added support for [Gemma-Family](https://huggingface.co/collections/google/gemma-release-65d5efbccdbb8c4202ec078b)
- [09/2024] Added support for [Meta-Llama-3.1-8B](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B)
- [09/2024] Added support for [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)
- [09/2024] Added support for [Meta-Llama-3.1-70B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-70B-Instruct)
- [09/2024] Added support for [granite-20b-code-base](https://huggingface.co/ibm-granite/granite-20b-code-base-8k)
- [09/2024] Added support for [granite-20b-code-instruct-8k](https://huggingface.co/ibm-granite/granite-20b-code-instruct-8k)
- [09/2024] Added support for [Starcoder1-15B](https://huggingface.co/bigcode/starcoder)
- [08/2024] Added support for inference optimization technique ```continuous batching```
- [08/2024] Added support for [Jais-adapted-70b](https://huggingface.co/inceptionai/jais-adapted-70b)
- [08/2024] Added support for [Jais-adapted-13b-chat](https://huggingface.co/inceptionai/jais-adapted-13b-chat)
- [08/2024] Added support for [Jais-adapted-7b](https://huggingface.co/inceptionai/jais-adapted-7b)
- [06/2024] Added support for [GPT-J-6B](https://huggingface.co/EleutherAI/gpt-j-6b)
- [06/2024] Added support for [Qwen2-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2-1.5B-Instruct)
- [06/2024] Added support for [StarCoder2-15B](https://huggingface.co/bigcode/starcoder2-15b)
- [06/2024] Added support for [Phi3-Mini-4K-Instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)
- [06/2024] Added support for [Codestral-22B-v0.1](https://huggingface.co/mistralai/Codestral-22B-v0.1)
- [06/2024] Added support for [Vicuna-v1.5](https://huggingface.co/lmsys/vicuna-13b-v1.5)
- [05/2024] Added support for [Mixtral-8x7B](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) & [Mistral-7B-Instruct-v0.1](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1).
- [04/2024] Initial release of [efficient transformers](https://github.com/quic/efficient-transformers) for seamless inference on pre-trained LLMs.
</details>

## Installation Details
```bash
# Create Python virtual env and activate it. (Recommended Python 3.12)
sudo apt install python3.12-venv
python3.12 -m venv qeff_env
source qeff_env/bin/activate
pip install -U pip

# Install Efficient Transformers from the mainline branch
pip install git+https://github.com/quic/efficient-transformers

# Install from a specific branch, tag, or commit by appending @ref
pip install "git+https://github.com/quic/efficient-transformers@release/v1.20.0"

# Or build and install a local wheel
pip install build wheel
python -m build --wheel --outdir dist
pip install dist/qefficient-0.0.1.dev0-py3-none-any.whl
```

For full Cloud AI Apps SDK setup and runtime prerequisites, visit the [Linux Installation Guide](https://quic.github.io/efficient-transformers/source/installation.html).

## Resources

* [Documentation](https://quic.github.io/efficient-transformers/)
* [Quick Start Guide](https://quic.github.io/efficient-transformers/source/quick_start.html)
* [QEFF API](https://quic.github.io/efficient-transformers/source/qeff_autoclasses.html)
* [Validated Models](https://quic.github.io/efficient-transformers/source/validate.html)
* [Examples](examples)
* [Qualcomm Data Center](https://www.qualcomm.com/data-center)
* [Contribution Guide](CONTRIBUTING.md)

> Note: More details are here: https://quic.github.io/cloud-ai-sdk-pages/latest/Getting-Started/Model-Architecture-Support/Large-Language-Models/llm/

## Support

If you run into any problems with the code, please file [GitHub issues](https://github.com/quic/efficient-transformers/issues) directly to this repo. For contribution workflows, model onboarding expectations, and PR requirements, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Thanks to:
* Hugging Face Transformers for LLM GenAI modeling implementations
* ONNX, PyTorch, and ONNX Runtime communities.

## License

Efficient Transformers is licensed under the [BSD-3-Clause license](LICENSE).
