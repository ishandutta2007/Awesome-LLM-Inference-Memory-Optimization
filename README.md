<div align="center">

<img src="./assets/banner.svg" alt="Awesome LLM Inference Memory Optimization Banner" width="100%" />

<br/><br/>

<a href="https://github.com/ishandutta2007/Awesome-Awesome-Awesome"><img src="https://img.shields.io/badge/Awesome-%E2%9C%94-blueviolet?style=flat-square&logo=github" alt="Awesome"/></a><a href="https://discord.gg/jc4xtF58Ve"><img src="https://img.shields.io/badge/Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Discord" /></a>
<a href="https://github.com/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization/stargazers"><img src="https://img.shields.io/github/stars/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization?style=social" alt="GitHub_Stars" /></a>
<a href="https://github.com/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization/network/members"><img src="https://img.shields.io/github/forks/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization?style=social" alt="GitHub Forks" /></a>
<a href="https://github.com/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization/issues"><img src="https://img.shields.io/github/issues/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization?color=brightgreen" alt="Issues" /></a>
<a href="https://github.com/ishandutta2007/Awesome-LLM-Inference-Memory-Optimization/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License" /></a>
<a href="https://github.com/ishandutta2007"><img alt="GitHub followers" src="https://img.shields.io/github/followers/ishandutta2007?label=Follow" /></a>

<br/>

<p>
  <strong>A curated collection of leading LLM inference memory optimization frameworks, KV-cache compression engines, layer-wise offloading runners, low-bit quantization libraries, and fused CUDA/Triton attention kernels.</strong>
</p>

<p>
  <sub>Accelerate throughput • Slash VRAM consumption • Eliminate TTFT bottlenecks • Scale production serving</sub>
</p>

</div>

---

## 📑 Table of Contents

- [🌐 Sector Overview & Market Dynamics](#-sector-overview--market-dynamics)
- [🏢 SaaS & Hosted Inference Platforms](#-saas--hosted-inference-platforms)
- [🛠️ Open-Source Equivalents & Toolkits](#️-open-source-equivalents--toolkits)
  - [⚡ Layer-Wise Offloading & Low-VRAM Execution Engines](#-layer-wise-offloading--low-vram-execution-engines)
  - [📦 PagedAttention, RadixAttention & KV-Cache Memory Managers](#-pagedattention-radixattention--kv-cache-memory-managers)
  - [🔬 Low-Bit Quantization & Mixed-Precision Kernels (FP8 / INT4 / 2-Bit)](#-low-bit-quantization--mixed-precision-kernels-fp8--int4--2-bit)
  - [🚀 Memory-Efficient Attention & Fused GPU Kernels](#-memory-efficient-attention--fused-gpu-kernels)
  - [🧹 KV-Cache Compression, Pruning & Token Eviction Frameworks](#-kv-cache-compression-pruning--token-eviction-frameworks)
- [📈 Star History](#-star-history)
- [💖 Support & Contributing](#-support--contributing)
- [📄 License](#-license)

---

## 🌐 Sector Overview & Market Dynamics

The global AI inference market crossed ~$100 billion in 2024–2025 and is projected to expand to between $255 billion and $467 billion by 2030 at a rapid 15%–22% CAGR. From a market structure standpoint, the sector is **highly concentrated and winner-take-most at the foundational hardware and compute acceleration layer** (dominated by NVIDIA with emergent ASIC challengers like Cerebras, Groq, and SambaNova), but remains **moderately fragmented at the software runtime, caching optimization, and inference middleware layers**, where specialized open-weight orchestration platforms and proprietary low-latency clouds compete aggressively for enterprise workloads.

---

## 🏢 SaaS & Hosted Inference Platforms

Commercial inference microservices, managed wafer-scale/LPU/RDU clouds, compilation engines, and hosted memory-optimized serving platforms, ranked descending by corporate valuation / market capitalization:

| Platform 🚀 | Description 📝 | Company Valuation / Revenue 💰 | Starting Pricing Tier 🏷️ | Free Tier Limits 🎁 |
| :--- | :--- | :--- | :--- | :--- |
| **[NVIDIA NIM & TensorRT Cloud](https://build.nvidia.com)** | Managed microservices leveraging FP8/INT4 quantization, paged KV-cache management, and TensorRT-LLM acceleration. | **~$3.6T Market Cap** (NVIDIA, NASDAQ: NVDA) | Self-hosted starts at **$4,500/GPU/year** via NVIDIA AI Enterprise (or ~$1.00–$4.50/GPU-hr on cloud partner instances). | **Rate-limited Free Prototyping API** on build.nvidia.com: ~40 Requests Per Minute (RPM), strictly non-commercial evaluation. |
| **[Cerebras Inference Cloud](https://cerebras.ai)** | Wafer-Scale Engine (CS-3) cloud running massive models fully in on-wafer SRAM for ultra-high memory bandwidth. | **~$21.8B Market Cap** (NASDAQ: CBRS) | Developer PAYG tier starts at **$0.10 per 1M tokens** for small models (up to $0.60/1M tokens for 70B models). | **30-day Free Trial with $5 promotional credit** upon linking payment method; rate-limited to 5 RPM, 30k uncached TPM, 1M tokens/day. |
| **[Fireworks AI](https://fireworks.ai)** | High-density LLM inference engine with compound AI systems, custom CUDA memory kernels, and multi-LoRA VRAM packing. | **$17.5B Valuation** (Series D) | Serverless PAYG starts at **$0.20 per 1M prompt tokens** / $0.80 per 1M completion tokens for 70B models ($0.10/$0.20 for 8B). | **One-time $1 evaluation credit** for new accounts; rate-limited to 10 RPM until prepaid credits are deposited. |
| **[SambaNova Cloud](https://sambanova.ai)** | Enterprise cloud inference running on Reconfigurable Dataflow Units (SN40L RDUs) with tiered 3-tier memory. | **$11.0B Valuation** (Series F) | Developer Tier starts at **$0.10 per 1M prompt tokens** ($0.60 per 1M for 70B models) with linked payment method. | **Permanent Free Tier** (no credit card required): strictly capped at 20 Requests Per Minute (RPM), 20 Requests Per Day (RPD), and 200,000 tokens/day per model. |
| **[Together Inference Engine](https://together.ai)** | Cloud inference platform powered by custom FlashAttention-3 kernels, FP8 quantization, and speculative decoding. | **$8.3B Valuation** (Series C) | Serverless PAYG starts at **$0.18 per 1M prompt tokens** ($0.88/1M tokens for 70B models); requires $15 initial deposit. | **No permanent free tier / No general trial credit**; prepaid required (minimum $15 first purchase; $15k–$50k credits reserved for Startup Program). |
| **[GroqCloud](https://groq.com)** | Language Processing Unit (LPU) cloud with deterministic on-chip SRAM architecture eliminating external HBM bottlenecks. | **$3.5B Valuation** | Developer PAYG starts at **$0.05 per 1M prompt tokens** ($0.08/1M output for 8B) and $0.59/$0.79 per 1M tokens for 70B models. | **Permanent Free Tier** (no credit card required): 30 Requests Per Minute (RPM), 1,000 Requests Per Day (RPD), 8,000 Tokens Per Minute (TPM), 200,000 Tokens Per Day (TPD). |
| **[OctoAI / CentML (NVIDIA)](https://nvidia.com)** | Automated deep learning compilation, kernel tuning, and memory footprint reduction engines (acquired by NVIDIA). | **~$565M Combined Valuation** ($165M OctoAI acquisition + ~$400M CentML acquisition) | Formerly started at **$0.15 per 1M tokens** or $0.05/compute-hour; now integrated into NVIDIA cloud microservice contracts. | **Historical $10 free credit over 30 days** during standalone service (now deprecated into NVIDIA developer portal program). |
| **[FriendliAI (Friendli Suite)](https://friendli.ai)** | Enterprise inference platform featuring continuous batching, memory-efficient GPU scheduling, and iteration-level serving. | **~$80M Valuation** (Seed Extension) | Serverless PAYG starts at **$0.10 per 1M prompt tokens** / $0.14 per 1M completion tokens for lightweight models. | **Free Starter Promotional Credits ($5)** upon email verification for sandbox testing; tiered at base RPM until credit depletion. |

---

## 🛠️ Open-Source Equivalents & Toolkits

Free and open-source software (FOSS) layer-offloading runners, KV-cache memory managers, low-bit quantization toolkits, fused CUDA/Triton kernels, and token eviction libraries. Each repository is decorated with its live stargazer count and sorted in descending order within its respective category.

---

### ⚡ Layer-Wise Offloading & Low-VRAM Execution Engines

Execution frameworks designed to run billion-parameter models on consumer GPUs and edge hardware via memory swapping, zero-copy weight streaming, and CPU/NVMe/GPU offloading:

* **[llama.cpp](https://github.com/ggml-org/llama.cpp)** <a href="https://github.com/ggml-org/llama.cpp/stargazers"><img src="https://img.shields.io/github/stars/ggml-org/llama.cpp?style=social&color=white" alt="Stars" /></a> - Foundational open-source C/C++ inference engine supporting GGUF quantization, CPU/GPU layer splitting, and `mmap` zero-copy weight loading.
* **[whisper.cpp](https://github.com/ggerganov/whisper.cpp)** <a href="https://github.com/ggerganov/whisper.cpp/stargazers"><img src="https://img.shields.io/github/stars/ggerganov/whisper.cpp?style=social&color=white" alt="Stars" /></a> - High-performance C/C++ inference for OpenAI Whisper speech models with tiny memory footprint and integer quantization.
* **[AirLLM](https://github.com/lyogavin/airllm)** <a href="https://github.com/lyogavin/airllm/stargazers"><img src="https://img.shields.io/github/stars/lyogavin/airllm?style=social&color=white" alt="Stars" /></a> - Groundbreaking layer-by-layer CPU/disk/GPU streaming pipeline enabling 70B models to run on a single 4GB VRAM GPU and 405B models on 8GB VRAM.
* **[DeepSpeed-Inference & ZeRO-Inference](https://github.com/microsoft/DeepSpeed)** <a href="https://github.com/microsoft/DeepSpeed/stargazers"><img src="https://img.shields.io/github/stars/microsoft/DeepSpeed?style=social&color=white" alt="Stars" /></a> - Microsoft distributed inference suite enabling multi-GPU tensor parallelism and NVMe/CPU memory offloading for massive models.
* **[KTransformers](https://github.com/kvcache-ai/ktransformers)** <a href="https://github.com/kvcache-ai/ktransformers/stargazers"><img src="https://img.shields.io/github/stars/kvcache-ai/ktransformers?style=social&color=white" alt="Stars" /></a> - Flexible framework optimizing MoE inference on consumer GPUs via heterogeneous CPU/GPU kernel placement and sparse activation offloading.
* **[PowerInfer](https://github.com/SJTU-IPADS/PowerInfer)** <a href="https://github.com/SJTU-IPADS/PowerInfer/stargazers"><img src="https://img.shields.io/github/stars/SJTU-IPADS/PowerInfer?style=social&color=white" alt="Stars" /></a> - High-speed open-source LLM engine exploiting neuron activation locality to keep hot neurons in GPU VRAM and cold neurons in system RAM.
* **[FlexGen](https://github.com/FMInference/FlexGen)** <a href="https://github.com/FMInference/FlexGen/stargazers"><img src="https://img.shields.io/github/stars/FMInference/FlexGen?style=social&color=white" alt="Stars" /></a> - High-throughput generative engine running massive LLMs on single limited-memory GPUs by offloading weights, activations, and KV cache to CPU and NVMe.

---

### 📦 PagedAttention, RadixAttention & KV-Cache Memory Managers

Serving engines eliminating KV-cache memory fragmentation and enabling cross-request prefix caching, disaggregated storage, and continuous batching:

* **[vLLM](https://github.com/vllm-project/vllm)** <a href="https://github.com/vllm-project/vllm/stargazers"><img src="https://img.shields.io/github/stars/vllm-project/vllm?style=social&color=white" alt="Stars" /></a> - Industry-standard open-source serving engine introducing PagedAttention to eliminate KV-cache fragmentation and enable near-zero memory waste.
* **[SGLang](https://github.com/sgl-project/sglang)** <a href="https://github.com/sgl-project/sglang/stargazers"><img src="https://img.shields.io/github/stars/sgl-project/sglang?style=social&color=white" alt="Stars" /></a> - High-performance serving runtime featuring RadixAttention for automatic prefix KV-cache sharing and tree-structured memory reuse.
* **[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)** <a href="https://github.com/NVIDIA/TensorRT-LLM/stargazers"><img src="https://img.shields.io/github/stars/NVIDIA/TensorRT-LLM?style=social&color=white" alt="Stars" /></a> - NVIDIA open-source C++/CUDA library featuring paged KV caching, cyclic KV-cache reuse, and FP8 memory compression.
* **[LMCache](https://github.com/LMCache/LMCache)** <a href="https://github.com/LMCache/LMCache/stargazers"><img src="https://img.shields.io/github/stars/LMCache/LMCache?style=social&color=white" alt="Stars" /></a> - Serving engine extension storing and reusing KV caches across GPU, CPU DRAM, and disk/Redis to slash prefill latency and VRAM pressure.
* **[Text Generation Inference (TGI)](https://github.com/huggingface/text-generation-inference)** <a href="https://github.com/huggingface/text-generation-inference/stargazers"><img src="https://img.shields.io/github/stars/huggingface/text-generation-inference?style=social&color=white" alt="Stars" /></a> - Hugging Face production server supporting FlashAttention, Paged Attention, speculative decoding, and continuous batching.
* **[Xinference](https://github.com/xorbitsai/inference)** <a href="https://github.com/xorbitsai/inference/stargazers"><img src="https://img.shields.io/github/stars/xorbitsai/inference?style=social&color=white" alt="Stars" /></a> - Distributed inference framework supporting model serving with low-memory CPU/GPU scheduling and multiple backend runtimes.
* **[LMDeploy (TurboMind)](https://github.com/InternLM/lmdeploy)** <a href="https://github.com/InternLM/lmdeploy/stargazers"><img src="https://img.shields.io/github/stars/InternLM/lmdeploy?style=social&color=white" alt="Stars" /></a> - High-throughput serving toolkit supporting blocked KV cache, online KV-cache INT4/INT8 quantization, and persistent batching.
* **[Mooncake](https://github.com/kvcache-ai/Mooncake)** <a href="https://github.com/kvcache-ai/Mooncake/stargazers"><img src="https://img.shields.io/github/stars/kvcache-ai/Mooncake?style=social&color=white" alt="Stars" /></a> - KVCache-centric disaggregated inference architecture pooling underutilized CPU, DRAM, and SSD resources across GPU clusters.
* **[Aphrodite Engine](https://github.com/PygmalionAI/aphrodite-engine)** <a href="https://github.com/PygmalionAI/aphrodite-engine/stargazers"><img src="https://img.shields.io/github/stars/PygmalionAI/aphrodite-engine?style=social&color=white" alt="Stars" /></a> - Inference engine combining PagedAttention with low-bit quantization formats and FP8 KV-cache compression.

---

### 🔬 Low-Bit Quantization & Mixed-Precision Kernels (FP8 / INT4 / 2-Bit)

State-of-the-art post-training quantization toolkits and low-bit GEMM/GEMV matrix-multiplication kernels:

* **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)** <a href="https://github.com/bitsandbytes-foundation/bitsandbytes/stargazers"><img src="https://img.shields.io/github/stars/bitsandbytes-foundation/bitsandbytes?style=social&color=white" alt="Stars" /></a> - Accessible open-source CUDA library enabling 8-bit (`LLM.int8()`) and 4-bit (`NF4`/`FP4` QLoRA) quantized inference in PyTorch.
* **[AutoGPTQ](https://github.com/PanQiWei/AutoGPTQ)** <a href="https://github.com/PanQiWei/AutoGPTQ/stargazers"><img src="https://img.shields.io/github/stars/PanQiWei/AutoGPTQ?style=social&color=white" alt="Stars" /></a> - Widely adopted user-friendly LLM quantization package based on GPTQ with Marlin, CUDA, and Triton kernel backends.
* **[ExLlamaV2](https://github.com/turboderp/exllamav2)** <a href="https://github.com/turboderp/exllamav2/stargazers"><img src="https://img.shields.io/github/stars/turboderp/exllamav2?style=social&color=white" alt="Stars" /></a> - Ultra-fast memory-efficient inference library supporting flexible variable-bitrate EXL2 quantization (2.5 to 8-bit) and 4-bit/FP8 KV caches.
* **[AWQ (MIT Han Lab)](https://github.com/mit-han-lab/llm-awq)** <a href="https://github.com/mit-han-lab/llm-awq/stargazers"><img src="https://img.shields.io/github/stars/mit-han-lab/llm-awq?style=social&color=white" alt="Stars" /></a> - Reference implementation of Activation-Aware Weight Quantization for efficient LLM serving and compressed weight execution.
* **[AutoAWQ](https://github.com/casper-hansen/AutoAWQ)** <a href="https://github.com/casper-hansen/AutoAWQ/stargazers"><img src="https://img.shields.io/github/stars/casper-hansen/AutoAWQ?style=social&color=white" alt="Stars" /></a> - Activation-Aware Weight Quantization implementation reducing model memory footprint by ~3x while preserving salient weights.
* **[AQLM](https://github.com/Vahe1994/AQLM)** <a href="https://github.com/Vahe1994/AQLM/stargazers"><img src="https://img.shields.io/github/stars/Vahe1994/AQLM?style=social&color=white" alt="Stars" /></a> - State-of-the-art extreme multi-codebook quantization library enabling accurate 2-bit LLM inference on consumer GPUs.
* **[GPTQModel](https://github.com/ModelCloud/GPTQModel)** <a href="https://github.com/ModelCloud/GPTQModel/stargazers"><img src="https://img.shields.io/github/stars/ModelCloud/GPTQModel?style=social&color=white" alt="Stars" /></a> - Production-ready post-training quantization toolkit supporting GPTQ, Marlin, BitBLAS, and Triton kernels with wide model coverage.
* **[Marlin](https://github.com/IST-DASLab/marlin)** <a href="https://github.com/IST-DASLab/marlin/stargazers"><img src="https://img.shields.io/github/stars/IST-DASLab/marlin?style=social&color=white" alt="Stars" /></a> - Ultra-fast FP16xINT4 mixed-precision CUDA matmul kernel achieving near-ideal 4x memory compression and speedup on NVIDIA GPUs.
* **[HQQ](https://github.com/mobiusml/hqq)** <a href="https://github.com/mobiusml/hqq/stargazers"><img src="https://img.shields.io/github/stars/mobiusml/hqq?style=social&color=white" alt="Stars" /></a> - Fast, calibration-free quantizer supporting 8-bit down to 1-bit weights with low-VRAM runtime kernels.
* **[QuIP#](https://github.com/Cornell-RelaxML/quip-sharp)** <a href="https://github.com/Cornell-RelaxML/quip-sharp/stargazers"><img src="https://img.shields.io/github/stars/Cornell-RelaxML/quip-sharp?style=social&color=white" alt="Stars" /></a> - Extreme low-bit post-training quantization enabling high-fidelity 2-bit model inference via randomized Hadamard transforms.

---

### 🚀 Memory-Efficient Attention & Fused GPU Kernels

IO-aware attention algorithms and fused GPU kernels that reduce intermediate activation memory and avoid quadratic VRAM growth:

* **[Unsloth](https://github.com/unslothai/unsloth)** <a href="https://github.com/unslothai/unsloth/stargazers"><img src="https://img.shields.io/github/stars/unslothai/unsloth?style=social&color=white" alt="Stars" /></a> - Custom Triton kernel suite slashing VRAM usage by up to 80% during LLM fine-tuning and inference.
* **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** <a href="https://github.com/Dao-AILab/flash-attention/stargazers"><img src="https://img.shields.io/github/stars/Dao-AILab/flash-attention?style=social&color=white" alt="Stars" /></a> - Breakthrough IO-aware exact attention algorithm eliminating quadratic memory overhead for long-context LLMs.
* **[Triton](https://github.com/openai/triton)** <a href="https://github.com/openai/triton/stargazers"><img src="https://img.shields.io/github/stars/openai/triton?style=social&color=white" alt="Stars" /></a> - Open-source Python-like programming language and compiler for writing highly efficient custom GPU memory kernels.
* **[xFormers](https://github.com/facebookresearch/xformers)** <a href="https://github.com/facebookresearch/xformers/stargazers"><img src="https://img.shields.io/github/stars/facebookresearch/xformers?style=social&color=white" alt="Stars" /></a> - Modular PyTorch toolbox providing memory-efficient attention primitives and optimized building blocks for Transformers.
* **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** <a href="https://github.com/flashinfer-ai/flashinfer/stargazers"><img src="https://img.shields.io/github/stars/flashinfer-ai/flashinfer?style=social&color=white" alt="Stars" /></a> - High-performance kernel library providing memory-efficient paged attention, cascade attention, and compressed KV-cache kernels.
* **[Liger Kernel](https://github.com/linkedin/Liger-Kernel)** <a href="https://github.com/linkedin/Liger-Kernel/stargazers"><img src="https://img.shields.io/github/stars/linkedin/Liger-Kernel?style=social&color=white" alt="Stars" /></a> - Collection of open-source fused Triton kernels (RMSNorm, RoPE, SwiGLU, CrossEntropy) reducing peak GPU memory by up to 60%.
* **[BitBLAS](https://github.com/microsoft/BitBLAS)** <a href="https://github.com/microsoft/BitBLAS/stargazers"><img src="https://img.shields.io/github/stars/microsoft/BitBLAS?style=social&color=white" alt="Stars" /></a> - High-performance software library supporting mixed-precision matrix multiplication for 1-bit and 2-bit compressed deep learning models.

---

### 🧹 KV-Cache Compression, Pruning & Token Eviction Frameworks

Algorithmic mechanisms to discard unimportant past tokens, retain attention sinks, and quantize KV caches to enable unbounded context lengths:

* **[StreamingLLM](https://github.com/mit-han-lab/streaming-llm)** <a href="https://github.com/mit-han-lab/streaming-llm/stargazers"><img src="https://img.shields.io/github/stars/mit-han-lab/streaming-llm?style=social&color=white" alt="Stars" /></a> - Framework utilizing attention sinks to enable infinite-length streaming LLM inference with a fixed, tiny KV-cache window.
* **[PyramidKV](https://github.com/Zefan-Cai/PyramidKV)** <a href="https://github.com/Zefan-Cai/PyramidKV/stargazers"><img src="https://img.shields.io/github/stars/Zefan-Cai/PyramidKV?style=social&color=white" alt="Stars" /></a> - Layer-adaptive dynamic KV cache compression allocating pyramidal token budgets across deep transformer layers.
* **[DuoAttention](https://github.com/mit-han-lab/duo-attention)** <a href="https://github.com/mit-han-lab/duo-attention/stargazers"><img src="https://img.shields.io/github/stars/mit-han-lab/duo-attention?style=social&color=white" alt="Stars" /></a> - Framework pruning non-critical retrieval heads to retain only key KV-cache states, reducing VRAM by up to 70%.
* **[H2O (Heavy-Hitter Oracle)](https://github.com/FMInference/H2O)** <a href="https://github.com/FMInference/H2O/stargazers"><img src="https://img.shields.io/github/stars/FMInference/H2O?style=social&color=white" alt="Stars" /></a> - KV-cache eviction policy retaining only high-impact heavy hitter tokens and recent tokens to shrink KV memory by 5x.
* **[KIVI](https://github.com/jy-yuan/KIVI)** <a href="https://github.com/jy-yuan/KIVI/stargazers"><img src="https://img.shields.io/github/stars/jy-yuan/KIVI?style=social&color=white" alt="Stars" /></a> - Plug-and-play tuning-free 2-bit asymmetric KV-cache quantization framework reducing peak memory usage by up to 2.6x.
* **[SnapKV](https://github.com/FasterDecoding/SnapKV)** <a href="https://github.com/FasterDecoding/SnapKV/stargazers"><img src="https://img.shields.io/github/stars/FasterDecoding/SnapKV?style=social&color=white" alt="Stars" /></a> - KV-cache compression library automatically selecting and clustering critical attention features for long-context prompts.

---

## 📈 Star History

[![Star History Chart](https://www.star-history.com/svg?repos=ishandutta2007/Awesome-LLM-Inference-Memory-Optimization&type=date&legend=top-left)](https://www.star-history.com/#ishandutta2007/Awesome-LLM-Inference-Memory-Optimization&type=date&legend=top-left)

---

## 💖 Support & Contributing

Contributions are always welcome! Whether you are open-sourcing a new KV-cache compression kernel, layer offloader, or low-bit quantization algorithm, help us keep this directory comprehensive and up to date.

1. 🍴 Fork the repository.
2. 🌿 Create a feature branch (`git checkout -b feature/new-engine`).
3. 📝 Add your project under the appropriate category with a Stars_Badge and concise summary.
4. 🚀 Push and open a Pull Request.

### ☕ Support the Project

If this curated guide helps optimize your inference budgets or saves you GPU VRAM in production, please consider:
- ⭐ Starring this repository on GitHub!
- 📢 Sharing it with colleagues, ML engineers, and AI communities!
- ☕ Buying me a coffee via my [GitHub Sponsors Dashboard](https://github.com/sponsors/ishandutta2007).

---

## 📄 License

This repository is distributed under the [MIT License](file:///C:/Users/ishan/Documents/Projects/Awesome-LLM-Inference-Memory-Optimization/LICENSE). Feel free to adapt and share!
