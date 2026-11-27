# Awesome-LLM-Inference-Memory-Optimization

# Awesome-LLM-Inference-Memory-Optimization

Top LLM Inference Memory Optimization (Opensource) 🌟 Star if you like it! 🌟

A curated list of top LLM inference memory optimization frameworks, KV-cache compression & paging engines, layer-wise offloading tools, low-bit quantization libraries, and memory-efficient CUDA/Triton attention kernels—featuring commercial SaaS/Hosted platforms alongside their open-source equivalents.

---

## Table of Contents

- [SaaS/Hosted Platforms](#saashosted-platforms)
- [Open-Source Equivalents & Tools](#open-source-equivalents--tools)
  - [Layer-Wise Offloading & Low-VRAM Execution Engines](#layer-wise-offloading--low-vram-execution-engines)
  - [PagedAttention, RadixAttention & KV-Cache Memory Managers](#pagedattention-radixattention--kv-cache-memory-managers)
  - [Low-Bit Quantization & Mixed-Precision Kernels (FP8 / INT4 / 2-Bit)](#low-bit-quantization--mixed-precision-kernels-fp8--int4--2-bit)
  - [Memory-Efficient Attention & Fused GPU Kernels](#memory-efficient-attention--fused-gpu-kernels)
  - [KV-Cache Compression, Pruning & Token Eviction Frameworks](#kv-cache-compression-pruning--token-eviction-frameworks)
- [Contributing](#contributing)

---

## SaaS/Hosted Platforms

Commercial, cloud-hosted inference optimization suites, proprietary model compression platforms, and managed memory-optimized serving clouds.

* **[NVIDIA NIM & TensorRT Cloud](https://nvidia.com)** - Managed enterprise microservices leveraging FP8/INT4 quantization, paged KV caching, and TensorRT-LLM memory optimizations.
* **[Together Inference Engine](https://together.ai)** - Commercial cloud inference platform powered by proprietary FlashAttention-3 kernels, FP8 quantization, and speculative decoding.
* **[Fireworks AI](https://fireworks.ai)** - High-density cloud inference platform engineered with custom memory-optimized CUDA kernels and multi-LoRA VRAM packing.
* **[GroqCloud](https://groq.com)** - Hardware-accelerated inference cloud utilizing deterministic on-chip SRAM architecture to eliminate external HBM memory bottlenecks.
* **[Cerebras Inference Cloud](https://cerebras.ai)** - Wafer-Scale Engine cloud platform storing entire model weights in on-wafer SRAM for extreme memory bandwidth.
* **[SambaNova Cloud](https://sambanova.ai)** - Enterprise cloud inference running on Reconfigurable Dataflow Units (RDUs) with tiered high-capacity memory for massive-context models.
* **[OctoAI / CentML (NVIDIA) Optimization Cloud](https://nvidia.com)** - Commercial model compilation and memory-footprint reduction platforms for automated kernel tuning and hardware packing.
* **[FriendliAI (Friendli Dedicated / Serverless)](https://friendli.ai)** - Managed inference cloud featuring proprietary iteration-level batching and memory-efficient GPU scheduling.

---

## Open-Source Equivalents & Tools

Free and open-source software (FOSS) layer-offloading runners, KV-cache memory managers, low-bit quantization toolkits, fused CUDA/Triton kernels, and token eviction libraries.

### Layer-Wise Offloading & Low-VRAM Execution Engines

* **[AirLLM (lyogavin)](https://github.com)** - Open-source inference engine optimizing memory usage to run 70B+ parameter LLMs on a single 4GB GPU (or 405B on 8GB VRAM) via layer-by-layer loading and compression.
* **[llama.cpp](https://github.com)** - Foundational open-source C/C++ inference engine supporting GGUF quantization, CPU/GPU layer splitting, and `mmap` zero-copy weight loading.
* **[FlexGen / FlexLLMGen](https://github.com)** - High-throughput open-source generative inference engine for running massive LLMs on single limited-memory GPUs by offloading weights, activations, and KV cache across GPU, CPU, and NVMe SSD.
* **[PowerInfer](https://github.com)** - High-speed open-source LLM engine exploiting neuron activation locality to keep hot neurons in GPU VRAM and cold neurons in system RAM.
* **[KTransformers](https://github.com)** - Flexible open-source framework optimizing MoE (Mixture-of-Experts) inference on consumer GPUs via heterogeneous CPU/GPU kernel placement and sparse activation offloading.
* **[DeepSpeed-Inference & ZeRO-Inference](https://github.com)** - Microsoft's open-source distributed inference suite enabling multi-GPU tensor parallelism and NVMe/CPU memory offloading for massive models.

### PagedAttention, RadixAttention & KV-Cache Memory Managers

* **[vLLM](https://github.com)** - The industry-standard open-source serving engine introducing PagedAttention to eliminate KV-cache memory fragmentation and enable near-zero waste.
* **[SGLang](https://github.com)** - High-performance open-source serving runtime featuring RadixAttention for automatic prefix KV-cache sharing and tree-structured memory reuse.
* **[LMCache](https://github.com)** - Open-source LLM serving engine extension that stores and reuses KV caches across GPU, CPU DRAM, and disk/Redis to slash prefill latency and VRAM pressure.
* **[Mooncake (Moonshot AI)](https://github.com)** - KVCache-centric disaggregated open-source inference architecture pooling underutilized CPU, DRAM, and SSD resources across GPU clusters.
* **[LMDeploy (TurboMind)](https://github.com)** - High-throughput open-source serving toolkit supporting blocked KV cache, online KV-cache INT4/INT8 quantization, and persistent batching.
* **[Aphrodite Engine](https://github.com)** - Open-source inference engine combining PagedAttention with extensive low-bit quantization formats and FP8 KV-cache compression.
* **[TensorRT-LLM (NVIDIA)](https://github.com)** - Open-source C++/CUDA library featuring paged KV caching, cyclic KV-cache reuse, and FP8 memory compression.

### Low-Bit Quantization & Mixed-Precision Kernels (FP8 / INT4 / 2-Bit)

* **[Marlin (IST-DASLab)](https://github.com)** - Ultra-fast open-source FP16xINT4 mixed-precision CUDA matmul kernel achieving near-ideal 4x memory compression and speedup on NVIDIA GPUs.
* **[ExLlamaV2](https://github.com)** - Memory-efficient open-source inference library supporting flexible variable-bitrate EXL2 quantization (2.5-bit to 8-bit) and 4-bit/FP8 KV caches.
* **[bitsandbytes](https://github.com)** - Accessible open-source CUDA library enabling 8-bit (`LLM.int8()`) and 4-bit (`NF4` / `FP4` QLoRA) quantized inference and training in PyTorch.
* **[AutoAWQ](https://github.com)** - Open-source Activation-Aware Weight Quantization (AWQ) implementation reducing model memory footprint by ~3x while preserving salient weights.
* **[GPTQModel](https://github.com)** - Production-ready open-source post-training quantization toolkit supporting GPTQ, Marlin, BitBLAS, and Triton kernels.
* **[HQQ (Half-Quadratic Quantization)](https://github.com)** - Fast, calibration-free open-source quantizer supporting 8-bit, 4-bit, 3-bit, 2-bit, and 1-bit weights with low-VRAM runtime kernels.
* **[QuIP# & AQLM](https://github.com)** - State-of-the-art extreme compression open-source libraries enabling accurate 2-bit LLM inference on consumer GPUs.

### Memory-Efficient Attention & Fused GPU Kernels

* **[FlashAttention (Tri Dao)](https://github.com)** - Breakthrough open-source IO-aware exact attention algorithm eliminating quadratic $O(N^2)$ HBM memory overhead for long-context LLMs.
* **[FlashInfer](https://github.com)** - High-performance open-source kernel library providing memory-efficient paged attention, cascade attention, and compressed KV-cache kernels.
* **[Liger Kernel (LinkedIn)](https://github.com)** - Collection of open-source fused Triton kernels (RMSNorm, RoPE, SwiGLU, CrossEntropy) reducing peak GPU memory by up to 60%.
* **[xFormers (Meta)](https://github.com)** - Modular open-source PyTorch toolbox providing memory-efficient attention primitives and optimized building blocks for Transformers.
* **[Unsloth](https://github.com)** - Open-source custom Triton kernel suite slashing VRAM usage by 70% during LLM fine-tuning and long-context inference.

### KV-Cache Compression, Pruning & Token Eviction Frameworks

* **[KIVI (Tuning-Free Asymmetric 2-Bit KV Cache)](https://github.com)** - Open-source plug-and-play 2-bit KV-cache quantization framework reducing peak memory usage by up to 2.6x for long-context generation.
* **[H2O (Heavy-Hitter Oracle)](https://github.com)** - Open-source KV-cache eviction policy retaining only high-impact "heavy hitter" tokens and recent tokens to shrink KV memory by 5x.
* **[StreamingLLM](https://github.com)** - Open-source framework utilizing "attention sinks" to enable infinite-length streaming LLM inference with a fixed, tiny KV-cache window.
* **[SnapKV / PyramidKV](https://github.com)** - Open-source KV-cache compression libraries automatically selecting and clustering critical attention features to compress long-context prompts.

---

## Contributing

Contributions are welcome! Feel free to open a Pull Request to add more open-source LLM memory optimization engines, quantization kernels, KV-cache compressors, or layer-offloading tools.

1. Fork the repository.
2. Add your project under the appropriate category with a concise description.
3. Submit a Pull Request.
