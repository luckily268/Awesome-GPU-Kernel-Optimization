# Awesome GPU Kernel Optimization

A curated companion to **Recent Advances in Deep Learning Kernel Optimization Using Large Language Models**.

This repository catalogs LLM-based deep learning kernel generation and optimization: evaluation benchmarks, single-agent and multi-agent systems, training-based methods, and research directions across CUDA, high-level kernel DSLs and alternative accelerators.

**[Survey PDF](./Recent%20Advances%20in%20Deep%20Learning%20Kernel%20OptimizationUsing%20Large%20Language%20Models.pdf)** · **[Kernel Atlas — Interactive Literature Map](https://luckily268.github.io/Awesome-GPU-Kernel-Optimization/)** · **[Atlas source](./docs/)** · **[Contributing](./CONTRIBUTING.md)**

**Living catalog updated:** December 1, 2026

**Survey search cutoff:** October 10, 2026  
**Survey study window:** February 1, 2025 – October 10, 2026, based on first public availability.

## Overview

The linked survey includes **76 independent primary studies**: **70 scholarly papers/preprints and 6 standalone first-party technical studies**. Its catalog contains **16 benchmark studies** and **62 method studies**; AI CUDA Engineer / robust-kbench and AscendKernelGen / NPUKernelBench appear in both roles and are counted once in the 76-study corpus.

This README is a living catalog. The December 1 update adds five papers and brings the November 24 additions into the updated Atlas source. The Atlas has a 76-record survey snapshot and 25 catalog additions, including 20 with an arXiv v1 submission date after the survey cutoff. The survey PDF and replication package document the submitted review. The website additions come from ongoing curation.

The survey addresses two research questions:

- **RQ1 — Evaluation:** What benchmarks have been proposed for LLM-based deep learning kernel optimization evaluation?
- **RQ2 — Methods:** What LLM-based approaches have been proposed for deep learning kernel optimization?

The roadmap combines their findings with established GPU optimization expertise, compiler techniques and advances in code language models.

### Reading the catalog

- The core organization follows the survey: **six benchmark categories** and **four method categories**. Additional sections cover verification, profiling tools and empirical studies.
- For CUDA and high-level DSL methods, subcategories identify the primary methodological focus. Hardware and backend scope define the subcategories for alternative-accelerator and cross-platform methods. A training-based approach can also use multiple agents.
- Years refer to the initial public release rather than a later conference publication. Original benchmark task counts describe the surveyed releases; added entries describe the linked releases and may change upstream.
- Entries marked **†** were added in the November 24 repository update. This includes both post-cutoff work and earlier additions; the marker does not indicate publication date or inclusion in the survey corpus.
- Entries marked **‡** were added in the December 1 update. Publication dates for the interactive catalog additions use arXiv v1 submission dates. KernelQuest's authors posted the paper in November after the benchmark's September announcement.
- Work names link to papers, technical posts or official project pages. **Resources** provides identified first-party code, model, dataset or project links. A dash means no additional link is listed here; it does not establish that a project is closed source. A repository link alone does not imply that the full method is released.
- Versioned links preserve surveyed names when later paper revisions change them, including KernelBand, ARGUS and KLineage. Distinct projects named **Kernel Foundry** and **KernelFoundry** are identified by author.

## Contents

- [Evaluation Benchmarks](#evaluation-benchmarks)
- [Kernel Generation and Optimization Techniques](#kernel-generation-and-optimization-techniques)
- [Verification and Profiling Tools](#verification-and-profiling-tools)
- [Empirical Studies](#empirical-studies)
- [Evaluation Dimensions](#evaluation-dimensions)
- [Research Roadmap](#research-roadmap)
- [Related Surveys and Background](#related-surveys-and-background)
- [Common Terms](#common-terms)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## Evaluation Benchmarks

The six categories below retain the organization of Section 4.1 of the survey and include subsequent repository additions. Their boundaries reflect evaluation focus as well as programming abstraction: for example, D2K-Bench is discussed in the CUDA-centric group while evaluating Triton implementations on NVIDIA hardware.

### CUDA-Centric Benchmarks

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [KernelBench](https://arxiv.org/abs/2502.10517) | PyTorch → CUDA; 270 tasks across L1–L4 in the surveyed release; correctness and speedup | [Code](https://github.com/ScalingIntelligence/KernelBench) |
| 2025 | [ComputeEval](https://github.com/NVIDIA/compute-eval) | 128 CUDA programming problems; functional testing and selected performance tasks | [Code](https://github.com/NVIDIA/compute-eval) |
| 2025 | [robust-kbench](https://arxiv.org/abs/2509.14279) | CUDA robustness across input shapes, initializations and forward/backward settings | [Benchmark](https://github.com/SakanaAI/robust-kbench) |
| 2026 | [CUDABench](https://arxiv.org/abs/2603.02236) | Text → CUDA; 500 tasks and 1,500 natural-language prompts | [Code](https://github.com/CUDA-Bench/CUDABench) |
| 2026 | [MSKernelBench](https://arxiv.org/abs/2603.07169) | 50 operators × FP32/BF16; multi-scenario, multi-scale CUDA evaluation | [Project](https://hanyx2021.github.io/MSKernelBenchDemo/) |
| 2026 | [PTXBench](https://arxiv.org/abs/2608.17379) | Architecture-specific inline PTX; GEMM/attention on H100 and B200; dynamic instruction counts | — |
| 2026 | [D2K-Bench](https://arxiv.org/abs/2610.03226) | 26 tasks / 85 workloads; expert-guided Triton generation and design/code assessment | — |

### High-Level Kernel DSL Benchmarks

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [TritonBench](https://aclanthology.org/2025.findings-acl.1183/) | Triton operator generation; 350 tasks across the two channels summarized in the survey | — |
| 2025 | [BackendBench](https://github.com/meta-pytorch/BackendBench) | PyTorch backend correctness and performance under practical operator workloads | [Code](https://github.com/meta-pytorch/BackendBench) |
| 2026 | [KernelBenchX](https://arxiv.org/abs/2605.04956) | 176 tasks / 15 structural categories; correctness, robustness and hardware efficiency | [Code](https://github.com/BonnieW05/KernelBenchX) |
| 2026 | [MetaKernelBench](https://arxiv.org/abs/2610.05014) **†** | 74 paired CuTe DSL/TIRx problems; measures same-problem cross-DSL transfer of distilled optimization skills under matched budgets | — |
| 2026 | [KernelQuest](https://arxiv.org/abs/2611.38125v1) **‡** | A correctness verifier and 100 Triton optimization tasks with certified performance targets | [Project announcement](https://www.turing.com/blog/kernelquest-benchmark-ai-agents-triton-kernels) |

### Alternative Accelerator Benchmarks

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [NPUEval](https://arxiv.org/abs/2507.14403) | Vectorized kernel generation for AMD NPUs; correctness and cycle-level performance | [Code](https://github.com/AMDResearch/NPUEval) |
| 2026 | [NPUKernelBench](https://arxiv.org/abs/2601.07160) | 158 AscendC tasks; device-only and host–device generation on Ascend NPUs | [Benchmark](https://github.com/weich97/NPUKernelBench) · [Models](https://huggingface.co/AscendKernelGen) |
| 2026 | [AgentKernelArena](https://arxiv.org/abs/2605.16819) | 196 HIP/Triton/PyTorch tasks; complete agents and unseen-configuration generalization | — |
| 2026 | [AscendGYM](https://arxiv.org/abs/2611.17621) **†** | 48 kernels across three difficulty levels; real-workload shapes and dtypes; model/harness evaluation and Speedup-Token Score | [Code / benchmark](https://github.com/SLAI-AITP/AscendGYM) |

### Cross-Platform Benchmarks

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [MultiKernelBench](https://arxiv.org/abs/2507.17773) | 285 operators with CUDA, AscendC and Pallas backends in the surveyed release | [Code](https://github.com/wzzll123/MultiKernelBench) |
| 2026 | [EdgeKernelBench](https://arxiv.org/abs/2610.24648) **†** | Unified-IR evaluation across heterogeneous edge backends, from individual operators to compact model graphs; paired with LEKA | — |

### Production Benchmarks

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [FlashInfer-Bench](https://arxiv.org/abs/2601.00227) | Serving-trace workloads, continuous evaluation and deployment-oriented kernel substitution | [Code](https://github.com/flashinfer-ai/flashinfer-bench) |
| 2026 | [Atrex-Bench](https://arxiv.org/abs/2607.14541) **†** | 30 operators / 440 shapes from production inference traces; serving-time importance weights and per-problem roofline ceilings | [Benchmark](https://github.com/alibaba/atrex-bench) |

### Unseen-ISA Adaptation Benchmarks

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [KernelCraft](https://arxiv.org/abs/2603.08721) | Assembly kernel generation on emerging accelerators using ISA documentation and tool feedback | [Project](https://kernelcraft-cam.github.io/) |

## Kernel Generation and Optimization Techniques

The four categories below retain the organization of Section 5.1 and Table 5 of the survey. The survey snapshot contains **30 CUDA-centric methods, 15 high-level DSL methods, 8 alternative-accelerator methods and 9 cross-platform/multi-backend methods**; entries marked **†** are additional repository listings. Works are listed once by their primary focus, even when they support additional backends or combine search, training and agent orchestration.

### 1. CUDA-Centric Kernel Optimization

#### Single-Agent

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [NVIDIA / DeepSeek-R1 workflow](https://developer.nvidia.com/blog/automating-gpu-kernel-generation-with-deepseek-r1-and-inference-time-scaling/) | Verifier-guided CUDA generation with inference-time scaling | — |
| 2025 | [CUDA-LLM](https://arxiv.org/abs/2506.09092) | Feature Search and Reinforcement with compilation, correctness and latency feedback | — |
| 2025 | [Tutoring LLM into a Better CUDA Optimizer](https://doi.org/10.1007/978-3-031-99857-7_18) | Human optimization hints for CUDA assignments | [Code](https://github.com/matyas-brabec/2025-europar-llm) |
| 2025 | [EvoEngineer](https://arxiv.org/abs/2510.03760) | Evolutionary CUDA code search and population management | — |
| 2026 | [OptiML](https://arxiv.org/abs/2602.12305) | CUDA synthesis followed by profiler-guided Monte Carlo tree search | — |
| 2026 | [K-Search](https://arxiv.org/abs/2602.19128) | Co-evolving world model for optimization-intent search; CUDA and Triton | [Code](https://github.com/caoshiyi/K-Search) |
| 2026 | [CUDA-Harness](https://arxiv.org/abs/2609.00058) | Natural-language-to-CUDA generation, synthesis-based verification and adaptive refinement | — |
| 2026 | [JustGoal](https://arxiv.org/abs/2610.36434) **†** | Goal-only general-purpose agent baseline on B200; builds its own evaluation loop without predefined kernel-specific workflows | [Code](https://github.com/OpenBMB/JustGoal) |
| 2026 | [KernelSeek — Ask, Don’t Equip](https://arxiv.org/abs/2611.03517) **†** | Question-driven CUDA optimization; human guidance distilled into a reusable question bank applied by the agent | — |

#### Multi-Agent

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [AKG Kernel Agent (AIKG)](https://atomgit.com/mindspore/akg) | Agent orchestration with Triton, SWFT, CUDA C++, C++ and TileLang | [Code](https://atomgit.com/mindspore/akg) |
| 2025 | [How Many Agents Does it Take to Beat PyTorch?](https://letters.lossfunk.com/p/how-many-agents-does-it-take-to-beat) | Orchestrated strategy generation, synthesis, compilation and correctness checking | — |
| 2025 | [AI CUDA Engineer / robust-kbench](https://arxiv.org/abs/2509.14279) | Verification-guided evolutionary CUDA optimization | [Benchmark](https://github.com/SakanaAI/robust-kbench) |
| 2025 | [Astra](https://arxiv.org/abs/2509.07506) | Testing, profiling, planning and coding agents for production CUDA kernels | [Code](https://github.com/Anjiang-Wei/Astra) |
| 2025 | [CudaForge](https://arxiv.org/abs/2511.01884) | Coder–Judge refinement with correctness and hardware feedback | [Code](https://github.com/OptimAI-Lab/CudaForge) |
| 2025 | [The FM Agent](https://arxiv.org/abs/2510.26144) | Parallel generation and island-based evolutionary search | — |
| 2025 | [STARK](https://arxiv.org/abs/2510.16996) | Strategic planning, coding and debugging with search memory | — |
| 2025 | [PIKE](https://arxiv.org/abs/2511.16964) | Population search with mutation, crossover and error fixing | [Code](https://github.com/pike-project/pike) |
| 2026 | [A Two-Stage GPU Kernel Tuner Combining Semantic Refactoring and Search-Based Optimization](https://arxiv.org/abs/2601.12698) | Semantic CUDA refactoring followed by parameter search | — |
| 2026 | [KernelBlaster](https://arxiv.org/abs/2602.14293) | Memory-augmented in-context reinforcement learning for CUDA optimization | — |
| 2026 | [KernelSkill](https://arxiv.org/abs/2603.10085) | Reusable optimization skills with long-term and short-term memory | [Code](https://github.com/0satan0/KernelMem) |
| 2026 | [KEET](https://arxiv.org/abs/2605.04467) | LLM agents that explain GPU profiling evidence | — |
| 2026 | [KernelArc](https://arxiv.org/abs/2608.17071) | Multi-agent exploration across CUDA, PTX, Triton, CuTe and library configurations | — |
| 2026 | [HIERA](https://arxiv.org/abs/2608.21157) | Workload-aware planning across CUDA implementation spaces | — |
| 2026 | [CompoundingKernel](https://arxiv.org/abs/2611.19230) **†** | LLM-controlled parallel search over an external archive of correct kernels and their lineages; SOL-ExecBench evaluation on B200 | — |

#### Training-Based

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [CUDA-L1](https://arxiv.org/abs/2507.14111) | Contrastive reinforcement learning for CUDA optimization | [Code](https://github.com/ornith-ai/CUDA-L1) |
| 2025 | [Kevin](https://arxiv.org/abs/2507.11948) | Multi-turn reinforcement learning with execution feedback | [Model](https://huggingface.co/cognition-ai/Kevin-32B) |
| 2025 | [ConCuR / KernelCoder](https://arxiv.org/abs/2510.07356) | Training on curated PyTorch–reasoning–CUDA examples | [Model](https://huggingface.co/lkongam/KernelCoder) |
| 2025 | [Integrating Performance Tools in Model Reasoning for GPU Kernel Optimization](https://arxiv.org/abs/2510.17158) | Training models to use performance tools during reasoning | — |
| 2026 | [SparseRL](https://proceedings.iclr.cc/paper_files/paper/2026/file/32400dbdd8b99abe47a49e43dcb1fcf5-Paper-Conference.pdf) | Pretrained models and reinforcement learning for sparse CUDA generation | — |
| 2026 | [CUDA Agent](https://arxiv.org/abs/2602.24286) | Large-scale agentic reinforcement learning for CUDA kernel generation | [Project](https://cuda-agent.github.io/) |
| 2026 | [LEAP](https://arxiv.org/abs/2608.01804) | Adaptive pruning to reduce environment-feedback cost in kernel-generation RL | — |
| 2026 | [KernelMosaic](https://arxiv.org/abs/2611.14604) **†** | Curated CUDA tasks, verified solutions and iterative development trajectories; supervised training with execution-grounded trajectory data | — |

#### Structured CUDA Abstractions

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [CuTeGen](https://arxiv.org/abs/2604.01489) | Agentic generation of CuTe-based CUDA C++ kernels | [Code](https://github.com/taratt/cutegen) |
| 2026 | [KernelPro](https://arxiv.org/abs/2606.26453) | Raw CUDA and CuTe generation with micro-profiling tools and structured search | — |

### 2. High-Level Kernel DSL Optimization

#### Single-Agent

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [KernelBand](https://arxiv.org/abs/2511.18868v1) | Hardware-aware multi-armed bandit search for Triton optimization | — |
| 2026 | [Kernel Foundry (Huang et al.)](https://arxiv.org/abs/2605.30359) | Diagnosis-driven evolutionary Triton optimization with expert guidance | — |
| 2026 | [LLM4LLM](https://arxiv.org/abs/2608.21836) | Closed-loop Triton optimization spanning benchmarks and LLM deployment | — |

#### Multi-Agent

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [GEAK](https://arxiv.org/abs/2507.23194) | Agentic Triton generation and evaluation for AMD GPUs | [Agent](https://github.com/AMD-AGI/GEAK) · [Evaluation](https://github.com/AMD-AGI/GEAK-eval) |
| 2025 | [KernelFalcon](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/) | Autonomous Triton generation via deep agents | [Code](https://github.com/meta-pytorch/KernelAgent) |
| 2025 | [PRAGMA](https://arxiv.org/abs/2511.06345) | Profiling-reasoned multi-agent kernel optimization | — |
| 2025 | [TritonForge](https://arxiv.org/abs/2512.09196) | Profiling-guided agentic Triton refinement | — |
| 2026 | [KernelAgent](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/) | Hardware-guided profiling, diagnosis and multi-agent Triton optimization | [Code](https://github.com/meta-pytorch/KernelAgent) |
| 2026 | [KernelOPT](https://arxiv.org/abs/2609.30059) | Profiling-guided optimization of compiler artifacts, Triton and Helion kernels; multi-stage numerical validation and end-to-end performance gating; revised November 19 | [Code](https://github.com/TorchedHat/KernelOPT) |
| 2026 | [AI as a Compiler](https://arxiv.org/abs/2609.36800) | Agentic Triton-to-PTX compilation without the Triton compiler | — |

#### Training-Based

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [KernelLLM](https://huggingface.co/facebook/KernelLLM) | Supervised fine-tuning for PyTorch-to-Triton generation | [Model](https://huggingface.co/facebook/KernelLLM) · [Dataset](https://huggingface.co/datasets/GPUMODE/KernelBook) |
| 2025 | [AutoTriton](https://arxiv.org/abs/2507.05687) | Supervised fine-tuning and reinforcement learning for Triton synthesis | [Code](https://github.com/AI9Stars/AutoTriton) |
| 2025 | [TritonRL](https://arxiv.org/abs/2510.17891) | Hierarchical rewards and verification against reward hacking | — |
| 2025 | [QiMeng-Kernel (MTMC)](https://arxiv.org/abs/2511.20100) | Macro-level strategy learning and incremental micro-level implementation | [Code](https://github.com/QiMeng-IPRC/QiMeng-Kernel) |
| 2026 | [Dr. Kernel](https://arxiv.org/abs/2602.05885) | Multi-turn RL, profiling-based rewards and the KernelGYM environment | [Code / environment](https://github.com/hkust-nlp/KernelGYM) |

#### Compiler and Schedule Optimization

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [How to Train Your Little Dragon](https://arxiv.org/abs/2610.20980) **†** | SFT and reinforcement learning for an 8B model that constructs and refines TVM MetaSchedule optimization scripts | — |

### 3. Optimization for Alternative Accelerators

#### AMD GPUs and ROCm/HIP

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [GPU Kernel Scientist](https://arxiv.org/abs/2506.20807) | HIP generation through hypothesis, experiment and validation agents | — |
| 2025 | [SwizzlePerf](https://arxiv.org/abs/2508.20258) | Hardware-aware swizzling policies for locality and cache behavior | — |
| 2026 | [ARGUS](https://arxiv.org/abs/2604.18616v1) | Data-flow invariants and static feedback for a tile-based Pythonic DSL | — |
| 2026 | [AsmEvo](https://arxiv.org/abs/2608.20711) | AMDGCN assembly optimization with empirical functional-equivalence checks | — |
| 2026 | [AMDKernelVault](https://arxiv.org/abs/2609.12471) **†** | Execution-verified HIP/Triton corpus, agentic generation pipelines, and supervised / execution-aware RL training on AMD GPUs | [Code](https://github.com/AMD-AGI/hip_kernel_llm_lab) · [Dataset](https://huggingface.co/datasets/amd/AIG-Datasets) |

#### Ascend and NPU Backends

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [AscendKernelGen](https://arxiv.org/abs/2601.07160) | AscendC training with Ascend-CoT and NPUKernelBench | [Benchmark](https://github.com/weich97/NPUKernelBench) · [Models](https://huggingface.co/AscendKernelGen) |
| 2026 | [SAGE — From Experience to Expertise](https://arxiv.org/abs/2609.35568) | Adoption-aware experience reuse for data-scarce NPU kernel synthesis | — |
| 2026 | [ATRL](https://arxiv.org/abs/2610.23950) **†** | Compaction-aware, segment-level reinforcement learning for long-horizon Ascend Triton kernel generation | — |
| 2026 | [TrainBridge](https://arxiv.org/abs/2610.29171v1) **‡** | Uses GPU compilation evidence to guide Ascend NPU training-program rewrites, then refines them with target-side profiling | [Code](https://github.com/YChen-zzz/TrainBridge) |
| 2026 | [Learning a New AI Accelerator: FuriosaAI RNGD Case Study](https://arxiv.org/abs/2610.38329) **†** | Multi-agent design-tree search with self-built DSL knowledge, hardware microbenchmarks and compiler-derived legality rules | — |

#### Intel GPUs and Other Accelerators

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [Xe-Forge](https://arxiv.org/abs/2605.26118) | Hardware-aware, multi-stage Triton optimization for Intel GPUs | — |
| 2026 | [MaxKernel](https://arxiv.org/abs/2609.04523) | Multi-agent Pallas kernel generation and optimization for Google TPUs | [Code](https://github.com/AI-Hypercomputer/accelerator-agents/tree/main/MaxKernel) |

### 4. Cross-Platform and Multi-Backend Optimization

#### Cross-Platform Agentic Optimization

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2025 | [KForge](https://arxiv.org/abs/2511.13274) | Cooperating generation and profiling agents targeting CUDA and Apple Metal | — |
| 2025 | [GPU Kernel Optimization Beyond Full Builds](https://arxiv.org/abs/2512.22147) | Minimal executable programs for CUDA/HIP optimization outside full application builds | — |
| 2026 | [Kernel-Smith](https://arxiv.org/abs/2603.28342) | Evolutionary search and post-training across Triton and MACA backends | — |
| 2026 | [TileCas](https://arxiv.org/abs/2610.14740) **†** | Cross-level diagnosis, abstraction scheduling and heterogeneous search trees across TileLang, Ascend C and HIP | [Code](https://github.com/TongmingLAIC/tilecas) |
| 2026 | [LEKA / EdgeKernelBench](https://arxiv.org/abs/2610.24648) **†** | Layered IR agents coordinate computation, scheduling and memory optimization across heterogeneous edge backends; benchmark listed above | — |
| 2026 | [Evolving Agent Teams](https://arxiv.org/abs/2610.36848) **†** | Supervisor-driven team restructuring with persistent experience; kernel and serving experiments across NVIDIA, AMD and Apple silicon | [Code](https://github.com/caoshiyi/EAT) |
| 2026 | [ForgeKernel](https://arxiv.org/abs/2611.04998) **†** | Hardware-validated knowledge accumulation and continued kernel architecture evolution; NVIDIA and Ascend targets | [Code / kernels](https://github.com/OpenBMB/ForgeKernel) |

#### Multi-Backend Optimization

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [AutoKernel](https://arxiv.org/abs/2603.21331) | Bottleneck prioritization and keep-or-revert refinement for Triton/CUDA | [Code](https://github.com/RightNow-AI/autokernel) |
| 2026 | [KernelFoundry (Wiedemann et al.)](https://arxiv.org/abs/2603.12440) | Quality-diversity search and prompt evolution across kernel backends | — |
| 2026 | [GPU Forecasters](https://arxiv.org/abs/2605.31464) | Selective runtime surrogates to reduce physical GPU evaluations | [Code](https://github.com/codezakh/gpu-forecasters) |
| 2026 | [KLineage](https://arxiv.org/abs/2605.28213v1) | Verified optimization skills recovered from expert kernel lineages | [Code](https://github.com/ict-agent/klineage) |
| 2026 | [daVinci-kernel](https://arxiv.org/abs/2606.16497) | Joint RL for skill selection, kernel optimization and skill summarization | — |
| 2026 | [KernelZero](https://arxiv.org/abs/2609.33074) | Co-evolving task proposer and coder with separate CUDA and Triton models | — |
| 2026 | [Atrex-Kernel-Agent](https://arxiv.org/abs/2607.14541) **†** | Profile-driven measure–revise search, optimization dropout and a layered knowledge base for production kernels; paired with Atrex-Bench | [Agent](https://github.com/alibaba/atrex-kernel-agent) |
| 2026 | [DuoDiscover](https://arxiv.org/abs/2610.17184) **†** | Co-discovers optimization targets and fast proxy evaluators; fidelity checks and coordinated search over GPU/TPU kernels and larger software systems | — |
| 2026 | [Together Compiler](https://arxiv.org/abs/2611.14681) **†** | Continual agentic optimization of inference forward passes using a tiered persistent engine and parallelism cost model | [Technical report](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference) |

## Verification and Profiling Tools

These additions support kernel-generation and optimization workflows. They are listed separately from kernel optimizers because their primary contributions are correctness assurance and performance evidence.

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [LARK](https://arxiv.org/abs/2611.02028) **†** | Lean 4 verification of functional and memory-behavior equivalence against PyTorch references under exact arithmetic; verified segmentation and agent-generated proofs | — |
| 2026 | [Warpline](https://arxiv.org/abs/2611.04331) **†** | Automatic binary-level tracing aligned with hardware profiler data; provides warp-level evidence for agentic optimization without source instrumentation or recompilation | — |
| 2026 | [KernelArmor](https://arxiv.org/abs/2611.18754v1) **‡** | Combines LLM-generated annotations with an SMT verifier for CUDA memory and thread safety under explicit contracts | — |

LARK’s guarantees are relative to its formal semantics and exact-arithmetic assumptions; they do not establish general floating-point equivalence. Instrumented profiling results should be assessed for measurement overhead and perturbation.

## Empirical Studies

| Year | Work | Focus | Resources |
|---|---|---|---|
| 2026 | [Correct First, Fast Second](https://arxiv.org/abs/2611.12079) **†** | Controlled comparison of prompting, profiling-guided prompting, iterative refinement and multi-agent interaction with a fixed local 7B model on 30 KernelBench tasks on V100 | — |
| 2026 | [Understanding the Impact of Tolerance Threshold](https://arxiv.org/abs/2611.40607v1) **‡** | Studies how tolerance-approved numerical differences affect outputs and accuracy in 13 models using kernel replacement and controlled perturbations | — |
| 2026 | [LLMs for Roofline Arithmetic Intensity](https://arxiv.org/abs/2611.32975v1) **‡** | Evaluates source and compiler artifacts as inputs for estimating arithmetic intensity and classifying bottlenecks without running the target workload | — |

## Evaluation Dimensions

The survey compares evaluation practices along seven dimensions:

| Dimension | What to assess |
|---|---|
| Functional correctness | Compilation, executable behavior and numerical agreement with reference computations |
| Acceleration performance | Runtime improvement against clearly specified baselines |
| Robustness | Correctness and performance across unseen shapes, seeds, edge cases and execution settings |
| Efficiency | Cost of obtaining a kernel: optimization time, model inference, candidate evaluations, compilation, profiling and GPU time |
| Versatility | Coverage of operators, workload families, tensor shapes and numerical formats |
| Cross-architecture portability | Transfer across accelerator architectures and programming backends |
| Reproducibility | Availability of artifacts and controlled, repeatable correctness/performance protocols |

Reported speedups should be read together with hardware, baseline, input configuration, measurement protocol and optimization budget. Kernel runtime and the cost of discovering that kernel are separate evaluation targets.

The repository additions further motivate:

- **Matched agent baselines:** compare specialized harnesses with general-purpose or goal-only agents using the same base model, task scope and optimization budget.
- **Long-horizon accounting:** report token use, wall time, GPU time and valid measurement throughput, including failed candidates and restarts.
- **Knowledge-transfer evaluation:** measure whether reused skills improve held-out attempts, including regressions and unsuccessful source attempts.
- **Production validation:** assess assembled-model behavior and end-to-end performance across relevant shapes, dtypes and serving phases.
- **Explicit correctness contracts:** distinguish test-based numerical checks, formal guarantees and their assumptions; keep evaluator integrity separate from candidate optimization.

## Research Roadmap

Section 6 identifies complementary directions for advancing the field:

- **Broader evaluation:** assess robustness, portability, optimization cost and production integration alongside correctness and speedup.
- **Reusable human expertise:** organize optimization strategies into skills with explicit preconditions and validate their applicability through compilation, testing and measurement.
- **Integration with established optimization:** combine LLM reasoning with auto-tuning, schedule search, compiler transformations, polyhedral analysis and structured kernel abstractions.
- **Kernel-specific code models:** improve execution-semantic understanding, performance-aware generation and hardware-aware cost modeling.

Subsequent repository additions also highlight persistent knowledge and architecture evolution, adaptive agent organization, formal verification, and reliable high-throughput evaluation as directions for future research.

## Related Surveys and Background

These resources provide context and are **not additional members of the 76-study primary corpus**.

| Year | Work | Relevance |
|---|---|---|
| 2023 | [Optimization Techniques for GPU Programming](https://doi.org/10.1145/3570638) | Established GPU optimization techniques and their relationships |
| 2024 | [Large Language Models for Software Engineering: A Systematic Literature Review](https://doi.org/10.1145/3695988) | Broader LLM-assisted software engineering context |
| 2026 | [A Survey on Large Language Models for Code Generation](https://doi.org/10.1145/3747588) | General-purpose code language models and generation methods |
| 2025 | [CuAsmRL: Optimizing GPU SASS Schedules via Deep Reinforcement Learning](https://doi.org/10.1145/3696443.3708943) | Related reinforcement-learning-based instruction scheduling; not an LLM-centered method |

Useful documentation: [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · [Triton](https://triton-lang.org/main/index.html) · [Pallas](https://docs.jax.dev/en/latest/pallas/index.html) · [Nsight Compute](https://docs.nvidia.com/nsight-compute/)

## Common Terms

| Term | Meaning |
|---|---|
| AOT / JIT | Ahead-of-time / just-in-time compilation |
| CTA | Cooperative thread array |
| CuTe | CUDA C++ abstractions for composing thread/value layouts and tiled computations |
| DSL | Domain-specific language; Triton and Pallas are kernel DSLs |
| FSR | Feature Search and Reinforcement, the framework introduced by CUDA-LLM |
| GEMM | General matrix multiplication |
| HIP | Heterogeneous-compute Interface for Portability |
| ILP | Instruction-level parallelism |
| ISA | Instruction set architecture |
| LLM | Large language model |
| MCTS | Monte Carlo tree search |
| NCU | NVIDIA Nsight Compute, a GPU kernel profiler |
| NPU / TPU | Neural processing unit / tensor processing unit |
| PTX | Parallel Thread Execution, NVIDIA's virtual ISA |
| RL / SFT | Reinforcement learning / supervised fine-tuning |
| ROCm | AMD's GPU software platform |
| SASS | NVIDIA GPU native machine instructions |
| SM | Streaming multiprocessor |
| TMA | Tensor Memory Accelerator |

## Contributing

Contributions and corrections are welcome. Please open an issue or pull request and follow [CONTRIBUTING.md](./CONTRIBUTING.md).

For a new entry, include its title, first public availability date, paper or first-party source, target hardware/backends, benchmark or method category, and available artifacts. Distinguish released implementations from supporting artifacts and announced releases. When one work introduces both a benchmark and an optimizer, link the entries and count it once when reporting independent studies.

## Citation

If this repository or survey is useful for your research, please cite the survey. The entry below describes the survey manuscript; the living README also contains later repository additions.

```bibtex
@misc{li2026dlkernel,
  title = {Recent Advances in Deep Learning Kernel Optimization Using Large Language Models},
  author = {Li, Tianlin and Yang, Chenxi and Sun, Qitong and Zhang, Xiaoyu and Hu, Qiang and Tang, Zhe and Chen, Sheng and Yang, Fei and Liu, Aishan and Liu, Xianglong and Shen, Chao and Le Traon, Yves and Liu, Yang},
  year = {2026},
  howpublished = {Survey manuscript},
  url = {https://github.com/luckily268/Awesome-GPU-Kernel-Optimization}
}
```

## License

This repository is licensed under the [MIT License](./LICENSE).
