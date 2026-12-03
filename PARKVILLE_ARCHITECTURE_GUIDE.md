# Parkville LLM - llama.cpp Architecture Guide

> Beginner-friendly documentation of how this codebase (a fork of
> [llama.cpp](https://github.com/ggml-org/llama.cpp)) works, based on reading the
> actual source. Sections marked **[SUGGESTION]** are optimization ideas, not
> existing code. Everything else describes code that exists today.

Target hardware for all optimization advice: **Intel i5-8250U (Kaby Lake R),
4 cores / 8 threads, 16 GB RAM, Intel UHD 620**. This CPU has AVX2, FMA, F16C,
BMI2, SSE4.2 - but **no AVX-512 and no AVX-VNNI** (those need Ice Lake+).

---

## 1. Project Overview

llama.cpp runs large language models locally on commodity hardware. A model is
stored as a single `.gguf` file containing:

- hyper-parameters and tokenizer metadata (KV pairs in the GGUF header),
- quantized weight tensors (e.g. Q4_K_M, Q8_0),
- the tokenizer vocabulary.

At runtime the library:

1. Parses the GGUF file and memory-maps or reads the weights (`src/llama-model-loader.cpp`).
2. Builds an in-memory tensor graph description of the model.
3. Per decode step, builds a `ggml_cgraph` of tensor operations (matmuls,
   attention, norms, sampling logits) via `src/llama-graph.cpp` and the
   per-architecture files in `src/models/*.cpp`.
4. Executes that graph on a backend. On our hardware the only relevant backend
   is **CPU** (`ggml/src/ggml-cpu/`), which runs C/C++ kernels over GGML
   tensors, multithreaded.
5. Samples the output logits into the next token and repeats.

The public C API is in `include/llama.h`; the C++ core lives in `src/`.

### How the pieces fit together

```
tools/cli or tools/server          <- user-facing programs
        |
        v
common/ (arg.cpp, common.cpp, chat.cpp, sampling.cpp, jinja/)   <- params, chat templates, sampler chain
        |
        v
src/llama*.cpp                     <- llama_model, llama_context, llama_memory (KV cache), llama_sampler, llama_vocab
        |
        v
ggml/                             <- tensor library: ggml_cgraph, ggml-backend abstraction, ggml-cpu kernels
        |
        v
ggml/src/ggml-cpu/                <- actual CPU kernels (ops.cpp, quants.c, vec.cpp, repack.cpp)
```

`ggml` is a standalone tensor library; `src/` is llama-specific logic on top.
Backends (CUDA, Metal, Vulkan, CPU, ...) are separate directories under
`ggml/src/` and self-register at runtime in `ggml/src/ggml-backend-reg.cpp`.

---

## 2. Architecture: prompt -> response

### 2.1 Parameter parsing and process startup

**CLI entry:** `tools/cli/main.cpp` -> `llama_cli()` in
`tools/cli/cli.cpp:33`:

1. `common_params params;` then `common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)` (`common/arg.cpp`, ~4900 lines of CLI flags).
2. `common_init()` then `llama_backend_init()` (`src/llama.cpp`) which loads
   backend libraries (`ggml_backend_load_all()` in
   `ggml/src/ggml-backend.cpp`) - on Windows this is where dynamic backends are
   discovered, or the statically-linked CPU backend is registered.
3. `cli_context ctx_cli(params); ctx_cli.init(); ctx_cli.run();`
   (`tools/cli/cli-context.cpp`).

Notably, this fork's CLI is a thin client: unless `--server-base` is given it
**spawns `llama-server` as a subprocess** (`cli-server.h`, `cli_context::init()`
line 94-133) and talks HTTP to it. The same server binary also runs standalone
(`tools/server/server.cpp`). So the real inference path is the server's.

### 2.2 Server startup and model load

`llama_server()` in `tools/server/server.cpp:860`:

- `common_params_parse(...)`
- `llama_backend_init()`
- `ctx_server.load_model(params)` -> `server_context_impl::load_model()` in
  `tools/server/server-context.cpp:1224`, which calls
  **`common_init_from_params(params_base)`** at line 1326.

`common_init_from_params` (`common/common.cpp:1437`) is the single funnel used
by every tool:

1. `common_model_params_to_llama(params)` (line 1691) - converts CLI params to
   `llama_model_params` (device list, tensor splits, load mode, LoRA, etc.).
2. `common_context_params_to_llama(params)` (line 1743) - fills
   `llama_context_params`: `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`
   (from `--parallel`), `n_threads`, `n_threads_batch`, `flash_attn_type`,
   `type_k`/`type_v` (KV cache dtype, `--cache-type-k/v`), `kv_unified`, etc.
3. `common_fit_apply(...)` (line 1238) - optional `--fit` memory-fitting pass.
4. `common_model_load(...)` (line 1730) -> `llama_model_load_from_file()`
   (`src/llama.cpp:459`) -> `llama_model_load_from_file_impl()` ->
   `llama_model_loader` (`src/llama-model-loader.cpp`, ~2000 lines).
5. LoRA adapters loaded, samplers initialized (`common_sampler_init`,
   `common/sampling.cpp:191`), backend samplers bound into `cparams.samplers`.
6. `llama_init_from_model(model, cparams)` (`src/llama.cpp`) constructs the
   `llama_context` (see section 4).
7. `pimpl->threadpools.init(lctx, params)` (`common/common.cpp:1813`) creates
   **two** GGML thread pools: one for single-token decode (`n_threads`) and one
   for prompt/batch processing (`n_threads_batch`, falls back to `n_threads`).

### 2.3 Per-request flow in the server

HTTP requests are parsed (`server-http.cpp`), turned into `server_task`s and
queued in `server_queue` (`server-queue.cpp`); slots are scheduled in
`server_slot` objects (`server-slot-sched.cpp`). The decode loop is
`server_context_impl::update_slots()` (`server-context.cpp:3500`):

1. `pre_decode()` - collects pending tokens from all active slots into a
   shared `llama_batch` (`batch`), up to `n_batch` tokens.
2. `batch.render(off, n_tokens)` + `decode(n_batch, off)`
   (`server-context.cpp:3598-3599`, function at line 4607) - this chunks the
   batch into `n_batch`-sized pieces and calls `llama_decode(ctx_tgt, batch)`.
3. After `llama_decode`, `process_token()` (`server-context.cpp:2084`) calls
   `common_sampler_sample()` (`common/sampling.cpp:614`) for each slot that
   produced logits, accepts the sampled token, detokenizes, and streams the
   piece to the HTTP response.

So a request moves:

```
HTTP request -> server_queue -> server_slot -> update_slots()
   -> llama_decode() -> [tokenize happened earlier via llama_tokenize]
   -> llama_context::decode -> ggml graph compute
   -> logits -> sampler chain -> llama_sampler_accept
   -> llama_token_to_piece / detokenize -> HTTP SSE chunk
```

Prompt tokenization happens earlier: `llama_tokenize()` (`src/llama-vocab.cpp:4824`)
applied to the chat-template-formatted prompt. Chat templates are rendered by
the Jinja engine in `common/jinja/` (used by `common/chat.cpp` and the server's
`server-chat.cpp`) or the legacy `llama_chat_apply_template()` (`src/llama.cpp:503`).

---

## 3. Folder Structure (important parts)

| Path | Responsibility |
|---|---|
| `tools/cli/` | Interactive CLI. Thin client that spawns `llama-server` or connects to one. |
| `tools/server/` | `llama-server`: HTTP API, slot scheduling, batching, SSE streaming. |
| `tools/llama-bench/` | Benchmark tool: pp (prompt processing) / tg (token generation) timings. |
| `tools/quantize/` | `llama-quantize`: requantize a GGUF to a smaller dtype. |
| `tools/tokenize/`, `tools/perplexity/`, `tools/fit-params/` | Tokenizer debug, PPL eval, memory-fit helper. |
| `common/` | Shared lib: CLI arg parsing (`arg.cpp`), `common_params`, init helpers (`common.cpp`), chat (`chat.cpp` + `jinja/`), sampler wrappers (`sampling.cpp`), download/HF cache. |
| `src/llama*.cpp/.h` | Core inference library: model, context, KV cache/memory, graph, batch, vocab, sampler. |
| `src/models/*.cpp` | Per-architecture graph builders (e.g. `llama.cpp` for Llama, `qwen3.cpp`, `gemma.cpp`, `deepseek*.cpp`). |
| `include/llama.h` | Public C API consumed by tools and external apps. |
| `ggml/` | Tensor library. `ggml/src/ggml-backend*.cpp` = backend abstraction/scheduler. `ggml/src/ggml-cpu/` = CPU kernels (`ops.cpp`, `quants.c`, `vec.cpp`, `repack.cpp`, `simd-gemm.h`). |
| `ggml/src/ggml-cpu/arch/` | Per-ISA SIMD code paths (compiled variants selected at build/runtime). |
| `conversion/` + `gguf-py/` + `convert_*.py` | HF->GGUF conversion scripts. |
| `tests/` | C++ unit tests (`test-*.cpp`) and Python tests; `tests/llama-context/` etc. |
| `docs/` | Build and backend docs. |
| `cmake/` | CMake helper modules. |

---

## 4. Inference Flow (deep dive)

### 4.1 Model loading and GGUF parsing

`llama_model_load_from_file_impl()` (`src/llama.cpp`, called from
`llama_model_load_from_file` at line 459) creates a `llama_model_loader`
(`src/llama-model-loader.cpp`). The loader:

- opens the GGUF via `gguf_init_from_file` (`gguf-py` is Python; the C side is
  `ggml/src/gguf.cpp`), reads KV metadata and tensor infos,
- decides per-tensor which `ggml_backend_buffer_type` (memory type) to use:
  `select_weight_buft()` / `weight_buft_supported()` (loader lines ~1015-1170),
  honoring `--tensor-split`, `--override-tensor`, `-ngl`/device placement,
- maps weight data: `init_mappings()` (line 1505) creates `llama_mmap`
  mappings (`src/llama-mmap.cpp`) when `use_mmap` is set
  (`load_mode == LLAMA_LOAD_MODE_MMAP|AUTO|MLOCK`, loader line 564), or reads
  tensors into allocated buffers otherwise (`read_lazy` / direct IO paths),
- instantiates the architecture-specific model builder from `src/models/`
  (dispatched via `llama_model_loader::load_tensors` / model registry),
  creating the weight `ggml_tensor`s inside `ggml_context`s backed by the
  chosen buffer types.

`llama_model_params` fields that matter for us: `n_gpu_layers` (0 = CPU only),
`main_gpu`, `devices`, `tensor_split`, `load_mode`, `lazy_mode`,
`use_extra_bufts`, `no_host`, `kv_overrides`, `tensor_buft_overrides`.

### 4.2 Context creation

`llama_init_from_model()` -> `new llama_context(model, cparams)`
(`src/llama-context.cpp`, ctor near top of file). It:

- resolves batch/context sizes (`n_ctx`, `n_ubatch`, `n_outputs_max`,
  `n_outputs_max_per_seq` - lines ~350-450, logged at startup),
- allocates the KV cache / memory state via `llama_memory` hierarchy
  (`src/llama-memory.cpp`, `src/llama-kv-cache.cpp`, plus `llama-kv-cache-*`
  variants for hybrid/RWKV/DSA models and `llama-memory-recurrent.cpp`),
- allocates the compute buffer and creates the backend scheduler:
  `sched.reset(ggml_backend_sched_new(...))` at `llama-context.cpp:782`,
- sets up `resolve_fused_ops()` (line 666) for CPU op fusion decisions,
- creates sampler backends if `cparams.samplers` is set (line ~1733).

KV cache details (`src/llama-kv-cache.cpp`, `llama-memory-hybrid*.cpp`):
per-layer K/V tensors of type `cparams.type_k`/`type_v` (set by
`--cache-type-k`, `--cache-type-v`; default F16). `--ctx-size` controls
`n_ctx`; sequences share the unified cache when `kv_unified` is on;
`--flash-attn` selects `flash_attn_type` (`src/llama-cparams.h:41`), which
enables the fused attention kernel path in the graph builder.

### 4.3 Batching

A `llama_batch` (`src/llama-batch.cpp`) holds tokens with `pos`, `n_seq_id`,
`seq_id`, `logits` flags, `embd` rows. The server builds one batch across all
slots up to `n_batch` tokens; `llama_context::decode()`
(`llama-context.cpp:2147`) calls `balloc->init(...)`, checks output limits,
then loops over micro-batches of `n_ubatch` tokens via
`memory->init_batch(*balloc, cparams.n_ubatch, embd_all)` and
`process_ubatch()` (line 1820).

`process_ubatch()`:

- calls `ggml_backend_sched_reset` + `ggml_backend_sched_alloc_graph`
  (lines 1849-1864) to allocate the graph in the compute buffer,
- `graph_compute()` (line 3105) -> `ggml_backend_sched_graph_compute_async`
  (line 3126) -> backend splits -> CPU backend `graph_compute`
  (`ggml/src/ggml-cpu/ggml-cpu.cpp:170`) -> `ggml_graph_compute()`
  (`ggml/src/ggml-cpu/ggml-cpu.c`) which walks nodes and dispatches to per-op
  kernels in `ggml-cpu/ops.cpp`, `quants.c`, `vec.cpp`, using the thread pool
  (`struct ggml_threadpool`, `ggml-cpu.c:490`; `ggml_get_n_tasks()` line 2295
  decides per-node thread counts),
- copies logits (`t_logits`) back to host via
  `ggml_backend_tensor_get_async` (lines ~1994-2063).

The graph itself is built per layer by the model file under `src/models/`
(e.g. `src/models/llama.cpp`) using helpers in `src/llama-graph.cpp`;
`llama_context` drives `llm_graph_result` and KV-cache updates through
`llama_memory_context_i` (`src/llama-memory.cpp`, `src/llama-kv-cache.cpp`).

### 4.4 Sampling and detokenization

- `common_sampler_sample()` (`common/sampling.cpp:614`) runs the sampler
  chain built in `common_sampler_init` (line 191): penalties (dry, freq/pres),
  top-k (`llama_sampler_init_top_k`), top-p, top-n-sigma, min-p, xtc, typical,
  temperature, then `dist`/`greedy` (`src/llama-sampler.cpp` holds the
  implementations; `llama_sampler_sample` at line 896, `llama_sampler_accept`
  at line 373). This fork also supports **backend sampling**: samplers can be
  attached to the context (`cparams.samplers`) and executed inside the graph.
- The sampled token is appended to the slot's token list; the next decode
  step feeds it back as input.
- Output text: `llama_token_to_piece` / `llama_detokenize`
  (`src/llama-vocab.cpp:4835/4845`); BPE/SentencePiece/unigram logic lives in
  `llama-vocab.cpp`.

### 4.5 Generation loop summary

```
update_slots()                       tools/server/server-context.cpp:3500
  -> batch.render() + decode()       :3598 / :4607
     -> llama_decode()               src/llama-context.cpp:5075
        -> llama_context::decode     :2147 (split into ubatches)
           -> memory->init_batch     src/llama-memory.cpp / llama-kv-cache.cpp
           -> process_ubatch         :1820
              -> graph build         src/llama-graph.cpp + src/models/<arch>.cpp
              -> graph_compute       :3105
                 -> ggml_backend_sched_graph_compute_async   ggml-backend.cpp:2485
                    -> ggml_backend_cpu_graph_compute        ggml-cpu.cpp:170
                       -> ggml_graph_compute                 ggml-cpu.c
           -> copy logits to host
  -> common_sampler_sample           common/sampling.cpp:614
     -> llama_sampler_sample/accept  src/llama-sampler.cpp:896/373
  -> llama_token_to_piece            src/llama-vocab.cpp:4835
  -> stream HTTP response
```

---

## 5. Build Flow

Top-level `CMakeLists.txt` + `ggml/CMakeLists.txt` + per-dir `CMakeLists.txt`;
`Makefile` and `CMakePresets.json` wrap common configurations.

Key options (verified in `ggml/CMakeLists.txt` and root `CMakeLists.txt`):

- `GGML_NATIVE` (default ON) - `-march=native`; enables the best ISA for the
  build machine. On the i5-8250U this yields AVX2/FMA/F16C/BMI2 paths.
- `GGML_AVX`, `GGML_AVX2`, `GGML_FMA`, `GGML_F16C`, `GGML_BMI2`, `GGML_SSE42` -
  individual ISA toggles (default follows `GGML_NATIVE`).
- `GGML_AVX512*`, `GGML_AVX_VNNI` - OFF by default; correctly so for Kaby Lake
  (these ISAs do not exist on i5-8250U).
- `GGML_CPU` - the only backend we need; all others (`GGML_CUDA`, `GGML_METAL`,
  `GGML_VULKAN`/`GGML_VK`, `GGML_RPC`, `GGML_BLAS`, `GGML_LLAMAFILE`, ...) are
  OFF unless requested. A CPU-only build avoids compiling ~20 unused backend
  trees.
- `GGML_BACKEND_DL` - build backends as dynamic libraries (requires
  `BUILD_SHARED_LIBS`); useful if we ever add backends, unnecessary for
  CPU-only.
- `GGML_LTO` - link-time optimization (OFF by default).
- `GGML_CPU_REPACK` (default ON) - runtime Q4_0->Q4_X_X repacked weights
  (`ggml-cpu/repack.cpp`), faster matmul at the cost of a one-time repack on
  load.
- `GGML_CPU_KLEIDIAI` (default OFF) - KleidiAI kernels; x86 support is limited,
  likely irrelevant for us.
- `GGML_CPU_ALL_VARIANTS` - build multiple CPU ISA variants (needs
  `GGML_BACKEND_DL`).
- `LLAMA_BUILD_COMMON`, `LLAMA_BUILD_TOOLS`, `LLAMA_BUILD_SERVER`,
  `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_EXAMPLES` - what gets compiled.
- `LLAMA_SANITIZE_*`, `LLAMA_FATAL_WARNINGS` - debugging options.

Build steps (typical):

```
cmake -B build -DGGML_NATIVE=ON            # CPU-only, native ISA
cmake --build build --config Release -j 8
```

Produces `build/bin/Release/` (Windows) binaries: `llama-server.exe`,
`llama-cli.exe`, `llama-bench.exe`, `llama-quantize.exe`, `llama-perplexity.exe`,
plus `ggml.dll`/`llama.dll` (or static libs). Backend code for CPU is compiled
into the ggml library directly (no separate backend .dll unless
`GGML_BACKEND_DL`).

Dependencies: only a C++17/20 toolchain and CMake; no external runtime deps for
the CPU path (JSON, HTTP server, etc. are vendored or header-only in
`vendor/`/`common/`).

---

## 6. Performance Characteristics (confirmed from code)

- **Decode (token generation) is memory-bandwidth bound**: each step reads all
  active weights once. On i5-8250U (~dual-channel DDR4, ~25-35 GB/s real), a
  7B Q4 model (~4 GB) caps around 6-9 tok/s no matter how many threads.
  More threads mostly add barrier overhead (`ggml_barrier`, `ggml-cpu.c:585`).
- **Prompt processing is compute bound** and scales with threads; this is why
  `n_threads_batch` exists separately (`llama_context_params`,
  `src/llama-cparams.h:21`; wired in `common_context_params_to_llama`,
  `common/common.cpp:1754`).
- Per-node parallelism is decided in `ggml_get_n_tasks()` (`ggml-cpu.c:2295`)
  - small ops run single-threaded, big GEMMs/row-parallel ops use all threads.
- Two thread pools are created in `common_threadpools::init`
  (`common/common.cpp:1813`) so decode and batch can use different thread
  counts and priorities (`common_cpu_params`, `common/common.h:74`).
- Quantized matmuls live in `ggml/src/ggml-cpu/quants.c` (and `vec.cpp`,
  `repack.cpp` for the repacked Q4_0 path). K-quants (Q4_K, Q5_K, Q6_K, Q8_K)
  use `vec_dot` kernels in `ggml-cpu/arch/<isa>/` - the AVX2/F16C variants are
  what we get on Kaby Lake.
- KV cache memory = `n_ctx * n_layer * n_kv_head * head_dim * 2 (K+V) * dtype`.
  `--cache-type-k q8_0 --cache-type-v q8_0` roughly halves KV memory vs f16;
  KV quantization kernels live in the same quants/ops code.
- Activation/compute buffers are allocated once per graph shape via
  `ggml_backend_sched` (`ggml-backend.cpp`) with a realloc callback
  (`sched_graph_realloc`, `llama-context.cpp:3086`) - allocation churn is
  already handled.
- Model weights with `use_mmap` are demand-paged by the OS
  (`llama-mmap.cpp`, `llama_model_loader::init_mappings`); `--load-mode mlock`
  pins them (`llama_mlock`, `src/llama-mmap.cpp:920`) but 16 GB RAM means
  locking a large model can hurt. `--no-mmap` reads fully into RAM.
- `--fit` (`common_fit_apply`, `common/common.cpp:1238`) auto-sizes
  `n_ctx`/`n_batch` to fit device memory.
- Flash attention (`--flash-attn`) avoids materializing the full attention
  matrix and is generally faster + less memory for long contexts on CPU.
- Speculative decoding exists (`common/speculative.cpp`, draft models,
  `COMMON_SPECULATIVE_TYPE_*`) - on a 4-core CPU a small draft model rarely
  pays off because both models compete for the same memory bandwidth, but it
  is an option to benchmark.
- MoE expert caching (`cparams.moe_cache_size`, `src/llama-moe-cache.cpp`)
  can reduce RAM traffic for MoE models.

Bottlenecks specific to our hardware: single-channel-effective memory
bandwidth, no AVX-512/VNNI (so Q4_K dot products run AVX2/F16C paths), thermal
throttling on a laptop U-series CPU, and 16 GB RAM ceiling for model + KV +
OS.

---

## 7. Parkville Optimization Roadmap

Ordered cheapest/safest first. Every item names the files/functions involved.
**[SUGGESTION]** = proposed change, not existing behavior.

### Phase 0 - Baseline (no code changes)

- Build CPU-only with native flags (see section 5).
- Benchmark with `tools/llama-bench` (`pp512`, `tg128` at minimum) on a fixed
  GGUF, plus `llama-server` timings (`timings.prompt_per_second`,
  `timings.predicted_per_second` - already reported by the server/cli,
  `cli-context.cpp:377`).
- Record: tok/s prompt, tok/s generation, peak RAM (Task Manager / `--verbose`).

### Phase 1 - Runtime parameters (no code changes)

All are CLI flags consumed by `common_params_parse` (`common/arg.cpp`) ->
`common_context_params_to_llama` (`common/common.cpp:1743`).

1. **Thread counts**: try `-t 4` vs `-t 8` for decode and
   `--threads-batch 8` for prompt. Decode is bandwidth-bound; more threads
   than physical cores (4) often hurts. Measure with llama-bench.
2. **Batch sizes**: `--n-ubatch 512/1024/2048`. Larger ubatch = fewer graph
   launches for prompt processing but more activation memory; on 16 GB keep
   an eye on RAM.
3. **KV cache dtype**: `--cache-type-k q8_0 --cache-type-v q8_0` (or q4_0) to
   cut KV RAM for long contexts; small quality cost.
4. **Flash attention**: `--flash-attn on` (auto/enable) - less memory traffic
   in attention.
5. **Context size**: right-size `-c`; KV cache scales linearly with `n_ctx`.
6. **Model quant**: use Q4_K_M or IQ4_XS-class quant; avoid Q8_0+ if RAM is
   tight. Requantize with `tools/quantize` if needed.
7. **`--load-mode`**: `mmap` (default) vs `mlock` vs `none` - measure cold vs
   warm start and RAM.

### Phase 2 - Build configuration [SUGGESTION]

- Ensure the build is CPU-only and `GGML_NATIVE=ON`. If using presets, audit
  that no GPU backend flags leaked in.
- Try `GGML_LTO=ON` - modest gains possible, longer link times.
- [SUGGESTION] Consider `GGML_BACKEND_DL=ON` + `GGML_CPU_ALL_VARIANTS=ON` only
  if we need to run the same binaries across different CPUs; for a single
  machine `GGML_NATIVE` is simpler and at least as fast.
- [SUGGESTION] `-DGGML_AVX_VNNI=OFF`, `-DGGML_AVX512*=OFF` explicitly, to avoid
  accidental illegal-instruction builds on Kaby Lake if presets change.

Files: `CMakeLists.txt`, `ggml/CMakeLists.txt`, `CMakePresets.json`.

### Phase 3 - Code-level hotspots [SUGGESTION]

Ordered by expected payoff/effort for CPU decode on Kaby Lake:

1. **Threading for decode** (`ggml/src/ggml-cpu/ggml-cpu.c`,
   `ggml_get_n_tasks()` line 2295, `ggml_barrier` line 585):
   decode-time GEMVs are memory-bound; barrier synchronization across 8
   threads on tiny per-token graphs may cost more than it saves. Possible
   work: tune `n_tasks` heuristics for `n=1` decode vs `n>1` prompt shapes,
   or reduce barrier frequency for small ops. Risk: medium - this code is
   shared by all CPU inference; must benchmark pp and tg separately.
2. **`vec_dot` kernels** (`ggml/src/ggml-cpu/arch/x86/quants.c` and
   `ggml-cpu/quants.c`): Kaby Lake has F16C+AVX2+FMA. Verify the AVX2/F16C
   kernels are selected (they should be via `GGML_NATIVE`). Possible work:
   micro-optimize the Q4_K/Q6_K dot-product inner loops, e.g. better
   prefetching or avoiding redundant sign-extension. Risk: high - subtle
   numerical/perf regressions; needs `test-backend-ops` and perplexity checks.
3. **Repack path** (`ggml-cpu/repack.cpp`, `GGML_CPU_REPACK=ON`): confirm Q4_0
   repack is active for our quant; if we mostly run K-quants, check whether
   equivalent repacked layouts exist for Q4_K (they do not upstream -
   [SUGGESTION] a K-quant repack/interleave could help but is a large change;
   defer).
4. **Logits copy / output path** (`llama-context.cpp` `process_ubatch`
   ~1994-2063, `output_reorder`): for large vocabularies (e.g. 128k+), the
   logits tensor copy and argmax scan can be non-trivial. [SUGGESTION]
   check whether logits are copied for every ubatch token vs only
   `logits=true` positions (already handled via `n_outputs`), and whether
   `common_sampler_sample` could read logits directly on the CPU buffer.
5. **Memory/allocator** (`ggml-alloc.c`, `ggml-backend.cpp` sched): mostly
   already optimized (buffers allocated once, realloc callback). Low priority.
6. **Concurrency (server)** (`tools/server/server-context.cpp`,
   `update_slots` line 3500, `server_queue`): for multi-client serving,
   continuous batching already shares one decode across slots. [SUGGESTION]
   areas: `n_parallel`/`n_seq_max` tuning, slot reuse, prompt cache hits
   (`--cache-reuse` style logic if present in this fork - check
   `server-context.cpp` for slot prompt caching). On 4 cores, serving >1
   concurrent sequence mostly splits bandwidth; gains are in latency hiding,
   not throughput.
7. **Stability** (`llama-context.cpp` decode error paths, KV cache shift
   `llama_memory_can_shift`/`memory_update`, server `abort_all_slots`):
   for long-running server, audit OOM paths - `decode()` returns -2 on
   `LLAMA_MEMORY_STATUS_FAILED_PREPARE` then retries after `memory_update(true)`
   cache optimization (lines ~2278-2290). [SUGGESTION] add metrics/logging
   around context-shift events, since thrashing KV shifts on a small-RAM
   machine is a real failure mode.

### Phase 4 - Model-specific [SUGGESTION]

- Prefer dense small models (e.g. 3-8B Q4_K_M) over large MoE on this
  hardware; MoE helps only if expert caching (`moe_cache_size`) keeps the
  working set in RAM.
- If using a Llama-family model, its graph is `src/models/llama.cpp`;
  attention path selection (flash vs non-flash) is in the graph builder and
  `cparams.flash_attn_type` - a wrong flag choice shows up directly in tg
  tok/s.

---

## 8. Change Impact Guide

For each suggested modification: what changes, why, dependencies, risks.

| # | Change | What it changes | Why | Depends on | Risks |
|---|--------|-----------------|-----|------------|-------|
| 1 | `-t`/`--threads-batch` values | `cpuparams.n_threads`, `cpuparams_batch.n_threads` -> `cparams.n_threads*` -> `common_threadpools::init` (`common.cpp:1813`) -> ggml threadpool sizes | Match thread count to physical cores; split decode vs prompt threading | Nothing; runtime flag | Wrong values can reduce tok/s; always A/B with llama-bench |
| 2 | `--n-ubatch`/`--n-batch` | `cparams.n_batch`, `n_ubatch` -> `balloc->init`, `memory->init_batch` chunking (`llama-context.cpp:2262`) | Control activation memory and graph-launch overhead | RAM headroom; embeddings need `n_batch <= n_ubatch` | Too large: OOM on 16 GB; too small: slower prompt processing |
| 3 | `--cache-type-k/v` | `cparams.type_k/type_v` -> KV cache tensor dtypes (`llama-cparams.h`, kv-cache alloc) | Halve KV memory; allow longer `-c` | Quantized KV kernels for chosen types | Minor perplexity impact; some ops may be slower on quantized K/V |
| 4 | `--flash-attn` | `cparams.flash_attn_type` -> attention op selection in `src/models/*` graph builders | Less attention memory traffic | Model must support FA path; check `llama_flash_attn_type` enum | Rare correctness issues on some archs; verify outputs |
| 5 | Build flags (`GGML_NATIVE`, ISA toggles, `GGML_LTO`, CPU-only) | Compile-time code paths in `ggml-cpu/arch/*`, linker opts | Best ISA for Kaby Lake; smaller/faster binary | Toolchain; rebuild from clean | Wrong ISA flags -> SIGILL; LTO -> long builds |
| 6 | Threading heuristics in `ggml_get_n_tasks`/`ggml_barrier` (`ggml-cpu.c`) | How ops split work across the threadpool | Reduce sync overhead on decode | Deep understanding of node shapes per model | Global perf regression; needs per-model benchmarking |
| 7 | `vec_dot` kernel tuning (`ggml-cpu/quants.c`, `arch/x86/*`) | Inner loops of quantized matmul - the hottest code | Direct tok/s gains | Correctness must be bit-exact-ish; F16C/AVX2 intrinsics knowledge | Wrong results or worse perf; validate with tests + PPL |
| 8 | Logits/output path (`process_ubatch`, `output_reorder`, sampling) | Where logits are copied and reduced | Cut per-token CPU overhead for big vocabs | Profiling evidence first | Latency regressions if copies moved wrongly |
| 9 | Server batching/slots (`server-context.cpp`) | Scheduling across concurrent requests | Better multi-user latency/throughput | Understanding of `server_slot`, `server_queue` | Deadlocks/starvation; complex state machine |
| 10 | KV shift/OOM handling (`memory_update`, decode -2 retry) | Context-shift and cache-optimization behavior | Stability on memory pressure | `llama-memory*.cpp` semantics | Infinite retry loops; silent quality loss if shift misbehaves |

Rule of thumb: change runtime flags first (measurable, reversible), then build
flags, then kernel code only with benchmarks proving the hotspot.

---

## 9. Testing & Verification

- **Build**: `cmake --build build --config Release` must stay warning-clean
  (`LLAMA_ALL_WARNINGS=ON` default).
- **Unit tests**: `build/bin/Release/test-*.exe` - most relevant:
  `test-backend-ops` (validates every ggml op against reference - run after
  ANY kernel change), `test-gguf`, `test-kv-cache`, `test-batch-alloc`,
  `test-sampling`, `test-grammar-*`, `tests/llama-context/`.
- **Correctness of outputs**: run a fixed prompt before/after and diff the
  generated text; use `llama-perplexity` on a small text for a numeric check.
  Tiny numeric drift from kernel changes is expected; large drift is a bug.
- **Benchmarks**: `llama-bench -m model.gguf -p 512 -n 128` (pp/tg). Run each
  config 3+ times, record median. Also measure via `llama-server` real
  requests since slot/batching overhead differs.
- **Memory**: watch peak working set during `pp` (activation peak) and steady
  state during `tg`; KV cache size = f(n_ctx, layers, dtype) - compute expected
  and compare.
- **Regression strategy**: keep a bench script + baseline JSON; for kernel
  changes require `test-backend-ops` pass AND tg tok/s not worse than ~2%.

---

## 10. Recommended Implementation Order (beginner-friendly)

1. **Get a clean CPU-only build** (Phase 0-2). Understand `cmake --build`.
2. **Baseline benchmarks** with llama-bench + server; write down numbers.
3. **Tune flags only** (Phase 1): threads, ubatch, KV dtype, flash-attn,
   ctx size, quant choice. Re-benchmark after each single change.
4. **Read before editing**: for any kernel work, read `ggml-cpu.c` node
   dispatch and the relevant `ops.cpp`/`quants.c` function end-to-end first.
5. **First code change candidate**: thread-count heuristics or logits path -
   small, isolated, easy to A/B. Avoid `vec_dot` until comfortable with SIMD.
6. **Validate**: `test-backend-ops`, fixed-prompt diff, llama-bench, PPL.
7. **Only then** consider deeper work (repack layouts, server scheduling,
   speculative decoding evaluation).

Key files to keep open while working:

- `common/common.cpp` (`common_init_from_params`, `common_context_params_to_llama`)
- `tools/server/server-context.cpp` (`update_slots`, `decode`, `process_token`)
- `src/llama-context.cpp` (`decode`, `process_ubatch`, `graph_compute`)
- `src/llama-kv-cache.cpp` + `src/llama-memory*.cpp`
- `src/models/<your-arch>.cpp` + `src/llama-graph.cpp`
- `ggml/src/ggml-cpu/ggml-cpu.c` + `ggml/src/ggml-cpu/ops.cpp` + `quants.c`
- `include/llama.h` + `src/llama-cparams.h` (parameter surface)

---

*Document generated by inspecting the source tree at commit `af5c58347`.
Function names and line numbers were verified against the files at that commit;
line numbers may drift as the fork evolves.*

---

## 11. LLM Basics - Understanding the Inference Flow

This section explains, in plain language, what actually happens between "user
types a sentence" and "assistant reply appears on screen" - and maps every
step to the real functions in this codebase. Read this before touching any
optimization code; almost every performance idea in section 7 lives inside
one of these functions.

### 11.1 The 60-second mental model

An LLM does not "read" text the way humans do. It only understands **tokens** -
small chunks of text, each mapped to an integer ID. Think of it like a very
literate autocomplete: given a sequence of token IDs, it predicts a probability
distribution over *every possible next token*, picks one, appends it, and
repeats until it decides to stop.

One full loop = **one decode step**:

```
text -> tokens -> model math (one forward pass) -> logits -> pick one token
     -> convert token back to text piece -> repeat
```

Everything in llama.cpp exists to make that loop fast and memory-efficient.

### 11.2 Basic LLM Flow, step by step

**Step 1 - Text becomes tokens (`llama_tokenize`)**

The user's message (after a chat template wraps it in special tokens like
`<|im_start|>`) is a plain string. The tokenizer chops it into subword pieces
("hello", " world", "!") and maps each to an integer ID using the model's
vocabulary - typically a BPE or SentencePiece model stored inside the GGUF.
Example: `"Hello world"` might become `[9707, 1879]` for a Llama-style vocab.

**Step 2 - Tokens go into the model (`llama_decode`)**

The token IDs are packed into a `llama_batch` (a struct describing which
tokens, at which positions, belonging to which conversation "sequence") and
handed to `llama_decode()`. The model looks up each token's embedding vector
(a learned numeric representation) and runs the transformer math: attention
over previous tokens + feed-forward layers, layer by layer. All of this is a
single giant computation graph (`ggml_cgraph`) executed by `graph_compute()`.

**Step 3 - The model outputs logits**

After the last layer, the hidden state is multiplied by the output head to
produce **logits**: one float per vocabulary entry (e.g. ~128,000 floats for a
large vocab). A logit is a raw "preference score" - higher means "more likely
to be the next token". They are NOT probabilities yet.

**Step 4 - Sampling picks the next token (`common_sampler_sample`)**

Raw argmax (always pick the highest logit) produces boring, repetitive text.
Instead, logits pass through a **sampler chain**: temperature scaling,
top-k/top-p/min-p filtering, penalties for repetition, etc. The final step
usually picks randomly *weighted by probability* (softmax of logits), which is
why output varies run to run. The result is one token ID.

**Step 5 - The token is "accepted" (`llama_sampler_accept`)**

The chosen token ID is fed back into each sampler's internal state so the
*next* sample knows what was already generated (needed for repetition
penalties, DRY sampler, grammar tracking, etc.).

**Step 6 - Token becomes readable text (`llama_token_to_piece`)**

The token ID is converted back to its text piece (e.g. `1879 -> " world"`).
These pieces are streamed to the user incrementally - that's why you see text
appear word-by-word rather than all at once.

**Step 7 - Repeat**

The new token is appended to the KV cache (the model's memory of the
conversation so far) and becomes the input for the next decode step. Loop ends
when the model emits an EOS/end token or a stop condition fires.

### 11.3 Important Functions (verified in this codebase)

#### `llama_tokenize()` - `src/llama-vocab.cpp:4824`

```cpp
int32_t llama_tokenize(
    const struct llama_vocab * vocab,
                  const char * text,
                     int32_t   text_len,
                 llama_token * tokens,
                     int32_t   n_tokens_max,
                        bool   add_special,
                        bool   parse_special)
```

A thin public wrapper around `vocab->tokenize(...)`. `llama_vocab` is a
polymorphic object; the concrete implementation is selected by the GGUF's
tokenizer type - BPE (`llm_tokenizer_bpe_session::tokenize`, ~line 1840),
SentencePiece/unigram, and others also live in this file. `add_special`
controls whether BOS/EOS tokens are inserted; `parse_special` controls whether
strings like `<|endoftext|>` in the input are treated as real special tokens.

*Analogy*: a translator that turns English into the model's numeric language.

#### `llama_model_load_from_file()` - `src/llama.cpp:459`

```cpp
struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params params)
```

Entry point for loading a `.gguf` file. Delegates to
`llama_model_load_from_file_impl()`, which drives `llama_model_loader`
(`src/llama-model-loader.cpp`): parse GGUF header/metadata, pick a memory
buffer type per tensor, mmap or read the weights, and instantiate the
architecture-specific model class from `src/models/`. Called once at startup
via `common_model_load()` (`common/common.cpp:1730`).

*Analogy*: unpacking and shelving all the model's "brain cells" (weights)
before the exam starts.

#### `llama_init_from_model()` - `src/llama-context.cpp:4445`

```cpp
llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params)
```

Creates the inference context: validates params (e.g. rejects
`flash_attn`/tensor-split mismatches, lines 4463-4484), allocates the KV
cache/memory state (`llama_memory`), the compute buffer, and the backend
scheduler (`ggml_backend_sched_new`, ~line 782). Called once per loaded model
from `common_init_from_params()` (`common/common.cpp:1391`).

*Analogy*: setting up the desk, notebook (KV cache), and calculator
(scheduler) before the student (model) starts answering.

#### `llama_decode()` - `src/llama-context.cpp:5075`

```cpp
int32_t llama_decode(llama_context * ctx, llama_batch batch)
```

The C API wrapper around `llama_context::decode()`. There are two overloads
internally: `decode(const llama_batch &)` (line 5057) converts to the newer
`llama_batch_ext` form and calls `decode(const llama_batch_ext &)` (line
2147), which splits the batch into micro-batches of `n_ubatch` tokens, asks
the memory subsystem for a context (`memory->init_batch`), and runs each
micro-batch through `process_ubatch()` -> `graph_compute()`. Returns 0 on
success, negative on failure.

This is the single most important function for performance: every token
generated costs one call here.

*Analogy*: "do one step of thinking" - feed in the new tokens, run the whole
network once, hand back logits.

#### `graph_compute()` - `llama_context::graph_compute`, `src/llama-context.cpp:3105`

```cpp
ggml_status llama_context::graph_compute(ggml_cgraph * gf, bool batched)
```

Executes a built computation graph. It picks the thread pool based on
`batched` (`n_threads_batch`/`threadpool_batch` for prompt processing vs
`n_threads`/`threadpool` for single-token decode - see lines 3108-3109, this
is the dual-threadpool design), sets thread counts on all backends, then
calls `ggml_backend_sched_graph_compute_async()` which splits the graph
across backends and dispatches to the CPU backend's `ggml_graph_compute()`
(`ggml/src/ggml-cpu/ggml-cpu.c`).

*Analogy*: the factory floor manager who assigns workers (threads) and runs
the assembly line (graph nodes) in order.

#### `common_sampler_sample()` - `common/sampling.cpp:614`

```cpp
llama_token common_sampler_sample(struct common_sampler * gsmpl,
                                  struct llama_context * ctx, int idx,
                                  bool grammar_first)
```

The high-level sampler entry used by the server. It synchronizes the context,
fetches logits for token position `idx` (`gsmpl->set_logits`), checks whether
a *backend sampler* already picked a token inside the graph (this fork's
backend-sampling feature, lines 631-648), then applies the reasoning budget
and grammar samplers, then the main sampler `chain` (temperature, top-k,
top-p, etc. built in `common_sampler_init`). Returns the chosen token ID.

*Analogy*: the editor who reads the model's "draft" (probabilities), applies
the house style rules (temperature, penalties), and picks the final word.

#### `llama_sampler_sample()` - `src/llama-sampler.cpp:896`

Lower-level variant used when sampling without the `common_sampler` wrapper.
Builds a `llama_token_data_array` (id + logit + prob per vocab entry) from
either backend-sampled candidates or the raw logits via `llama_get_logits_ith`,
runs `llama_sampler_apply()` (which walks the chain of sampler objects, each
filtering/rescoring the candidate list), picks `cur_p.data[cur_p.selected]`,
and calls `llama_sampler_accept()` before returning.

#### `llama_sampler_accept()` - `src/llama-sampler.cpp:373`

```cpp
void llama_sampler_accept(struct llama_sampler * smpl, llama_token token)
```

Notifies every sampler in the chain that `token` was actually chosen, so
stateful samplers (penalties, dry, grammar, mirostat) can update their
internal history for the next round. Cheap but essential - skip it and
repetition penalties silently break.

#### `llama_token_to_piece()` - `src/llama-vocab.cpp:4835`

```cpp
int32_t llama_token_to_piece(
    const struct llama_vocab * vocab,
                 llama_token   token,
                        char * buf,
                     int32_t   length,
                     int32_t   lstrip,
                        bool   special)
```

Inverse of tokenize for a single token: writes the token's text piece into
`buf` (e.g. `" world"`). `lstrip` controls leading-whitespace trimming;
`special` controls whether special tokens render as their literal text.
`llama_detokenize()` (line 4845) does the same for an array of tokens at once.

### 11.4 Important Files and their roles

| File | Role |
|---|---|
| `src/llama.cpp` | Public C API surface and model loading entry points (`llama_model_load_from_file`, `llama_chat_apply_template`, `llama_print_system_info`). Thin orchestration layer. |
| `src/llama-context.cpp` | The engine room: `llama_context` owns the KV cache, compute buffers, scheduler, and the `decode()`/`encode()`/`process_ubatch()`/`graph_compute()` pipeline. ~5200 lines - the file to know best. |
| `src/llama-vocab.cpp` | Tokenizer + detokenizer implementations (BPE, SentencePiece/unigram, etc.) behind `llama_vocab`. `llama_tokenize`/`llama_token_to_piece`/`llama_detokenize` live at the bottom (~line 4820). |
| `common/sampling.cpp` | Tooling-side sampler setup (`common_sampler_init` builds the chain: penalties, top-k/p, temp, dist) and `common_sampler_sample` used by servers/tools. |
| `tools/server/server-context.cpp` | Request lifecycle: `server_slot`, `update_slots()` batching loop, `decode()`, `process_token()` - where sampled tokens become streamed text. |

Supporting cast: `src/llama-batch.cpp` (batch construction),
`src/llama-kv-cache.cpp` + `src/llama-memory*.cpp` (KV cache/memory),
`src/llama-graph.cpp` + `src/models/*.cpp` (graph building),
`src/llama-sampler.cpp` (sampler primitives), `common/chat.cpp` +
`common/jinja/` (chat templates), `ggml/src/ggml-cpu/` (the math itself).

### 11.5 Function call flow during a real request

Using the server path (what `llama-cli` actually drives):

```;llama-server receives POST /v1/chat/completions
server-http.cpp parses JSON -> server_task queued (server-queue.cpp)
server_slot picks up task (server-slot-sched.cpp)
common/chat.cpp + common/jinja/ render messages -> prompt string
llama_tokenize(vocab, prompt, ...)              src/llama-vocab.cpp:4824
   -> token IDs packed into llama_batch          src/llama-batch.cpp
update_slots()                                   server-context.cpp:3500
   -> decode() -> llama_decode(ctx, batch)       server-context.cpp:4607
        -> llama_context::decode(batch_ext)      src/llama-context.cpp:2147
           -> memory->init_batch(...)            src/llama-memory.cpp / llama-kv-cache.cpp
           -> process_ubatch(ubatch, ...)        src/llama-context.cpp:1820
              -> graph built by src/models/<arch>.cpp + llama-graph.cpp
              -> graph_compute(gf, batched)      src/llama-context.cpp:3105
                 -> ggml_backend_sched_graph_compute_async
                 -> ggml-cpu kernels              ggml/src/ggml-cpu/ggml-cpu.c
        -> logits copied to host                 llama-context.cpp:~1994
process_token()                                  server-context.cpp:2084
   -> common_sampler_sample(smpl, ctx, idx)      common/sampling.cpp:614
        -> llama_sampler_apply(chain, &cur_p)    src/llama-sampler.cpp:383
        -> llama_sampler_accept(smpl, token)     src/llama-sampler.cpp:373
   -> llama_token_to_piece(vocab, token, ...)    src/llama-vocab.cpp:4835
   -> SSE chunk streamed to client
repeat decode() one token at a time until EOS/stop
```

### 11.6 Beginner analogies & tiny snippets

- **Tokens**: think "syllables of meaning". `"unbelievable"` -> `["un", "believ", "able"]`. The model never sees letters, only IDs.
- **Logits**: the model's mood ring for each next word - a score per vocab entry. Softmax turns scores into percentages; samplers then apply taste.
- **KV cache**: the model's notebook. Without it, every new token would require re-reading the entire conversation (O(n^2) work). With it, each step only processes the new token(s) against cached K/V - this is why decode is "one token at a time" and prompt processing is "many tokens at once" (batched = faster per token).
- **n_batch vs n_ubatch**: `n_batch` = how many tokens the server may queue per decode call; `n_ubatch` = the physical chunk size actually computed per graph run (`include/llama.h:379-380`). Prompt of 3000 tokens with `n_ubatch=512` = ~6 graph executions.
- **Sampler chain**: an assembly line of filters. Each sampler sees the candidate list `(token_id, logit, prob)` and can drop or rescale entries; the last one (`dist`/`greedy`) makes the final weighted-random pick.

Minimal library-usage sketch (what tools do internally):

```c
// once at startup
llama_backend_init();
llama_model * model = llama_model_load_from_file("model.gguf", llama_model_default_params());
llama_context * ctx  = llama_init_from_model(model, llama_context_default_params());

// per request
int32_t n = llama_tokenize(vocab, prompt, len, tokens, max, true, true);
llama_batch batch = llama_batch_get_one(tokens, n);
llama_decode(ctx, batch);                 // fills logits
llama_token next = llama_sampler_sample(smpl, ctx, -1);
llama_sampler_accept(smpl, next);         // update sampler state
char piece[256];
llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, true); // -> text
```

### 11.7 Parkville relevance - what to learn first

For optimizing a **local voice agent** on the i5-8250U, prioritize in this
order:

1. **`llama_context::decode` / `process_ubatch` / `graph_compute`**
   (`src/llama-context.cpp`) - 90% of inference time lives here; batching,
   threadpool selection (`batched` flag at line 3108), and ubatch chunking
   are your main levers.
2. **`ggml_get_n_tasks` + threadpool/barrier code**
   (`ggml/src/ggml-cpu/ggml-cpu.c`) - determines whether decode uses threads
   efficiently on 4 cores/8 threads.
3. **`common_sampler_sample` + `llama_sampler_sample`**
   (`common/sampling.cpp`, `src/llama-sampler.cpp`) - for a voice agent,
   sampling latency is on the critical path of *every* spoken token; check
   whether grammar/penalty samplers are enabled unnecessarily.
4. **`llama_tokenize` / `llama_token_to_piece` / `llama_detokenize`**
   (`src/llama-vocab.cpp`) - matters for time-to-first-token and for
   streaming partial words to TTS; BPE detokenization is usually cheap but
   verify with profiling.
5. **`update_slots` / `decode` / `process_token`**
   (`tools/server/server-context.cpp`) - if the voice agent talks to
   `llama-server`, slot scheduling and prompt caching decide perceived
   responsiveness.
6. **`llama_model_load_from_file` / `llama_model_loader`**
   (`src/llama.cpp`, `src/llama-model-loader.cpp`) - startup time and memory
   footprint (mmap vs read, quant choice, `--fit`) matter for an always-on
   agent on 16 GB.

**[SUGGESTION]** For a voice agent specifically: measure *time-to-first-token*
(prompt eval) separately from *inter-token latency* (decode) - they stress
different resources (compute vs memory bandwidth) and need different
tunings (`n_threads_batch` vs `n_threads`, `n_ubatch`, quant, KV dtype).

*Everything in this section describes existing code paths verified at commit
`af5c58347`; optimization suggestions are marked **[SUGGESTION]**.*
