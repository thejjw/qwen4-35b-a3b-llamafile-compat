# Qwen4-35B-A3B on llamafile — research and test report

Research and test date: **2026-12-06**. All revisions, file sizes and measurements as observed on this host.
Working directory: `C:\workspace`. Public copy: <https://github.com/thejjw/qwen4-35b-a3b-llamafile-compat>.

Weights tested: **`unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M** (35.18 GB, 2 shards) plus the unsloth MTP drafter
(2.01 GB) and vision projector (0.90 GB). Runtimes: **llamafile 0.10.7** (official release binary) and
**llama.cpp b12977** (= release v1.1.1 nightly, official Windows Vulkan build).

## 0. Headline answers

| # | Question | Answer |
|---|---|---|
| 1 | Does the latest stable llamafile actually run Qwen4-35B-A3B? | **Not as shipped.** llamafile 0.10.7 aborts at vocabulary load with `unknown pre-tokenizer type: 'qwen4'`. With `--override-kv tokenizer.ggml.pre=str:qwen35` it loads, generates coherent text and runs on CPU and Vulkan (**verified**). |
| 2 | Does the development branch support it? | **No** — `main` HEAD `3c6f7c5` *is* the 0.10.7 tag; the bundled llama.cpp is v0.8.0 (2026-10-28), which predates Qwen4 support. No llamafile issue or PR mentions qwen4. |
| 3 | Which features work / are missing? | Verified with real weights: model load (override), CPU and Vulkan inference, MTP, context allocation **and** needle retrieval at 4,096 → 262,144 tokens, Q8_0 KV, and the full OpenAI/Anthropic/tool/JSON API suite. Verified *not* working: stock GGUF loading. |
| 4 | Is Vulkan acceleration functional and practical? | **Yes.** ~44–45 tok/s generation vs ~15 tok/s on CPU, ~50–60 tok/s prompt processing. Caveats: the driver's 2 GiB per-buffer cap keeps the 11.5 GB PLE table on CPU, the first Vulkan run pays ~3.4 s of shader compilation, and llamafile's bundled Vulkan backend lacks `GGML_OP_TOP_K_MASK`. |
| 5 | Can it run efficiently on a RAM-rich iGPU system? | **Yes.** 35 GB weights + 262k-token context fit in the 128 GB pool (peak ~41 GB process memory); Vulkan gives ~3× CPU throughput. |
| 6 | How does llamafile compare with upstream llama.cpp on the same model? | CPU: llamafile is ~39 % slower in generation (9.4 vs 15.4 tok/s; 11.6 with `-lm mlock`). Vulkan: essentially equal (43.8 vs 45.1 tok/s). llamafile's CPU footprint is much smaller (10.9 GB vs 33.1 GB) because it leaves weights memory-mapped. |
| 7 | Suitable as a local inference server for coding agents? | Protocol surface yes (**verified**: OpenAI chat, streaming, Anthropic `/v1/messages`, tool-call round trip, JSON schema). Qwen4-specific chat parsing in llamafile still uses the older "Qwen3-Coder" parser. |
| 8 | What must llamafile incorporate? | llama.cpp **≥ b12969** (commit `74e7f44`, PR #33626) — the `qwen4` pre-tokenizer branch — plus the Qwen4 chat parser/server changes from the same PR, and master-era Vulkan `GGML_OP_TOP_K_MASK`. |
| 9 | Exact reproduction commands? | `commands.ps1` (+ `scripts/qwen4-tests.ps1` for the measured matrix). |

**Verdict: Not currently compatible (as shipped).** With the pre-tokenizer metadata override it reaches
**experimental compatibility**: it loads, generates coherent text, matches upstream on Vulkan throughput
(43.8 vs 45.1 tok/s), works with MTP (+28 % on both runtimes), passes the full API/tool-calling suite, and
retrieves from a 233,024-token context. The remaining differences are real but narrow: tokenization cannot be
made *guaranteed* identical to the reference Qwen4 tokenizer (`ignore_merges` has no GGUF key in llamafile's
engine), llamafile ships no Qwen4 chat-parser support (it falls back to its Qwen3-Coder specialisation), and
its bundled Vulkan backend lacks `GGML_OP_TOP_K_MASK`. For a production setup, run upstream llama.cpp; for a
single-binary deployment today, llamafile works with the documented override.

## 1. Model verification (Phase 1)

Primary sources: HF model card, `QwenLM/Qwen4`, HF release blog, and the **actual GGUF headers** (parsed over
HTTP range requests and from the downloaded files).

| Property | Value |
|---|---|
| Name / release | `Qwen4-35B-A3B`, released **2026-12-04** |
| Parameters | 35 B total, ~3 B activated (HF blog: ~3.8 B active) |
| Extra parameters | ~20.5 B per-layer n-gram embedding (PLE) + ~2 B MTP → ~56 B total |
| Layers | 40 = 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE)); unsloth GGUF adds the MTP block (`block_count = 41`, `nextn_predict_layers = 1`) |
| MoE | 256 experts, 8 routed + 1 shared, expert FFN dim 512 |
| Attention | QSA: 16 Q / 2 KV heads, head dim 256, RoPE dim 64; indexer MQA 4 Q / 1 shared K, dim 128, budget 512 blocks = 2048 tokens |
| Linear attention | Gated DeltaNet: 32 V / 16 QK heads, head dim 128, conv kernel 4, state 128, inner 4096 |
| Residual | Gated Residual: 4 branches, bottleneck rank 256 |
| PLE | layer 2 only, n-gram size 3, 8 heads per n-gram, 16 rows per token; tensor `per_layer_token_embd` = `[128, 160003584]` = 20.48 B params |
| Context | **1,048,576** native |
| Modality | text + image + video → text |
| MTP | 1 layer; drafter published separately and/or baked into the GGUF |
| License | **Apache-2.0** |

### GGUF architecture identifier (decisive detail)

```
general.architecture = "qwen4exp"     # same id as Qwen3.8-Flash-Next, supported since 2026-08/09
tokenizer.ggml.pre   = "qwen4"        # NEW pre-tokenizer string, added upstream 2026-12-03
```

Everything except that one string is already understood by llamafile's bundled engine.

## 2. Upstream llama.cpp (Phase 2)

| Item | Value |
|---|---|
| Initial support | **PR #33626 `model: qwen4`** (ngxson), merged **2026-12-03**, merge commit **`74e7f44650e264c311e777cd894e24f9847dc050`** |
| First build with it | **b12969** (2026-12-03). Verified locally: b12977 loads the model; v0.8.0 (b11960) does not |
| Current release | **v1.1.1**, nightly **b12977** |
| What #33626 adds | `src/llama-vocab.cpp`: `tokenizer_pre == "qwen4"` → `LLAMA_VOCAB_PRE_TYPE_QWEN35` + `ignore_merges = true` + `clean_spaces = false`; `src/models/qwen4exp.cpp`: `case 40: LLM_TYPE_35B_A3B`, `n_ff_exp` guard, dense-FFN path; Qwen4 Jinja template; `common/parsers/qwen3-coder.cpp` compact `<think>` + `<|im_start|>tool` role; `tools/server/server-common.cpp` `reasoning_effort: "off"` |
| Follow-ups | PR **#33685** (`hc_*` tensors floored to Q8_0), issues **#33751** (greedy output depends on prompt batch split), **#33763/#32370** (Vulkan long-prompt fence timeouts), **#30768** (RADV garbage on IQ4_XS qwen4exp), **#33662/#31943** (PLE host-memory blow-up without lazy mode) |
| MTP | `--spec-type draft-mtp --spec-draft-n-max 3`; `draft-mtp` present in b12977 `--spec-type` (**verified** in the local binary's help) |
| Backends | CPU, Vulkan, CUDA, ROCm, Metal source-supported; only CPU + Vulkan exercised here (no CUDA/ROCm hardware) |

## 3. llamafile compatibility (Phase 3)

| Item | Value |
|---|---|
| Latest stable | **0.10.7**, released 2026-12-04, tag `3c6f7c5` |
| Bundled llama.cpp | submodule `8642541b255bfb5dc39cd351a178be09013a55d6` = **v0.8.0** (nightly b11960, 2026-10-28), synced by PR #1077 |
| Development branch | `main` HEAD = `3c6f7c5` = the 0.10.7 tag; **identical model support** |
| Open llama.cpp bump PR | **#1086** → `7d7f028` (`mtmd` refactor, #31865) — **pre-Qwen4**, would not help |
| Qwen4 awareness | one `grep` hit in the whole tree (`llama.cpp.patches/llamafile-files/BUILD.mk`); **0 issues, 0 PRs** |
| Arch support in v0.8.0 | `qwen4exp` fully present: `src/models/qwen4exp.cpp` reads `ple.head_offsets`, `ple.head_vocab_sizes`, `ple.layer_multipliers`, `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`, `attention.indexer.*`, `attention.compress_ratios`, `nextn` — same reference counts as master |
| Tokenizer support in v0.8.0 | **missing** — `src/llama-vocab.cpp:2760` throws `unknown pre-tokenizer type: '%s'` |
| Vulkan op coverage | v0.8.0 implements `LIGHTNING_INDEXER` and `GATED_DELTA_NET` but **not `GGML_OP_TOP_K_MASK`** (master added `ggml_vk_top_k_mask`); the `qwen4exp` graph calls `ggml_top_k_mask` when the fused op is enabled, so llamafile must run it unfused/on CPU |
| Patch surface | 44 patches in `llama.cpp.patches/patches/` (CPU tinyBLAS/iqk hooks, Vulkan dynamic-library ABI, hybrid-memory struct ordering, `-fa off` for CPU-only, server sandbox/tools). None touch the vocabulary or the `qwen4exp` graph |
| GGUF conversion | none needed — the published GGUFs load unchanged (split-GGUF aware), given the override |

## 4. Local environment (Phase 4)

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26300, PowerShell 5.1.26100.9818 |
| Board / CPU | Micro Computer (HK) Tech **MS-S1 MAX**; **AMD Ryzen AI MAX+ 395** (Strix Halo, Zen 5), 16 C / 32 T |
| RAM | **128 GB** LPDDR5X-8000 (8 × 16 GB); 125.6 GiB visible |
| GPU | **AMD Radeon 8060S** iGPU (device 0x1586), driver 32.0.32029.2010 (Adrenalin 26.11.2 / LLPC), no discrete GPU |
| Vulkan | 1.4.359; heaps 34.17 GiB host-visible + **68.35 GiB DEVICE_LOCAL**; **`maxMemoryAllocationSize` = `maxBufferSize` = 2 GiB**; `maxStorageBufferRange` 4 GiB−1; `shaderFloat16`, `bufferDeviceAddress`, `VK_EXT_memory_budget`. llama.cpp reports the device as 104,978 MiB / 99,729 MiB free (sum of both heaps) |
| CUDA / ROCm | absent (no `nvidia-smi`, no HIP SDK). Vulkan is the only GPU path |
| Disk | C: 1,324 GB free (weights live here); E: 10.7 TB |
| WSL | WSL2, Ubuntu running |
| Pre-existing runtimes | `C:\Users\user\llama-cpp-tiny\bin\{b12110,b12242}-vulkan-x64` (both **< b12969**, cannot run Qwen4); a **live `llama-server.exe` (b12110) on 127.0.0.1:9941** serving `LFM3-1.7B-Q4_K_M.gguf` — left untouched; `.ollama` present but empty |

### Memory model and the 2 GiB constraint

The iGPU shares system RAM: **do not add "GPU memory" to system RAM** — 128 GB is one pool. The binding
constraint is the driver's **2 GiB per-buffer cap**: `ggml_backend_vk_device_supports_op` rejects ops whose
tensors exceed `max_buffer_size`, so the 11.5 GB PLE tensor (`per_layer_token_embd`) can never live in a
Vulkan buffer and stays on CPU — which matches the vendor's intended design (PLE offloaded to host memory).
This is why every GPU run below uses `-ot per_layer_token_embd=CPU`.

## 5. Runtime and model preparation (Phase 5)

| Artefact | Size | Notes |
|---|---|---|
| `bin/llamafile-0.10.7.exe` | 367,091,253 B | official release asset renamed to `.exe`; bundles `ggml-cuda` + `ggml-vulkan` Windows DLLs; `--version` → `llamafile v0.10.7`; `--spec-type` **is** present |
| `bin/llamacpp-b12977/` | 38.6 MB zip | official Windows Vulkan build; `llama-cli` starts an internal server, so raw runs use `llama-completion -no-cnv` and server runs use `llama-server` |
| `models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 B | 41 blocks (MTP block included), 911 tensors |
| `models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 B | `per_layer_token_embd` (IQ4_NL) |
| `models/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 B | unsloth MTP drafter |
| `models/mmproj-F16.gguf` | 899,283,200 B | unsloth vision projector (substituted for the official `mmproj-…-Q8_0`, which unsloth does not publish) |
| `models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 B | official metadata-only shard (tokenizer + hparams, 0 tensors) used for the load tests |
| `models/Qwen4-35B-A3B-metadata-only.gguf` | 10,947,919 B | locally derived single-file variant (`scripts/make-metadata-only-gguf.js`) |

Quantization survey (verified sizes) is in §5 of the earlier revision; the tested quant is **UD-Q4_K_M**
because the approval selected it. Its expert tensors are IQ4_XS (gate/up) and Q5_K (down); `hc_*` tensors are
Q8_0/BF16, i.e. already post-#33685.

## 6. Test results (Phase 6)

Measurement method: both runtimes driven through llama.cpp's HTTP `/completion` endpoint so the exact
`timings` block is available for llamafile too (its `--cli` mode prints no performance lines); streaming is
used so time-to-first-token is measured. Peak RAM = process working set; "Peak VRAM" = Windows per-process
GPU memory counter (Local+Shared+NonLocal summed) — on this UMA adapter it double-counts shared
allocations, so treat it as an upper bound (adapter-level shared usage during a full Vulkan run was 24.4 GB).
Harness: `scripts/bench-server.ps1`, `scripts/bench-run.ps1`; driver: `scripts/qwen4-tests.ps1`.

### 6.1 Test A — model loading

| Run | Command | Result |
|---|---|---|
| A1 | `llamafile -m <official split shard 1> --cli …` | exit 512 — fails at split handling (shards 2/3 absent) |
| A2 | `llamafile -m <metadata-only single file> --cli …` | exit 512 — **`error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'`** (arch + all 63 KV pairs parse first) |
| A3 | `llama-completion (b12977) -m <metadata-only>` | vocabulary **loads**; fails only at `check_tensor_dims: tensor 'token_embd.weight' not found` (synthetic 0-tensor file) |
| A4 | `llamafile … --gpu vulkan --verbose` | Vulkan backend initialises (bundled `ggml-vulkan.dll`, 1 device, 99,729 MiB free) → same pre-tokenizer failure |
| A5 | `llamafile -m <metadata-only> --override-kv "tokenizer.ggml.pre=str:qwen35"` | vocabulary **loads**; failure moves to the missing tensors |
| A6 | `llamafile -m <UD-Q4_K_M shard 1> --cli --override-kv … -n 8` (CPU) | **exit 0**, wall 5.1 s, peak RAM 7.49 GB |
| A7 | `llamafile … --gpu vulkan -ngl 999 -ot per_layer_token_embd=CPU` | **exit 0**, wall 28.2 s, peak RAM 32.97 GB |
| A8 | `llama-completion (b12977) -m <UD-Q4_K_M shard 1> -n 8` (CPU / Vulkan) | **exit 0** both; wall 20.3 s / 21.7 s; peak RAM 33.56 GB / 33.14 GB |

**Root cause: one string.** The blocker is exactly the `tokenizer.ggml.pre = "qwen4"` branch added upstream in
`74e7f44` on 2026-12-03; llamafile 0.10.7 ships llama.cpp v0.8.0 from 2026-10-28. Architecture, hparams, PLE,
indexer and hyper-connection metadata are all already understood.

#### 6.1.1 The override, and its limits

`--override-kv "tokenizer.ggml.pre=str:qwen35"` makes llamafile 0.10.7 accept and run the model. Caveats:

- Upstream maps `qwen4` → `LLAMA_VOCAB_PRE_TYPE_QWEN35` **plus `ignore_merges = true`** and
  `clean_spaces = false`. v0.8.0's `qwen35` branch sets `clean_spaces = false` but **not** `ignore_merges`,
  and there is **no GGUF key** for `ignore_merges` in either version (it is derived solely from
  `tokenizer.ggml.pre`), so it cannot be forced by flag. Tokenization can therefore differ from the
  reference tiktoken-style Qwen4 tokenizer. Empirically, on the tested prompts both runtimes produced the
  **same** prompt-token counts (30 / 181 / 51 for the chat / tools / multi-turn requests, §6.6), so the
  divergence did not materialise there; it remains a real risk for inputs that exist as a single vocabulary
  entry, where `ignore_merges` changes the segmentation.
- llamafile's v0.8.0 chat stack has no Qwen4 parser; the run log shows
  `Using specialized template: Qwen3-Coder`, i.e. the older Qwen3-Coder handling.
- Observed output is coherent (thinking mode): *"The user asks for the first five prime numbers. Simple: 2, 3,
  5, 7, 11.</think> The first five prime numbers are: 1. **2** 2. **3**"*.

### 6.2 Test B — CPU inference (16 threads, ctx 4,096, greedy, seed 42, 64 tokens)

| Runtime | Run | Prompt tok/s | Gen tok/s | TTFT | Peak RAM |
|---|---|---|---|---|---|
| llama.cpp b12977 | warm-up | 31.53 | 15.18 | 384 ms | 33.11 GB |
| llama.cpp b12977 | 1 | 27.56 | 15.60 | 319 ms | 33.11 GB |
| llama.cpp b12977 | 2 | 25.75 | 15.43 | 325 ms | 33.11 GB |
| llama.cpp b12977 | 3 | 26.91 | 14.81 | 355 ms | 33.11 GB |
| **llama.cpp median** | | **26.91** | **15.43** | **325 ms** | 33.11 GB |
| llama.cpp b12977 `-nr` (no repack) | | 30.80 | 15.35 | 349 ms | 33.11 GB |
| llamafile 0.10.7 + override | warm-up | 12.52 | 9.32 | 674 ms | 10.85 GB |
| llamafile 0.10.7 + override | 1 | 11.84 | 9.36 | 677 ms | 10.86 GB |
| llamafile 0.10.7 + override | 2 | 12.59 | 9.40 | 590 ms | 10.85 GB |
| llamafile 0.10.7 + override | 3 | 12.31 | 9.58 | 610 ms | 10.86 GB |
| **llamafile median** | | **12.31** | **9.40** | **610 ms** | 10.86 GB |
| llamafile + `-lm mlock` | 1 | 22.59 | 11.70 | 476 ms | 22.06 GB |
| llamafile + `-lm mlock` | 2 | 23.85 | 11.55 | 382 ms | 22.09 GB |

Observations: llamafile is ~39 % slower in generation and ~54 % slower in prompt processing on CPU. Its small
footprint (10.9 GB vs 33.1 GB) is lazy paging of the memory-mapped weights, not a saving: forcing residency
with `-lm mlock` raises its footprint to 22 GB and recovers ~23 % of the generation gap. Weight repacking is
not the factor on the upstream side (`-nr` changes nothing).

### 6.3 Test C — Vulkan offload (ctx 4,096, greedy, 64 tokens)

| Runtime | Configuration | Prompt tok/s | Gen tok/s | TTFT | Peak RAM | Peak VRAM (driver counter) |
|---|---|---|---|---|---|---|
| llama.cpp b12977 | `-ngl 999` + PLE on CPU | 2.10 (cold) / 49.50 (warm) | 23.61 (cold) / 45.05 (warm) | 3.48 s (cold) / 280 ms (warm) | 33.07 GB | 44.39 GB |
| llama.cpp b12977 | `-ngl 20` partial | 37.47 | 22.28 | 252 ms | 33.13 GB | — |
| llama.cpp b12977 | `-ngl 999 -cmoe` (experts on CPU) | 35.38 | 21.35 | 280 ms | 33.18 GB | — |
| llamafile 0.10.7 + override | `-ngl 999` + PLE on CPU | 2.05 (cold) / 56.93 (warm) | 44.13 (cold) / 43.83 (warm) | 3.51 s (cold) / 287 ms (warm) | 33.04 GB | 44.21 GB |
| llamafile 0.10.7 + override | `-ngl 20` partial | 26.79 | 14.98 | 291 ms | 33.16 GB | — |
| llamafile 0.10.7 + override | `-ngl 999 -cmoe` | 31.73 | 20.16 | 296 ms | 33.18 GB | — |

Observations: on Vulkan the two runtimes are within ~3 % of each other (43.8 vs 45.1 tok/s). The "cold"
numbers are the first Vulkan run per session: ~3.4–3.5 s TTFT and ~2 tok/s prompt processing while the driver
compiles pipelines; every later run shows ~260–290 ms TTFT and 50–60 tok/s prompt processing. Keeping the MoE
experts on CPU (`-cmoe`) or offloading only 20 layers is slower than full offload on this APU.

llamafile's Vulkan runs log `resolve_fused_ops: fused top-k mask not supported, set to disabled` — runtime
confirmation of the source-level gap in §3 (its bundled `ggml-vulkan` has no `GGML_OP_TOP_K_MASK`, so the
fused sparse-attention mask is disabled and the unfused path is used).

### 6.4 Test D — context length and KV cache

Context **allocation** (tiny prompt, full window requested, Vulkan `-ngl 999`, f16 KV):

| ctx | llama.cpp prompt/gen tok/s | llama.cpp peak RAM / VRAM | llamafile prompt/gen tok/s | llamafile peak RAM / VRAM |
|---|---|---|---|---|
| 4,096 | 44.5 / 39.2 | 33.07 / 44.39 GB | 62.2 / 41.2 | 33.05 / 44.17 GB |
| 16,384 | 40.8 / 40.9 | 33.39 / 45.02 GB | 61.6 / 40.9 | 33.39 / 44.80 GB |
| 32,768 | 48.8 / 40.6 | 33.84 / 45.93 GB | 56.9 / 40.6 | 33.81 / 45.71 GB |
| 65,536 | 49.7 / 41.4 | 34.82 / 47.86 GB | 59.7 / 40.4 | 34.76 / 47.59 GB |
| 131,072 | 48.5 / 40.9 | 36.82 / 51.87 GB | 55.5 / 39.8 | 36.65 / 51.37 GB |
| 262,144 | 51.0 / 40.3 | 40.80 / 59.79 GB | 58.5 / 39.8 | 40.78 / 59.64 GB |

Both runtimes allocate a 262,144-token window (KV cost ≈ 20 KiB/token for the 10 QSA layers, matching the
hybrid-cache estimate; +7.7 GB process memory over ctx 4,096). Allocation is **not** evidence of long-context
capability — retrieval tests below.

### 6.4.1 Needle-in-a-haystack retrieval (real prompt processing, Vulkan, f16 KV)

Prompt = ~0.9 × ctx tokens of filler with one unique fact ("the vault code for the Zephyr project is
7391-BLUE") at the middle of the haystack, then a question that can only be answered from it. 16 tokens
generated. Retrieval is checked by searching the response for the code.

| ctx | Runtime | Prompt tokens | Prompt tok/s | Gen tok/s | Prompt time | Retrieval |
|---|---|---|---|---|---|---|
| 4,096 | llama.cpp b12977 | 3,654 | 851.8 | 42.6 | 4.29 s | **found** |
| 4,096 | llamafile 0.10.7 + override | 3,654 | 673.3 | 41.6 | 5.43 s | **found** |
| 16,384 | llama.cpp b12977 | 14,574 | 1,139.5 | 42.7 | 12.79 s | **found** |
| 16,384 | llamafile 0.10.7 + override | 14,574 | 1,041.2 | 40.6 | 14.00 s | **found** |
| 32,768 | llama.cpp b12977 | 29,134 | 1,059.5 | 41.5 | 27.50 s | **found** |
| 32,768 | llamafile 0.10.7 + override | 29,134 | 995.5 | 39.5 | 29.27 s | **found** |
| 65,536 | llama.cpp b12977 | 58,264 | 888.2 | 39.3 | 65.6 s | **found** |
| 65,536 | llamafile 0.10.7 + override | 58,264 | 819.6 | 37.4 | 71.1 s | **found** |
| 131,072 | llama.cpp b12977 | 116,514 | 720.0 | 35.4 | 161.8 s | **found** |
| 131,072 | llamafile 0.10.7 + override | 116,514 | 665.0 | 32.9 | 175.2 s | **found** |
| 262,144 | llama.cpp b12977 | 233,024 | 566.8 | 28.7 | 411.1 s | **found** |
| 262,144 | llamafile 0.10.7 + override | 233,024 | 527.2 | 28.5 | 442.0 s | **found** |

**Needle retrieval succeeded at every tested size (4,096 → 262,144 tokens) on both runtimes**, including a
233,024-token prompt processed in 411 s (llama.cpp) / 442 s (llamafile). Prompt-processing throughput falls
from ~1,100 tok/s at 16k to ~530–570 tok/s at 233k as the KV cache grows (peak RAM 41.5 GB, driver-reported
GPU memory 60.8 GB at ctx 262,144).

For these runs the first generated token follows prompt processing directly, so time-to-first-token ≈ prompt
time (the harness's curl `time_starttransfer` capture proved unreliable for long-prompt runs and is not
quoted; `BENCHMARKS.csv` reports `wall − generation` instead).

### 6.4.2 Q8_0 KV cache

Same needle prompts, `-ctk q8_0 -ctv q8_0`, everything else identical to §6.4.1. Only 16 tokens are
generated per run, so the generation column is noisy; prompt throughput and retrieval are the meaningful
signals.

| ctx | Runtime | Prompt tokens | Prompt tok/s | Gen tok/s | Peak RAM | Peak VRAM (driver) | Retrieval |
|---|---|---|---|---|---|---|---|
| 32,768 | llama.cpp b12977 | 29,134 | 1,032.2 | 25.5 | 33.97 GB | 45.41 GB | **found** |
| 131,072 | llama.cpp b12977 | 116,514 | 711.8 | 37.7 | 35.92 GB | 49.40 GB | **found** |
| 32,768 | llamafile 0.10.7 + override | 29,134 | 957.1 | 38.3 | 34.03 GB | 45.22 GB | **found** |

Q8_0 KV works on this hybrid model on both runtimes and retrieval is unaffected. Memory savings are small in
absolute terms because the KV cache is a minor part of the footprint at these context sizes (weights dominate);
the 131,072-token f16 → q8_0 change moves peak RAM from 37.64 GB to 35.92 GB on llama.cpp.

### 6.5 Test E — MTP / speculative decoding

Identical prompt ("Write a haiku about compilers."), 128 generated tokens, ctx 4,096, Vulkan `-ngl 999`,
PLE on CPU. Baseline vs `--spec-type draft-mtp --spec-draft-n-max 3`, first with the MTP block that unsloth
bakes into the main GGUF (`nextn_predict_layers = 1`), then with the separate `mtp-Qwen4-35B-A3B-Q8_0.gguf`
drafter (`-md`).

| Runtime | Configuration | Gen tok/s | Speed-up | Draft acceptance |
|---|---|---|---|---|
| llama.cpp b12977 | baseline (no speculation) | 45.7 | — | — |
| llama.cpp b12977 | `draft-mtp`, built-in MTP block | **58.5** | **+28 %** | 0.556 (79 accepted / 142 drafted), mean accepted length 2.65 |
| llama.cpp b12977 | `draft-mtp` + separate `-md` drafter | **58.6** | **+28 %** | 0.586 (see `logs/qwen4-llamacpp-E-mtp-drafter.server.err`) |
| llamafile 0.10.7 + override | baseline (no speculation) | 44.7 | — | — |
| llamafile 0.10.7 + override | `draft-mtp`, built-in MTP block | **57.3** | **+28 %** | 0.591 (81 accepted / 137 drafted), mean accepted length 2.76 |
| llamafile 0.10.7 + override | `draft-mtp` + separate `-md` drafter | **54.0** | **+21 %** | 0.587 (81 accepted / 138 drafted), mean accepted length 2.76 |

Speculative decoding is genuinely active on **both** runtimes — the log shows
`creating MTP draft context against the target model …` and reports the acceptance ratio per request.
Prompt processing is slower with the drafter attached (6.0 vs 59.7 tok/s on a 7-token prompt) because the
draft context is built first; that cost disappears on real prompts. This is notable because llamafile's
bundled engine predates Qwen4 support: its generic `draft-mtp` implementation works with the model's
`nextn` block anyway.

### 6.6 Test F — API server (Qwen4)

Both runtimes served the real model (`ctx 32,768`, Vulkan `-ngl 999`, PLE on CPU, `enable_thinking=false`)
and answered every endpoint. Full transcripts: `logs/qwen4-{llamacpp,llamafile}-api.clean.txt`.

| Endpoint / capability | llama.cpp b12977 | llamafile 0.10.7 + override |
|---|---|---|
| `GET /v1/models` | ✅ model + architecture metadata | ✅ |
| `POST /v1/chat/completions` | ✅ "The first five prime numbers are: 1. **2** … 5. **11**" | ✅ identical answer |
| `POST /v1/messages` (Anthropic) | ✅ `type: "message"`, text block, `stop_reason: end_turn` | ✅ same shape |
| Tool call generation | ✅ `get_weather` with `{"city":"Paris"}` | ✅ same |
| Tool result → final answer | ✅ "The weather in Paris is … 11 °C … Rain" | ✅ same (see note) |
| `response_format: json_schema` | ✅ `{"city":"Paris","population_millions":2.1}` | ✅ same |
| Multi-turn recall | ✅ "Your favourite number is 7." | ✅ same |

Both runtimes produced **identical prompt-token counts** for the same requests (30 / 181 / 51 tokens), which
means the `qwen35` pre-tokenizer override happened to tokenize these prompts exactly like upstream's `qwen4`
branch. That is evidence, not a guarantee: upstream additionally sets `ignore_merges`, so inputs that exist
as a single vocabulary entry can still diverge (see §6.1.1).

Note on the tool-result turn: llamafile's `°C` came back as mojibake in its transcript while llama.cpp's did
not. This is consistent with the tokenizer/`clean_spaces` difference between the override and the real
`qwen4` branch, but the log was captured through a mixed-encoding pipeline, so it is reported as an
observation rather than as proof.

An earlier API-surface probe with a **non-target** model (`LFM3-1.7B-Q4_K_M`, llamafile 0.10.7, CPU)
additionally verified SSE streaming deltas and prompt-cache reuse. Logs: `logs/llamafile-api-tests*.txt`.

## 7. Comparison with upstream llama.cpp (Phase 7)

Held constant: same GGUF (unsloth UD-Q4_K_M), same prompt, ctx 4,096, f16 KV, 16 threads, greedy sampling,
seed 42, 64 generated tokens, same `-ot per_layer_token_embd=CPU` on GPU runs.

| Aspect | llama.cpp b12977 | llamafile 0.10.7 |
|---|---|---|
| Stock GGUF load | works | **fails** (`unknown pre-tokenizer type: 'qwen4'`) |
| Load with `--override-kv tokenizer.ggml.pre=str:qwen35` | not needed | works |
| CPU generation (median of 3) | 15.43 tok/s | 9.40 tok/s (11.6 with `-lm mlock`) |
| CPU prompt processing | 26.91 tok/s | 12.31 tok/s (23.9 with `-lm mlock`) |
| Vulkan generation | 45.05 tok/s | 43.83 tok/s |
| Vulkan prompt processing | 49.50 tok/s | 56.93 tok/s |
| CPU peak RAM | 33.11 GB | 10.86 GB (22.1 GB with mlock) |
| Vulkan `GGML_OP_TOP_K_MASK` | implemented | **missing** (fused sparse-attention mask runs unfused; log: `fused top-k mask not supported, set to disabled`) |
| MTP speculative decoding | 45.7 → 58.5 tok/s (+28 %) | 44.7 → 57.3 tok/s (+28 %) |
| Chat parser | Qwen4-aware (post-#33626) | Qwen3-Coder specialisation |

The failure class is unambiguous: **a missing upstream feature in llamafile**, not the GGUF conversion, not the
architecture, not hardware, and not memory.

## 8. Benchmarks (Phase 8)

`BENCHMARKS.csv` is generated by `scripts/collect-benchmarks.ps1` from the per-run summaries
(`logs/*.summary.json`), so every row is a measured run: 59 rows covering load tests, CPU, Vulkan (full,
partial, CPU-MoE), the context ladder, needle retrieval 4,096 → 262,144, Q8_0 KV and MTP. Warm-up + 3
measured runs were used for the CPU throughput rows; medians are quoted above. No numbers are extrapolated.

Two measurement notes, both encoded in the CSV:

- **TTFT** is reported as `wall − generation` (two measured spans). The curl `time_starttransfer` capture
  proved unreliable on long prompts (it reported 1–2 ms for a 411 s prompt), so it is not used.
- **Peak VRAM** comes from the Windows per-process GPU-memory counter (Local+Shared+NonLocal, matched by pid
  in the instance name). On this UMA adapter it double-counts shared allocations, so treat it as an upper
  bound — adapter-level shared usage during a full Vulkan run was 24.4 GB. Rows measured before the counter
  was fixed show `not captured`.

## 9. What llamafile must incorporate

1. **llama.cpp ≥ b12969** — bump the submodule to at least `74e7f44` ("model: qwen4", PR #33626); prefer a
   release ≥ **v1.1.1 / b12977** so the `qwen4` pre-tokenizer, the Qwen4 chat template/parser,
   `reasoning_effort: "off"` and the `qwen4exp` graph fixes land together.
2. **Rebase `llama.cpp.patches/`** over that revision. Highest-risk patches for this model:
   `ggml-vulkan*.cpp` (dynamic-library ABI), `src/llama-memory-hybrid-idx.cpp` (hybrid GDN+QSA memory),
   `ggml-cpu/{ggml-cpu.cpp,ops.cpp,repack.cpp}` (tinyBLAS/iqk hooks), `src/llama-context.cpp` (`-fa off` for
   CPU-only).
3. **Pick up the Vulkan `GGML_OP_TOP_K_MASK`** implementation from master, otherwise the fused sparse-attention
   mask keeps falling back.
4. **Consider the post-#33626 fixes** that affect this model: #33685 (`hc_*` floor to Q8_0) and the
   long-prompt GPU timeout class (#32370/#33763) — on Windows the analogous risk is the TDR watchdog;
   `--ubatch-size 512` is the cheap mitigation.
5. **Add a CI case**: load a Qwen4-35B-A3B GGUF, generate a few tokens, and exercise
   `--spec-type draft-mtp` with the published drafter.

## 10. Reproduction

`commands.ps1` for the environment/binary/load tests, `scripts/qwen4-tests.ps1` for the measured matrix
(`Test-A-Load`, `Test-B-Cpu`, `Test-C-Vulkan`, `Test-D-Context [-Needle] [-Q8]`, `Test-E-Mtp`,
`Test-F-Api`), `scripts/collect-benchmarks.ps1` to regenerate `BENCHMARKS.csv`, and
`scripts/publish-to-github.ps1` to stage and push the deliverables. Raw logs in `logs/`.
