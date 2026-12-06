# Compatibility matrix — Qwen4-35B-A3B

Research/test date: 2026-12-06. Weights: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M (35.18 GB) + MTP drafter.
Host: Windows 11, Ryzen AI MAX+ 395, 128 GB RAM, Radeon 8060S iGPU (Vulkan 1.4.359, no CUDA/ROCm).

Legend: **verified** = executed here, log in `logs/`; **source-supported** = code/metadata evidence only;
**unsupported** = code shows it cannot work; **unknown** = no evidence; **pending** = run queued in this session.

| Capability | Upstream llama.cpp (b12977 / v1.1.1) | llamafile stable 0.10.7 | llamafile development (`main` = 0.10.7) |
|---|---|---|---|
| GGUF loading (as published) | **verified** — loads and runs | **unsupported** — `error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'` (bundled llama.cpp v0.8.0 / b11960) | **unsupported** — `main` HEAD `3c6f7c5` *is* the 0.10.7 tag; submodule pinned at `8642541` |
| GGUF loading with `--override-kv tokenizer.ggml.pre=str:qwen35` | n/a | **verified** — loads and generates coherent text. Tokenizer parity **not achievable**: v0.8.0 cannot set `ignore_merges` and there is no GGUF key for it | same as stable |
| CPU inference | **verified** — 15.43 tok/s gen (median of 3), 26.91 tok/s prompt, TTFT 325 ms, 33.11 GB peak RAM | **verified** (with override) — 9.40 tok/s gen, 12.31 tok/s prompt, TTFT 610 ms, 10.86 GB peak RAM (11.6 tok/s / 22.1 GB with `-lm mlock`) | same as stable |
| Vulkan inference | **verified** — 45.05 tok/s gen, 49.50 tok/s prompt, TTFT 280 ms (warm), 44.39 GB driver-reported GPU memory | **verified** (with override) — 43.83 tok/s gen, 56.93 tok/s prompt, TTFT 287 ms (warm), 44.21 GB. First run per session pays ~3.5 s TTFT for pipeline compilation | same as stable |
| CUDA inference | source-supported; no NVIDIA hardware here | **unknown / n/a** — bundles `ggml-cuda` (needs CC ≥ 7.5); IQ-quant kernels are stripped from the bundled CUDA lib, so IQ4_XS expert tensors would stay on CPU | same as stable |
| ROCm inference | source-supported; no HIP SDK here | **unknown / n/a** — ROCm DLL not bundled; prebuilt targets exclude `gfx1151` (Strix Halo) | same as stable |
| Quantized KV cache | **verified** — `-ctk q8_0 -ctv q8_0` at 32,768 and 131,072 tokens; needle retrieved; 131,072: pp 711.8 tok/s, peak RAM 35.92 GB (vs 37.64 GB at f16) | **verified** — same flags at 32,768 (pp 957.1) and 131,072 (pp 659.6); needle retrieved | same as stable |
| Long-context inference | **verified** — allocation and needle retrieval at 4,096 / 16,384 / 32,768 / 65,536 / 131,072 / 262,144 (233,024-token prompt at 566.8 tok/s, needle found, peak RAM 41.5 GB) | **verified** — same ladder, needle found at every size (233,024-token prompt at 527.2 tok/s, peak RAM 41.6 GB) | same as stable |
| MTP / speculative decoding | **verified** — `--spec-type draft-mtp --spec-draft-n-max 3`: 45.7 → 58.5 tok/s (**+28 %**), draft acceptance 0.556 (79/142), mean accepted length 2.65; separate `-md` drafter gives 58.6 tok/s | **verified** — same flags: 44.7 → 57.3 tok/s (**+28 %**), acceptance 0.591 (81/137); with `-md` drafter 54.0 tok/s (+21 %). Its bundled engine predates Qwen4 but the generic `draft-mtp` path works with the model's `nextn` block | same as stable |
| OpenAI-compatible API | **verified** — `/v1/models` + `/v1/chat/completions` on the real model (coherent answer, SSE streaming used for every benchmark run) | **verified with Qwen4** — `/v1/models`, `/v1/chat/completions` (coherent), `response_format` `json_schema` (`{"city":"Paris","population_millions":2.1}`), multi-turn recall; SSE streaming exercised on every benchmark run | same as stable |
| Anthropic-compatible API | **verified** — `POST /v1/messages` returns `type:"message"` with text blocks and `stop_reason:"end_turn"` | **verified with Qwen4** — same shape (`type:"message"`, text block, `usage.input_tokens`/`output_tokens`) | same as stable |
| Tool calling | **verified** — tool definition → `tool_calls` `get_weather {"city":"Paris"}` → `role:"tool"` result → coherent final answer | **verified with Qwen4** — identical round trip. Parser caveat: llamafile's v0.8.0 stack has no Qwen4 additions (log shows `Using specialized template: Qwen3-Coder`), so unusual tool-call formatting may parse differently than upstream | same as stable |

## Blocking defect (single root cause)

| | |
|---|---|
| Missing upstream change | llama.cpp commit `74e7f44650e264c311e777cd894e24f9847dc050` — "model: qwen4" (PR #33626, merged 2026-12-03) |
| What it adds that this model needs | `src/llama-vocab.cpp`: `tokenizer_pre == "qwen4"` → `LLAMA_VOCAB_PRE_TYPE_QWEN35` + `ignore_merges = true` + `clean_spaces = false` |
| Where llamafile is | `llama.cpp` submodule `8642541` = v0.8.0 (nightly b11960, 2026-10-28); `src/llama-vocab.cpp:2760` throws `unknown pre-tokenizer type: '%s'` |
| Minimum fix | bump the submodule to ≥ b12969 (prefer v1.1.1 / b12977) and rebase `llama.cpp.patches/` |
| Open llamafile work that would NOT fix it | PR #1086 bumps to `7d7f028` (`mtmd` refactor, #31865) — pre-Qwen4. No llamafile issue or PR mentions qwen4 |
| Workaround (verified) | `--override-kv "tokenizer.ggml.pre=str:qwen35"` — loads and runs, but `ignore_merges` cannot be set, so tokenization differs from the reference tokenizer |

## Non-blocking gaps (surface after the bump, or already visible)

| Gap | Evidence |
|---|---|
| Vulkan backend lacks `GGML_OP_TOP_K_MASK` in llamafile's bundled engine | v0.8.0 `ggml-vulkan.cpp`: 0 references; master added `ggml_vk_top_k_mask` (dispatch + `supports_op`). `qwen4exp` calls `ggml_top_k_mask` when `cparams.fused_top_k_mask` is on. **Confirmed at runtime**: every llamafile Vulkan run logs `resolve_fused_ops: fused top-k mask not supported, set to disabled`. `LIGHTNING_INDEXER` and `GATED_DELTA_NET` **are** implemented in v0.8.0 |
| Qwen4 chat-parser behaviour (compact `<think>…</think>`, `<|im_start|>tool` role, `reasoning_effort: "off"`) | added by #33626 in `common/parsers/qwen3-coder.cpp` and `tools/server/server-common.cpp`; absent in v0.8.0 (observed: `Using specialized template: Qwen3-Coder`) |
| 2 GiB per-buffer Vulkan limit on this driver | `vulkaninfo`: `maxMemoryAllocationSize` = `maxBufferSize` = 0x80000000; `ggml_backend_vk_device_supports_op` rejects ops on larger tensors, so the 11.5 GB PLE table always runs on CPU (`-ot per_layer_token_embd=CPU` used in every GPU run) |
| First-run Vulkan pipeline compilation | measured: ~3.4–3.5 s TTFT and ~2 tok/s prompt processing on the first GPU run of a session, ~260–290 ms / 50–60 tok/s afterwards |
| `hc_*` hyper-connection tensors quantized too aggressively in early conversions → Vulkan garbage | PR #33685; the official Q4_K_M and the tested unsloth UD-Q4_K_M already store `hc_*` at Q8_0/BF16 |
| Long-prompt GPU watchdog/fence timeouts | issues #33763 (dup of #32370); mitigations `--ubatch-size 512`, `GGML_VK_SERIALIZE_SUBMISSIONS=1`; Windows TDR is the analogous risk |
| PLE table host-memory blow-up without lazy loading | issues #33662 / #31943 (`--lazy-mode on` recommended) |
| Greedy output depends on prompt batch split | issue #33751 (open) |
