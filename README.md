# Qwen4-35B-A3B on llamafile

Does the current llamafile run Qwen4-35B-A3B? **Not as shipped. It does with one flag, at near-parity with
upstream — details, measurements and raw logs below.**

Tested 2026-12-06 on Windows 11, Ryzen AI MAX+ 395 (Radeon 8060S iGPU, Vulkan 1.4.359, 128 GB shared RAM),
with the real weights (`unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M, 35.18 GB) against two runtimes:

| Runtime | Version | Loads the model? |
|---|---|---|
| llamafile | 0.10.7 (bundled llama.cpp **v0.8.0**, b11960, 2026-10-28) | ❌ `unknown pre-tokenizer type: 'qwen4'` |
| llamafile + override | same binary + `--override-kv tokenizer.ggml.pre=str:qwen35` | ✅ loads and runs |
| llama.cpp | b12977 (v1.1.1) | ✅ native |

## Why it breaks

The published GGUFs declare `general.architecture = "qwen4exp"` (supported since Qwen3.8-Flash-Next, i.e.
already in v0.8.0) and `tokenizer.ggml.pre = "qwen4"`. That pre-tokenizer string was added upstream on
2026-12-03 in commit [`74e7f44`](https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050)
(PR [#33626](https://github.com/ggml-org/llama.cpp/pull/33626)), first shipped in build **b12969**. llamafile
0.10.7 predates it and throws during vocabulary load.

llamafile's `main` branch is the 0.10.7 tag, so there is no development-branch escape hatch; the open submodule
bump (PR #1086) targets a pre-Qwen4 commit. A real fix means bumping to **≥ b12969** (preferably ≥ v1.1.1 /
b12977) and rebasing the 44 patches in `llama.cpp.patches/`.

## How to run it today

```sh
# llamafile: one metadata override, no file modification
llamafile-0.10.7.exe -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --server --gpu vulkan -ngl 999 -ot per_layer_token_embd=CPU \
  --override-kv "tokenizer.ggml.pre=str:qwen35" -c 32768

# upstream llama.cpp: nothing special
llama-server.exe -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 999 -ot per_layer_token_embd=CPU -c 32768
```

`-ot per_layer_token_embd=CPU` is mandatory on this hardware: the Windows AMD driver caps a single Vulkan
buffer at 2 GiB and the PLE table is 11.5 GB. The fused sparse-attention mask also falls back (`fused top-k
mask not supported, set to disabled`) because llamafile's bundled Vulkan backend lacks `GGML_OP_TOP_K_MASK`.

## What was measured

| | llama.cpp b12977 | llamafile 0.10.7 + override |
|---|---|---|
| CPU generation / prompt (tok/s) | 15.4 / 26.9 | 9.4 / 12.3 (11.6 / 22.6–23.9 with `-lm mlock`) |
| Vulkan generation / prompt (tok/s) | 45.1 / 49.5 | 43.8 / 56.9 |
| Needle retrieval, 4k → 262k context | all found; 233k prompt at 567 tok/s | all found; 233k prompt at 527 tok/s |
| Q8_0 KV cache | ✅ 711 tok/s at 131k | ✅ 660 tok/s at 131k |
| MTP `draft-mtp` | 45.7 → 58.5 tok/s (+28 %, acceptance 0.556) | 44.7 → 57.3 tok/s (+28 %, acceptance 0.591) |
| OpenAI chat / Anthropic / tools / JSON schema / multi-turn | ✅ | ✅ (identical prompt-token counts) |

The only risk the override cannot close: upstream's `qwen4` branch also sets `ignore_merges = true`, which
v0.8.0 has no GGUF key for. Tokenisation matched exactly on every tested prompt, but it is not guaranteed for
inputs that exist as a single vocabulary entry. Once llamafile ships ≥ b12969 this caveat disappears.

## Files

| File | Contents |
|---|---|
| [`REPORT.md`](REPORT.md) | Full research and test report, phases 1–9, verdict |
| [`COMPATIBILITY.md`](COMPATIBILITY.md) | Feature matrix: upstream vs llamafile stable vs development |
| [`BENCHMARKS.csv`](BENCHMARKS.csv) | 59 measured rows generated from the per-run summaries |
| [`SOURCES.md`](SOURCES.md) | Primary sources, commits, release tags, local artefacts |
| [`commands.ps1`](commands.ps1) | Reproducible Windows commands |
| [`scripts/`](scripts) | Test driver, measurement harnesses, needle generator, benchmark collector |
| [`logs/`](logs) | Raw stdout/stderr, request/response, summaries for every run |

Model weights, the llamafile/llama.cpp binaries and the upstream source snapshots are **not** hosted here
(35 GB + 400 MB). They are referenced by exact URL and revision in `SOURCES.md` and can be fetched with
`commands.ps1`.

## Revisit when

A llamafile release whose `llama.cpp` submodule is **≥ `74e7f44` (b12969)**, ideally ≥ v1.1.1 / b12977. Then the
override is no longer needed; re-run `scripts/qwen4-tests.ps1` (same matrix) and `scripts/collect-benchmarks.ps1`
to regenerate the table above.
