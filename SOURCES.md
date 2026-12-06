# Sources

All URLs accessed 2026-12-06. Primary sources first; third-party items are marked and were used only for
corroboration.

## Model

| Item | Source |
|---|---|
| Model card (architecture, params, context, license, sampling, reasoning effort) | https://huggingface.co/Qwen/Qwen4-35B-A3B |
| Official repo, release news (2026-12-04), architecture rationale, framework support list | https://github.com/QwenLM/Qwen4 |
| HF release blog (llama.cpp day-0, MTP usage, quant list, active-param count) | https://huggingface.co/blog/qwen4 |
| Model metadata (tags, createdAt, license) | https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B |
| Official GGUF file list + sizes | https://huggingface.co/api/models/ggml-org/Qwen4-35B-A3B-GGUF/tree/main?recursive=1 |
| Community GGUF file list + sizes (incl. `engram/`, `MTP/`, `mmproj-*`) | https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main?recursive=1 |
| GGUF header metadata (parsed locally from the files over HTTP range requests) | `general.architecture = qwen4exp`, `tokenizer.ggml.pre = qwen4`, `qwen4exp.context_length = 1048576`, `qwen4exp.block_count = 40` (ggml-org) / `41` + `nextn_predict_layers = 1` (unsloth), `qwen4exp.ple.*`, `qwen4exp.attention.indexer.*`, `qwen4exp.hyper_connection.*`, `per_layer_token_embd.weight = [128, 160003584]` |

## Upstream llama.cpp

| Item | Source |
|---|---|
| Initial Qwen4 support PR #33626 (merged 2026-12-03) | https://github.com/ggml-org/llama.cpp/pull/33626 |
| Merge commit `74e7f44650e264c311e777cd894e24f9847dc050` | https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050 |
| PR diff (exact `qwen4` pre-tokenizer branch, `qwen4exp.cpp` changes, template, parser, server) | https://github.com/ggml-org/llama.cpp/pull/33626.diff (saved as `research/llamacpp/pr33626.diff`) |
| First build with Qwen4 (b12969, 2026-12-03) | https://github.com/ggml-org/llama.cpp/releases/tag/b12969 |
| Current release v1.1.1, nightly tag b12977 | https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1 · `nightly-tag.txt` |
| v0.8.0 release (what llamafile 0.10.7 ships): notes, nightly b11960, date 2026-10-28 | https://github.com/ggml-org/llama.cpp/releases/tag/v0.8.0 |
| Windows Vulkan build used here | https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-vulkan-x64.zip |
| Earlier `qwen4exp` support (Qwen3.8-Flash-Next) | https://github.com/ggml-org/llama.cpp/pull/27742 · https://github.com/ggml-org/llama.cpp/pull/27793 · https://github.com/ggml-org/llama.cpp/pull/27739 |
| Issue #33751 — greedy output depends on prompt batch split (open) | https://github.com/ggml-org/llama.cpp/issues/33751 |
| Issue #33763 — Vulkan empty/garbage output after ~23k prompt; i915 fence timeouts; dup of #32370 | https://github.com/ggml-org/llama.cpp/issues/33763 |
| Issue #32370 — Vulkan multi-ubatch corruption with >20 s of queued GPU work | https://github.com/ggml-org/llama.cpp/issues/32370 |
| PR #33685 — floor `hc_*` tensors to Q8_0 | https://github.com/ggml-org/llama.cpp/pull/33685 |
| Issues #33662 / #31943 — PLE table host-memory blow-up without lazy mode | https://github.com/ggml-org/llama.cpp/issues/33662 · https://github.com/ggml-org/llama.cpp/issues/31943 |
| Source files inspected (master and v0.8.0) | `src/llama-arch.{h,cpp}`, `src/llama-vocab.cpp`, `src/llama-model.cpp`, `src/llama-hparams.cpp`, `src/models/qwen4exp.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/include/ggml.h`, `convert_hf_to_gguf.py` (saved under `research/llamacpp/`) |

## llamafile

| Item | Source |
|---|---|
| Latest stable release 0.10.7 (2026-12-04), tag commit `3c6f7c53133f2da6c4341ab0432730c0ee6c9d0e` | https://github.com/mozilla-ai/llamafile/releases/tag/0.10.7 |
| Release asset list (llamafile / -thin / .zip / whisperfile / transcribefile / diffusionfile / agentfile / zipalign) | https://github.com/mozilla-ai/llamafile/releases/expanded_assets/0.10.7 |
| llama.cpp sync to v0.8.0 (PR #1077) | https://github.com/mozilla-ai/llamafile/pull/1077 |
| `main` commit history — HEAD `3c6f7c5` (2026-12-01) equals the 0.10.7 tag | https://github.com/mozilla-ai/llamafile/commits/main |
| Submodule pointer on `main`: `llama.cpp` → `8642541b255bfb5dc39cd351a178be09013a55d6` | local clone `research/llamafile` (`git ls-tree HEAD llama.cpp`) |
| Open PRs (no qwen4 work; #1086 bumps llama.cpp to `7d7f028`, pre-Qwen4) | https://github.com/mozilla-ai/llamafile/pulls?q=is%3Aopen+is%3Apr |
| Issues mentioning qwen4: 0 results | https://github.com/mozilla-ai/llamafile/issues?q=qwen4 |
| Patch set applied to the submodule | `research/llamafile/llama.cpp.patches/` (44 patches, `apply-patches.sh`) |
| GPU support table, bundled DLL policy, ROCm targets, acceleration verification | `research/llamafile/docs/support.md` |
| Quickstart (external weights, `.exe` rename, 4 GB limit, release-file differences) | `research/llamafile/docs/quickstart.md` |
| CLI argument reference (`--gpu`, mode flags, `--load-mode`, spec/draft flags) | `research/llamafile/docs/cli_arguments.md` |
| Prebuilt llamafiles and GPU DLLs | https://huggingface.co/api/models/mozilla-ai/llamafile_0.10/tree/main |
| `7d7f028` = `mtmd: refactoring: remove clip.h, consolidate code into mtmd (#31865)` | https://github.com/ggml-org/llama.cpp/commit/7d7f028 |

## Local artefacts

| Path | What |
|---|---|
| `bin/llamafile-0.10.7.exe` | official release binary, 367,091,253 bytes |
| `bin/llamacpp-b12977/` | official llama.cpp b12977 Windows Vulkan build |
| `models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | official metadata-only shard (10,948,032 bytes) |
| `models/Qwen4-35B-A3B-metadata-only.gguf` | locally derived single-file variant (10,947,919 bytes, 0 tensors) |
| `models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | unsloth UD-Q4_K_M shard 1, 23,664,328,800 bytes (41 blocks, MTP block included) |
| `models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | unsloth UD-Q4_K_M shard 2, 11,520,258,240 bytes (`per_layer_token_embd`, IQ4_NL) |
| `models/mtp-Qwen4-35B-A3B-Q8_0.gguf` | unsloth MTP drafter, 2,006,805,984 bytes |
| `models/mmproj-F16.gguf` | unsloth vision projector, 899,283,200 bytes (substituted for the official `mmproj-…-Q8_0`, which unsloth does not publish) |
| `research/` | llamafile clone + llama.cpp source snapshots + PR diff |
| `logs/` | raw runtime logs (see `REPORT.md` §6) |
| `scripts/llamafile-api-test.ps1` | API-surface probe (non-target model) |
| `scripts/bench-run.ps1`, `scripts/bench-server.ps1` | measurement harnesses (direct run / server mode with `timings` + TTFT + peak RAM/GPU) |
| `scripts/qwen4-tests.ps1` | Tests A–F driver for both runtimes |
| `scripts/make-needle-prompt.ps1` | deterministic needle-in-haystack prompt generator |
| `scripts/collect-benchmarks.ps1` | builds `BENCHMARKS.csv` from the run summaries |
| `scripts/publish-to-github.ps1` | stages and pushes the deliverables |
| Public repository | https://github.com/thejjw/qwen4-35b-a3b-llamafile-compat |

## Third-party / corroboration only (not used as evidence for architecture claims)

- https://cybernative.ai/guides/qwen4-35b-a3b-gguf-unknown-pre-tokenizer/ — independently reports the same
  `unknown pre-tokenizer type 'qwen4'` / architecture errors for builds older than b12969.
- https://github.com/noonghunna/club-3090/pull/2219 — community llama.cpp bump to b12973 for this model.
- https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b — vLLM day-0 notes (architecture description corroboration).
