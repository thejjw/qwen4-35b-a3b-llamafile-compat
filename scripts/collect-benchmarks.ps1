# Collects every logs/*.summary.json produced by scripts/bench-server.ps1 / bench-run.ps1 and writes
# BENCHMARKS.csv. Numbers come from llama.cpp's own timings (the `timings` block returned by
# /completion, or the performance lines in a direct-run log). Nothing is estimated; runs without
# timings are emitted with empty perf fields.
#
# Usage:  .\scripts\collect-benchmarks.ps1
param(
  [string]$Logs = "C:\workspace\logs",
  [string]$Out = "C:\workspace\BENCHMARKS.csv",
  [string]$Quant = "UD-Q4_K_M (unsloth Qwen4-35B-A3B, 35.18 GB)"
)

$rows = @()

Get-ChildItem $Logs -Filter "*.summary.json" | Sort-Object Name | ForEach-Object {
  $s = Get-Content $_.FullName -Raw | ConvertFrom-Json
  if (-not $s.args) { return }

  # only Qwen4 runs belong in the benchmark table
  if ($s.args -notmatch "Qwen4-35B-A3B") { return }

  $base = $_.FullName -replace "\.summary\.json$", ""
  $text = ""
  foreach ($ext in @(".out", ".err", ".server.out", ".server.err")) {
    if (Test-Path "$base$ext") { $text += (Get-Content "$base$ext" -Raw) }
  }

  function Rate([string]$pattern) {
    $m = [regex]::Matches($text, $pattern)
    if ($m.Count -gt 0) { return [double]($m[$m.Count - 1].Groups[1].Value) }
    return $null
  }

  $pp = $s.prompt_per_second
  $tg = $s.predicted_per_second
  if (-not $pp) { $pp = Rate "prompt eval time\s*=\s*[\d.]+ ms /\s*\d+ tokens \([^)]*?([\d.]+) tokens per second\)" }
  if (-not $tg) { $tg = Rate "(?<!prompt )eval time\s*=\s*[\d.]+ ms /\s*\d+ tokens \([^)]*?([\d.]+) tokens per second\)" }
  $load = Rate "load time\s*=\s*([\d.]+) ms"

  $args = $s.args
  $runtime = if ($s.exe -match "llamafile") { "llamafile 0.10.7 (llama.cpp v0.8.0)" } else { "llama.cpp b12977 (v1.1.1)" }
  $backend = if ($args -match "--gpu vulkan" -or $args -match "-ngl 999" -or $args -match "-ngl 20") {
    if ($args -match "-cmoe") { "Vulkan + CPU MoE" } elseif ($args -match "-ngl 20") { "Vulkan partial (20 layers)" } else { "Vulkan (AMD Radeon 8060S)" }
  } else { "CPU (16 threads)" }
  $ctx = if ($args -match "-c (\d+)") { $Matches[1] } else { "n/a" }
  $kv = if ($args -match "-ctk q8_0") { "q8_0" } else { "f16" }

  $note = $s.label
  # Time to first token is derived from two measured spans (total wall time minus generation time),
  # which equals prompt processing + first token. The curl time_starttransfer capture proved unreliable
  # on long prompts (it reported ~1-2 ms for 400 s prompts), so it is not used here.
  if ($s.wall_ms -and $s.predicted_ms) {
    $note += " | TTFT~$([math]::Round($s.wall_ms - $s.predicted_ms, 0)) ms (wall-gen)"
  }
  if ($s.prompt_n) { $note += " | prompt $($s.prompt_n) tok" }
  if ($s.predicted_n) { $note += " | gen $($s.predicted_n) tok" }
  if ($s.prompt_ms) { $note += " | prompt $([math]::Round($s.prompt_ms / 1000, 1)) s" }
  if ($load) { $note += " | load $([math]::Round($load / 1000, 1)) s" }
  if ($s.has_error) { $note += " | ERROR" }
  if ($s.error) { $note += " | $($s.error)" }
  if ($s.exit_code -and $s.exit_code -ne "still running") { $note += " | exit $($s.exit_code)" }

  # GPU memory was captured only after the per-process counter was fixed to match the pid in the
  # instance name (and to sum shared usage on this UMA adapter); earlier Vulkan runs read 0.
  $vram = "$($s.peak_gpu_gb) GB"
  if ($backend -like "Vulkan*" -and ("$($s.peak_gpu_gb)" -eq "0")) { $vram = "not captured" }

  $rows += [pscustomobject]@{
    "Runtime/version"  = $runtime
    "Quantization"     = $Quant
    "Backend"          = $backend
    "Context"          = $ctx
    "KV cache"         = $kv
    "Prompt tok/s"     = if ($pp) { [math]::Round([double]$pp, 2) } else { "" }
    "Generation tok/s" = if ($tg) { [math]::Round([double]$tg, 2) } else { "" }
    "Peak RAM"         = "$($s.peak_ram_gb) GB"
    "Peak VRAM"        = $vram
    "Result"           = $note
  }
}

if ($rows.Count -eq 0) { "no Qwen4 summary files found in $Logs"; exit 1 }
$rows | Export-Csv -Path $Out -NoTypeInformation -Encoding ascii
"wrote $Out ($($rows.Count) rows)"
$rows | Format-Table -AutoSize
