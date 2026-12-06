# Qwen4-35B-A3B test driver (Phases 6-8).
# Weights: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M (2 shards; shard 2 = PLE table, 11.5 GB).
# llamafile 0.10.7 needs --override-kv tokenizer.ggml.pre=str:qwen35 to load this model at all.
# Every flag was taken from the installed binaries' --help output.
#
# Measurement method: both runtimes are driven through llama.cpp's HTTP API so that the exact
# `timings` block (prompt/predicted tokens, ms, tok/s) is available for llamafile too - its --cli
# mode prints no performance lines. Streaming is used so time-to-first-token is measured.

param(
  [ValidateSet("llamafile", "llamacpp")][string]$Runtime = "llamafile",
  [string]$Root = "C:\workspace",
  [int]$Threads = 16
)

$ErrorActionPreference = "Continue"

$Models = "$Root\models"
$Logs   = "$Root\logs"
$Shards = "$Models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
$Mtp    = "$Models\mtp-Qwen4-35B-A3B-Q8_0.gguf"

if ($Runtime -eq "llamafile") {
  $CliExe    = "$Root\bin\llamafile-0.10.7.exe"
  $ServerExe = "$Root\bin\llamafile-0.10.7.exe"
  $CliMode    = @("--cli")
  $ServerMode = @("--server")
  $Pre   = @("--gpu", "disable")
  $VkPre = @("--gpu", "vulkan")
  $Ov    = @("--override-kv", "tokenizer.ggml.pre=str:qwen35")
} else {
  # llama-cli in b12977 starts an internal server (see its --server-base flag), so raw single-prompt
  # runs use llama-completion with conversation mode off; server runs use llama-server.
  $CliExe    = "$Root\bin\llamacpp-b12977\llama-completion.exe"
  $ServerExe = "$Root\bin\llamacpp-b12977\llama-server.exe"
  $CliMode    = @("-no-cnv")
  $ServerMode = @()
  $Pre   = @()
  $VkPre = @()
  $Ov    = @()
}

$Probe = "List the first five prime numbers."

# --- direct (non-server) run: load test / CLI sanity -----------------------------------------
function Invoke-Cli {
  param([string]$Label, [string[]]$Extra = @(), [string]$Prompt = $Probe, [string]$PromptFile,
        [int]$NPredict = 64, [int]$Ctx = 4096, [switch]$Vulkan)
  $log = "$Logs\qwen4-$Runtime-$Label"
  if ($null -eq $Extra) { $Extra = @() }
  $pre = if ($Vulkan) { $VkPre } else { $Pre }
  $gpu = if ($Vulkan) { @("-ngl", "999", "-ot", "per_layer_token_embd=CPU") } else { @("-ngl", "0") }
  $promptArgs = if ($PromptFile) { @("-f", $PromptFile) } else { @("-p", $Prompt) }
  $argList = @("-m", $Shards) + $CliMode + $pre + $gpu + $Ov + $promptArgs + @(
    "-n", "$NPredict", "-c", "$Ctx", "-t", "$Threads",
    "--temp", "0", "--seed", "42", "-ub", "512", "--no-warmup"
  ) + $Extra
  & "$Root\scripts\bench-run.ps1" -Exe $CliExe -ArgList $argList -Log $log -Label "$Runtime/$Label"
}

# --- server run: throughput, TTFT, peak memory ----------------------------------------------
function Invoke-Server {
  param([string]$Label, [string[]]$Extra = @(), [string]$Prompt = $Probe, [string]$PromptFile,
        [int]$NPredict = 64, [int]$Ctx = 4096, [switch]$Vulkan, [int]$Port = 8123, [switch]$Chat)
  $log = "$Logs\qwen4-$Runtime-$Label"
  if ($null -eq $Extra) { $Extra = @() }
  $pre = if ($Vulkan) { $VkPre } else { $Pre }
  $gpu = if ($Vulkan) { @("-ngl", "999", "-ot", "per_layer_token_embd=CPU") } else { @("-ngl", "0") }
  $serverArgs = @("-m", $Shards) + $ServerMode + $pre + $gpu + $Ov + @(
    "-c", "$Ctx", "-t", "$Threads", "--host", "127.0.0.1", "--port", "$Port", "--no-webui", "-ub", "512"
  ) + $Extra
  & "$Root\scripts\bench-server.ps1" -Exe $ServerExe -ServerArgs $serverArgs -Log $log `
    -Label "$Runtime/$Label" -Prompt $Prompt -PromptFile $PromptFile -NPredict $NPredict -Port $Port
}

# --- Test A: load ---------------------------------------------------------------------------
function Test-A-Load {
  Invoke-Cli -Label "A-load-cpu" -NPredict 8
  Invoke-Cli -Label "A-load-vulkan" -NPredict 8 -Vulkan
}

# --- Test B: CPU inference, warm-up + 3 measured runs ---------------------------------------
function Test-B-Cpu {
  Invoke-Server -Label "B-cpu-warmup" -NPredict 64 -Port 8123
  1..3 | ForEach-Object { Invoke-Server -Label "B-cpu-run$_" -NPredict 64 -Port (8123 + $_) }
}

# --- Test C: Vulkan offload variants --------------------------------------------------------
function Test-C-Vulkan {
  Invoke-Server -Label "C-vulkan-full" -NPredict 64 -Vulkan -Port 8130
  Invoke-Server -Label "C-vulkan-partial20" -NPredict 64 -Vulkan -Port 8131 -Extra @("-ngl", "20")
  Invoke-Server -Label "C-vulkan-cpumoe" -NPredict 64 -Vulkan -Port 8132 -Extra @("-cmoe")
}

# --- Test D: context ladder + KV cache precision --------------------------------------------
function Test-D-Context {
  param([int[]]$Sizes = @(4096, 16384, 32768, 65536), [switch]$Needle, [switch]$Q8, [int]$BasePort = 8140)
  $i = 0
  foreach ($c in $Sizes) {
    $i++
    # NOTE: `$x = if (...) { @() } else { @() }` yields $null in PowerShell (an empty array emits no
    # objects), so build the arrays explicitly.
    $extra = @()
    if ($Q8) { $extra = @("-ctk", "q8_0", "-ctv", "q8_0") }
    $suffix = ""
    if ($Q8) { $suffix = "-q8_0" }
    if ($Needle) {
      $file = "$Logs\needle-$c-mid.txt"
      if (-not (Test-Path $file)) {
        & "$Root\scripts\make-needle-prompt.ps1" -Tokens $c -Position mid -Out $file | Out-Null
      }
      Invoke-Server -Label "D-ctx$c-needle$suffix" -PromptFile $file -NPredict 16 -Ctx $c `
        -Vulkan -Port ($BasePort + $i) -Extra $extra
    } else {
      Invoke-Server -Label "D-ctx$c-alloc$suffix" -Prompt "Reply with the word READY." -NPredict 8 -Ctx $c `
        -Vulkan -Port ($BasePort + $i) -Extra $extra
    }
  }
}

# --- Test E: MTP / speculative decoding ------------------------------------------------------
function Test-E-Mtp {
  Invoke-Server -Label "E-baseline" -NPredict 128 -Vulkan -Port 8160
  Invoke-Server -Label "E-mtp-builtin" -NPredict 128 -Vulkan -Port 8161 `
    -Extra @("--spec-type", "draft-mtp", "--spec-draft-n-max", "3")
  if (Test-Path $Mtp) {
    Invoke-Server -Label "E-mtp-drafter" -NPredict 128 -Vulkan -Port 8162 `
      -Extra @("-md", $Mtp, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3")
  }
}

# --- Test F: API endpoint suite (server mode, chat + Anthropic + tools + JSON) ---------------
function Test-F-Api {
  param([int]$Port = 8170, [int]$Ctx = 32768, [switch]$Vulkan)
  $pre = if ($Vulkan) { $VkPre } else { $Pre }
  $gpu = if ($Vulkan) { @("-ngl", "999", "-ot", "per_layer_token_embd=CPU") } else { @("-ngl", "0") }
  $serverArgs = @("-m", $Shards) + $ServerMode + $pre + $gpu + $Ov + @(
    "-c", "$Ctx", "-t", "$Threads", "--host", "127.0.0.1", "--port", "$Port", "--no-webui"
  )
  $out = "$Logs\qwen4-$Runtime-api.txt"
  "=== Qwen4 API suite ($Runtime) $(Get-Date -Format s) ===" | Out-File $out -Encoding utf8
  $p = Start-Process -FilePath $ServerExe -PassThru -ArgumentList $serverArgs `
    -RedirectStandardOutput "$Logs\qwen4-$Runtime-f-server.out" `
    -RedirectStandardError  "$Logs\qwen4-$Runtime-f-server.err"
  $ready = $false
  for ($i = 0; $i -lt 300; $i++) {
    Start-Sleep -Seconds 3
    try { if ((Invoke-WebRequest "http://127.0.0.1:$Port/v1/models" -TimeoutSec 5 -UseBasicParsing).StatusCode -eq 200) { $ready = $true; break } } catch { }
  }
  "server ready=$ready pid=$($p.Id)" | Tee-Object $out -Append
  if ($ready) {
    $base = "http://127.0.0.1:$Port"
    function Post($path, $body, $tag) {
      $f = "$Logs\qwen4-req-$tag.json"
      Set-Content -Path $f -Value ($body | ConvertTo-Json -Depth 12 -Compress) -Encoding ascii -NoNewline
      $r = & curl.exe -s -X POST "$base$path" -H "Content-Type: application/json" --data-binary "@$f" 2>&1
      "--- $tag ---`n$r" | Tee-Object $out -Append
    }
    "--- GET /v1/models ---" | Tee-Object $out -Append
    (Invoke-RestMethod "$base/v1/models" -TimeoutSec 60) | ConvertTo-Json -Depth 8 -Compress | Tee-Object $out -Append

    Post "/v1/chat/completions" @{
      model = "qwen4"; temperature = 0; seed = 42; max_tokens = 96
      chat_template_kwargs = @{ enable_thinking = $false }
      messages = @(@{ role = "user"; content = $Probe })
    } "chat"

    Post "/v1/messages" @{
      model = "qwen4"; max_tokens = 96; temperature = 0
      chat_template_kwargs = @{ enable_thinking = $false }
      messages = @(@{ role = "user"; content = $Probe })
    } "anthropic"

    $tools = @(@{
      type = "function"
      function = @{
        name = "get_weather"; description = "Get the current weather in a city"
        parameters = @{ type = "object"; properties = @{ city = @{ type = "string" } }; required = @("city") }
      }
    })
    $toolBody = @{
      model = "qwen4"; temperature = 0; seed = 42; max_tokens = 160; tools = $tools
      chat_template_kwargs = @{ enable_thinking = $false }
      messages = @(@{ role = "user"; content = "What is the weather in Paris? Use the get_weather tool." })
    }
    Post "/v1/chat/completions" $toolBody "tools"
    try {
      $parsed = (Get-Content "$Logs\qwen4-req-tools.json" -Raw)
      $resp = (& curl.exe -s -X POST "$base/v1/chat/completions" -H "Content-Type: application/json" --data-binary "@$Logs\qwen4-req-tools.json" 2>&1) | ConvertFrom-Json
      $calls = $resp.choices[0].message.tool_calls
      if ($calls) {
        "tool_calls: $($calls | ConvertTo-Json -Depth 8 -Compress)" | Tee-Object $out -Append
        $follow = @{
          model = "qwen4"; temperature = 0; seed = 42; max_tokens = 160; tools = $tools
          chat_template_kwargs = @{ enable_thinking = $false }
          messages = @(
            @{ role = "user"; content = "What is the weather in Paris? Use the get_weather tool." },
            @{ role = "assistant"; content = $resp.choices[0].message.content; tool_calls = $calls },
            @{ role = "tool"; tool_call_id = $calls[0].id; content = '{"city":"Paris","temp_c":11,"cond":"rain"}' }
          )
        }
        Post "/v1/chat/completions" $follow "tools-followup"
      } else { "no structured tool_calls in response" | Tee-Object $out -Append }
    } catch { "tool follow-up failed: $($_.Exception.Message)" | Tee-Object $out -Append }

    Post "/v1/chat/completions" @{
      model = "qwen4"; temperature = 0; seed = 42; max_tokens = 128
      chat_template_kwargs = @{ enable_thinking = $false }
      response_format = @{
        type = "json_schema"
        json_schema = @{
          name = "answer"
          schema = @{ type = "object"; properties = @{ city = @{ type = "string" }; population_millions = @{ type = "number" } }; required = @("city", "population_millions"); additionalProperties = $false }
        }
      }
      messages = @(@{ role = "user"; content = "Give the city and population in millions of France capital." })
    } "json_schema"

    Post "/v1/chat/completions" @{
      model = "qwen4"; temperature = 0; seed = 42; max_tokens = 96
      chat_template_kwargs = @{ enable_thinking = $false }
      messages = @(
        @{ role = "user"; content = "My favourite number is 7." },
        @{ role = "assistant"; content = "Noted." },
        @{ role = "user"; content = "What is my favourite number?" }
      )
    } "multiturn"
  }
  Get-Content "$Logs\qwen4-$Runtime-f-server.err" -Tail 30 | Tee-Object $out -Append
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  "server stopped" | Tee-Object $out -Append
}

# Entry points:
# Test-A-Load
# Test-B-Cpu
# Test-C-Vulkan
# Test-D-Context -Sizes 4096,16384,32768,65536
# Test-D-Context -Sizes 4096,16384,32768 -Needle
# Test-D-Context -Sizes 4096,16384,32768 -Needle -Q8
# Test-E-Mtp
# Test-F-Api -Vulkan
