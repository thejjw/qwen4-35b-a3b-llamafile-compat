# llamafile API-surface probe.
# NOTE: uses an already-present small model (LFM3-1.7B-Q4_K_M) ONLY to exercise the
# server/protocol surface. It says nothing about Qwen4-35B-A3B support.
param(
  [string]$Exe = "C:\workspace\bin\llamafile-0.10.7.exe",
  [string]$Model = "C:\Users\user\llama-cpp-tiny\models\LFM3-1.7B-Q4_K_M.gguf",
  [int]$Port = 8099,
  [string]$LogDir = "C:\workspace\logs"
)

$ErrorActionPreference = "Continue"
$base = "http://127.0.0.1:$Port"
$out = Join-Path $LogDir "llamafile-api-tests.txt"
"=== llamafile API probe $(Get-Date -Format s) ===" | Out-File $out -Encoding utf8

function Log($s) { $s | Tee-Object -FilePath $out -Append }

$proc = Start-Process -FilePath $Exe -PassThru `
  -ArgumentList @("-m", $Model, "--server", "--host", "127.0.0.1", "--port", "$Port", "--gpu", "disable", "-c", "4096", "--no-webui") `
  -RedirectStandardOutput (Join-Path $LogDir "llamafile-api-server.out") `
  -RedirectStandardError  (Join-Path $LogDir "llamafile-api-server.err")

$ready = $false
for ($i = 0; $i -lt 90; $i++) {
  Start-Sleep -Seconds 2
  try {
    $r = Invoke-WebRequest -Uri "$base/v1/models" -TimeoutSec 3 -UseBasicParsing
    if ($r.StatusCode -eq 200) { $ready = $true; break }
  } catch { }
}
Log "server ready: $ready (pid $($proc.Id))"
if (-not $ready) {
  Log "--- server stderr tail ---"
  Get-Content (Join-Path $LogDir "llamafile-api-server.err") -Tail 40 | ForEach-Object { Log $_ }
  Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
  exit 1
}

function Post($path, $body) {
  try {
    $json = $body | ConvertTo-Json -Depth 12
    $r = Invoke-RestMethod -Uri "$base$path" -Method Post -ContentType "application/json" -Body $json -TimeoutSec 180
    return ($r | ConvertTo-Json -Depth 12 -Compress)
  } catch {
    return "ERROR: $($_.Exception.Message)"
  }
}

Log "--- 1. GET /v1/models ---"
try { Log ((Invoke-RestMethod "$base/v1/models" -TimeoutSec 20) | ConvertTo-Json -Depth 8 -Compress) } catch { Log "ERROR: $($_.Exception.Message)" }

Log "--- 2. POST /v1/chat/completions (non-stream) ---"
Log (Post "/v1/chat/completions" @{
  model = "probe"; temperature = 0; seed = 42; max_tokens = 24
  messages = @(@{ role = "user"; content = "Reply with exactly: OK" })
})

Log "--- 3. POST /v1/chat/completions (stream=true, first SSE lines) ---"
$streamBody = @{
  model = "probe"; temperature = 0; seed = 42; max_tokens = 16; stream = $true
  messages = @(@{ role = "user"; content = "Count from 1 to 5." })
} | ConvertTo-Json -Depth 12
$streamOut = & curl.exe -sN -X POST "$base/v1/chat/completions" -H "Content-Type: application/json" -d $streamBody 2>&1
Log (($streamOut | Select-Object -First 8) -join "`n")

Log "--- 4. POST /v1/messages (Anthropic-compatible) ---"
Log (Post "/v1/messages" @{
  model = "probe"; max_tokens = 24; temperature = 0
  messages = @(@{ role = "user"; content = "Reply with exactly: OK" })
})

Log "--- 5. tool calling round trip ---"
$tools = @(@{
  type = "function"
  function = @{
    name = "get_weather"
    description = "Get the current weather in a city"
    parameters = @{
      type = "object"
      properties = @{ city = @{ type = "string"; description = "City name" } }
      required = @("city")
    }
  }
})
$toolReq = @{
  model = "probe"; temperature = 0; seed = 42; max_tokens = 96; tools = $tools
  messages = @(@{ role = "user"; content = "What is the weather in Paris? Use the get_weather tool." })
}
$toolResp = Post "/v1/chat/completions" $toolReq
Log "tool request response: $toolResp"
try {
  $parsed = $toolResp | ConvertFrom-Json
  $calls = $parsed.choices[0].message.tool_calls
  if ($calls) {
    Log "tool_calls received: $($calls | ConvertTo-Json -Depth 8 -Compress)"
    $assistant = $parsed.choices[0].message
    $follow = @{
      model = "probe"; temperature = 0; seed = 42; max_tokens = 64; tools = $tools
      messages = @(
        @{ role = "user"; content = "What is the weather in Paris? Use the get_weather tool." },
        @{ role = "assistant"; content = $assistant.content; tool_calls = $calls },
        @{ role = "tool"; tool_call_id = $calls[0].id; content = '{"city":"Paris","temp_c":11,"cond":"rain"}' }
      )
    }
    Log "tool result follow-up: $(Post '/v1/chat/completions' $follow)"
  } else {
    Log "no structured tool_calls returned by this model (content only)"
  }
} catch { Log "tool-call parse failed: $($_.Exception.Message)" }

Log "--- 6. structured JSON output (response_format json_schema) ---"
Log (Post "/v1/chat/completions" @{
  model = "probe"; temperature = 0; seed = 42; max_tokens = 64
  response_format = @{
    type = "json_schema"
    json_schema = @{
      name = "answer"
      schema = @{
        type = "object"
        properties = @{ city = @{ type = "string" }; population_millions = @{ type = "number" } }
        required = @("city", "population_millions")
      }
    }
  }
  messages = @(@{ role = "user"; content = "Give the city and population in millions of France's capital." })
})

Log "--- 7. multi-turn conversation ---"
Log (Post "/v1/chat/completions" @{
  model = "probe"; temperature = 0; seed = 42; max_tokens = 48
  messages = @(
    @{ role = "user"; content = "My favourite number is 7." },
    @{ role = "assistant"; content = "Noted." },
    @{ role = "user"; content = "What is my favourite number?" }
  )
})

Log "--- 8. server props (endpoint surface) ---"
try { Log ((Invoke-RestMethod "$base/props" -TimeoutSec 20) | ConvertTo-Json -Depth 6 -Compress) } catch { Log "ERROR: $($_.Exception.Message)" }

Log "--- server stderr (tail) ---"
Get-Content (Join-Path $LogDir "llamafile-api-server.err") -Tail 25 | ForEach-Object { Log $_ }

Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
Log "server stopped"
