# Server-mode benchmark harness.
#
# Why server mode: llamafile's --cli mode prints no llama.cpp performance lines, so throughput cannot
# be read from its log. Both runtimes are therefore measured through llama.cpp's HTTP API, whose
# /completion response carries exact `timings` (prompt_n/prompt_ms/prompt_per_second,
# predicted_n/predicted_ms/predicted_per_second). The request is streamed so time-to-first-token is
# measured from the first SSE line rather than derived.
#
# Usage:
#   .\scripts\bench-server.ps1 -Exe <exe> -ServerArgs @('-m',$model,'--server',...) -Label cpu `
#        -Prompt 'text' -NPredict 64 -Port 8123 -Log .\logs\run
param(
  [Parameter(Mandatory = $true)][string]$Exe,
  [Parameter(Mandatory = $true)][string[]]$ServerArgs,
  [Parameter(Mandatory = $true)][string]$Log,
  [string]$Label = "run",
  [string]$Prompt = "List the first five prime numbers.",
  [string]$PromptFile,
  [int]$NPredict = 64,
  [int]$Port = 8123,
  [int]$ReadyTimeoutSec = 900,
  [int]$RequestTimeoutSec = 7200
)

$ErrorActionPreference = "Continue"

# Stage log: makes a stalled run diagnosable without guessing which step blocked.
function Stage([string]$m) {
  try { Add-Content -Path "$Log.progress.txt" -Value "$(Get-Date -Format HH:mm:ss) $m" } catch { }
}
Stage "start exe=$Exe"

function Quote-Arg([string]$a) {
  if ($a -match '[\s"]') { return '"' + ($a -replace '"', '\"') + '"' }
  return $a
}
$argString = ($ServerArgs | ForEach-Object { Quote-Arg $_ }) -join ' '

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $Exe
$psi.Arguments = $argString
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true

$p = [System.Diagnostics.Process]::Start($psi)
$outTask = $p.StandardOutput.ReadToEndAsync()
$errTask = $p.StandardError.ReadToEndAsync()

$peakWS = 0L; $peakPrivate = 0L; $peakGpu = 0L; $gpuOk = $false
function Sample-Mem {
  try {
    $p.Refresh()
    if ($p.WorkingSet64 -gt $script:peakWS) { $script:peakWS = $p.WorkingSet64 }
    if ($p.PrivateMemorySize64 -gt $script:peakPrivate) { $script:peakPrivate = $p.PrivateMemorySize64 }
  } catch { }
  try {
    # On a UMA iGPU the driver's "Local Usage" stays ~0 and the allocation shows up as shared, so
    # sum the per-instance usages and keep the peak for THIS process only (other processes, e.g. a
    # pre-existing llama-server, would otherwise pollute the number).
    $samples = Get-CimInstance -Namespace root/cimv2 `
      -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop |
      Where-Object { $_.Name -match "^pid_$($p.Id)_" }
    $script:gpuOk = $true
    foreach ($s in $samples) {
      $u = [int64]$s.LocalUsage + [int64]$s.SharedUsage + [int64]$s.NonLocalUsage
      if ($u -gt $script:peakGpu) { $script:peakGpu = $u }
    }
  } catch { $script:gpuOk = $false }
}

$base = "http://127.0.0.1:$Port"
$ready = $false
$deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
$poll = 0
Stage "waiting for server on $base"
while ((Get-Date) -lt $deadline -and -not $p.HasExited) {
  Sample-Mem
  $poll++
  try {
    $r = Invoke-WebRequest "$base/v1/models" -TimeoutSec 5 -UseBasicParsing
    if ($r.StatusCode -eq 200) { $ready = $true; break }
  } catch { }
  if ($poll % 15 -eq 0) { Stage "ready poll $poll (still waiting, exited=$($p.HasExited))" }
  Start-Sleep -Seconds 2
}
Stage "ready=$ready after $poll polls"

$result = [ordered]@{
  label = $Label; exe = $Exe; args = $argString; server_ready = $ready
  port = $Port; n_predict = $NPredict
}

if (-not $ready) {
  $result["error"] = "server did not become ready within $ReadyTimeoutSec s"
} else {
  $promptText = if ($PromptFile) { Get-Content -Raw $PromptFile } else { $Prompt }
  $reqFile = "$Log.req.json"
  $respFile = "$Log.resp.txt"
  if (Test-Path $respFile) { Remove-Item $respFile -Force }

  # Build the JSON body by hand: PowerShell 5.1's ConvertTo-Json stalls for seconds-to-minutes on the
  # long needle prompts (16 KB - 1 MB single-line strings), which silently froze the whole harness.
  $esc = [regex]::Replace($promptText, '[\\"\x00-\x1f]', {
      param($m)
      switch ($m.Value) {
        '\'   { '\\\\' }
        '"'   { '\"' }
        "`n"  { '\n' }
        "`r"  { '\r' }
        "`t"  { '\t' }
        default { '\u{0:x4}' -f [int][char]$m.Value }
      }
    })
  $json = '{"prompt":"' + $esc + '","n_predict":' + $NPredict +
          ',"temperature":0,"seed":42,"stream":true,"cache_prompt":false}'
  [System.IO.File]::WriteAllText($reqFile, $json, (New-Object System.Text.UTF8Encoding($false)))
  Stage "request written ($( (Get-Item $reqFile).Length ) bytes)"

  $curlArgs = @("-sN", "-m", "$RequestTimeoutSec", "-X", "POST", "$base/completion",
                "-H", "Content-Type: application/json", "--data-binary", "@$reqFile", "-o", $respFile,
                "-w", "%{time_starttransfer}")
  $ttftFile = "$Log.ttft.txt"
  if (Test-Path $ttftFile) { Remove-Item $ttftFile -Force }
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  # TTFT comes from curl's own time_starttransfer (first response byte) rather than from polling the
  # response file: reading a file curl is still writing can hit a sharing violation, and the error
  # would be swallowed into a null TTFT. The loop below is for memory sampling only.
  $cp = Start-Process -FilePath "curl.exe" -ArgumentList $curlArgs -PassThru -NoNewWindow `
    -RedirectStandardOutput $ttftFile
  Stage "curl started"
  while (-not $cp.HasExited) {
    Sample-Mem
    Start-Sleep -Milliseconds 50
  }
  $sw.Stop()
  Stage "curl finished"

  $result["wall_ms"] = [math]::Round($sw.Elapsed.TotalMilliseconds, 1)
  $ttftSec = $null
  if (Test-Path $ttftFile) {
    $raw = (Get-Content $ttftFile -Raw -ErrorAction SilentlyContinue)
    if ($raw) {
      # A stale concurrent run with the same label can append a second value; take the first.
      $m = [regex]::Match($raw, '[0-9]+\.[0-9]+')
      if ($m.Success) { $ttftSec = [double]$m.Value }
    }
  }
  $result["ttft_ms"] = if ($ttftSec) { [math]::Round($ttftSec * 1000, 1) } else { $null }
  $result["ttft_method"] = "curl time_starttransfer"

  $lines = @()
  if (Test-Path $respFile) { $lines = Get-Content $respFile }
  $dataLines = $lines | Where-Object { $_ -match '^data: ' }
  $result["sse_chunks"] = $dataLines.Count
  $last = $dataLines | Select-Object -Last 1
  if ($last) {
    $payload = $last.Substring(6)
    try {
      $obj = $payload | ConvertFrom-Json
      if ($obj.timings) {
        $result["prompt_n"] = $obj.timings.prompt_n
        $result["prompt_ms"] = $obj.timings.prompt_ms
        $result["prompt_per_second"] = $obj.timings.prompt_per_second
        $result["predicted_n"] = $obj.timings.predicted_n
        $result["predicted_ms"] = $obj.timings.predicted_ms
        $result["predicted_per_second"] = $obj.timings.predicted_per_second
      }
      $result["stop_type"] = $obj.stop_type
      $result["has_error"] = [bool]$obj.error
      if ($obj.error) { $result["error_detail"] = ($obj.error | ConvertTo-Json -Compress) }
    } catch { $result["parse_error"] = $true; $result["last_chunk"] = $payload.Substring(0, [Math]::Min(300, $payload.Length)) }
  } else {
    $result["no_sse_data"] = $true
    if (Test-Path $respFile) { $result["raw_head"] = (Get-Content $respFile -Raw).Substring(0, [Math]::Min(300, (Get-Content $respFile -Raw).Length)) }
  }
}

$result["exit_code"] = if ($p.HasExited) { $p.ExitCode } else { "still running" }
$result["peak_ram_gb"] = [math]::Round($peakWS / 1GB, 2)
$result["peak_commit_gb"] = [math]::Round($peakPrivate / 1GB, 2)
$result["peak_gpu_gb"] = if ($gpuOk) { [math]::Round($peakGpu / 1GB, 2) } else { "not measured" }

try { if (-not $p.HasExited) { $p.Kill() } } catch { }
try { $p.WaitForExit(15000) | Out-Null } catch { }
[System.IO.File]::WriteAllText("$Log.server.out", $outTask.GetAwaiter().GetResult())
[System.IO.File]::WriteAllText("$Log.server.err", $errTask.GetAwaiter().GetResult())

$result | ConvertTo-Json -Compress | Tee-Object -FilePath "$Log.summary.json"
$result | Format-List
