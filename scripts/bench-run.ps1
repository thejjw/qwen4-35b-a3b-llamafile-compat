# Benchmark harness: runs one inference command, captures llama.cpp's own timings from its log,
# and samples peak process memory (RAM) plus per-process GPU memory.
#
# Usage:
#   .\scripts\bench-run.ps1 -Exe <exe> -ArgList @('-m', $model, ...) -Log <logfile> -Label <name>
#
# Notes:
#  * Start-Process -ArgumentList does not quote array elements in Windows PowerShell 5.1, so the
#    command line is built here with explicit quoting.
#  * System.Diagnostics.Process is used (not Start-Process) because it reliably exposes ExitCode.
#  * GPU memory comes from the Win11 "GPU Process Memory" performance class; on a UMA iGPU this is
#    the driver's view of allocations, not separate hardware.
param(
  [Parameter(Mandatory = $true)][string]$Exe,
  # NOT named "Args": that collides with PowerShell's automatic $args variable.
  [Parameter(Mandatory = $true)][string[]]$ArgList,
  [Parameter(Mandatory = $true)][string]$Log,
  [string]$Label = "run",
  [int]$PollMs = 250
)

$ErrorActionPreference = "Continue"
$outLog = "$Log.out"
$errLog = "$Log.err"

function Quote-Arg([string]$a) {
  if ($a -match '[\s"]') { return '"' + ($a -replace '"', '\"') + '"' }
  return $a
}
$argString = ($ArgList | ForEach-Object { Quote-Arg $_ }) -join ' '

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $Exe
$psi.Arguments = $argString
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$p = [System.Diagnostics.Process]::Start($psi)
$outTask = $p.StandardOutput.ReadToEndAsync()
$errTask = $p.StandardError.ReadToEndAsync()

$peakWS = 0L
$peakPrivate = 0L
$peakGpu = 0L
$gpuOk = $false

while (-not $p.HasExited) {
  try {
    $p.Refresh()
    if ($p.WorkingSet64 -gt $peakWS) { $peakWS = $p.WorkingSet64 }
    if ($p.PrivateMemorySize64 -gt $peakPrivate) { $peakPrivate = $p.PrivateMemorySize64 }
  } catch { }
  try {
    # On a UMA iGPU "Local Usage" stays ~0 and the allocation shows up as shared; sum the per-instance
    # usages and keep the peak for THIS process only.
    $samples = Get-CimInstance -Namespace root/cimv2 `
      -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop |
      Where-Object { $_.Name -match "^pid_$($p.Id)_" }
    $gpuOk = $true
    foreach ($s in $samples) {
      $u = [int64]$s.LocalUsage + [int64]$s.SharedUsage + [int64]$s.NonLocalUsage
      if ($u -gt $peakGpu) { $peakGpu = $u }
    }
  } catch { $gpuOk = $false }
  Start-Sleep -Milliseconds $PollMs
}
$p.WaitForExit()
$sw.Stop()

[System.IO.File]::WriteAllText($outLog, $outTask.GetAwaiter().GetResult())
[System.IO.File]::WriteAllText($errLog, $errTask.GetAwaiter().GetResult())
$exit = $p.ExitCode

$all = @()
if (Test-Path $outLog) { $all += Get-Content $outLog }
if (Test-Path $errLog) { $all += Get-Content $errLog }

function Grab([string]$pattern) {
  $m = $all | Select-String -Pattern $pattern | Select-Object -Last 1
  if ($m) { return $m.Line.Trim() }
  return $null
}

$summary = [ordered]@{
  label          = $Label
  exe            = $Exe
  args           = $argString
  exit_code      = $exit
  wall_seconds   = [math]::Round($sw.Elapsed.TotalSeconds, 2)
  peak_ram_gb    = [math]::Round($peakWS / 1GB, 2)
  peak_commit_gb = [math]::Round($peakPrivate / 1GB, 2)
  peak_gpu_gb    = if ($gpuOk) { [math]::Round($peakGpu / 1GB, 2) } else { "not measured" }
  load_time      = Grab "load time\s*="
  prompt_eval    = Grab "prompt eval time\s*="
  eval           = Grab "eval time\s*="
  total          = Grab "total time\s*="
}
$summary | ConvertTo-Json -Compress | Tee-Object -FilePath "$Log.summary.json"
$summary | Format-List
