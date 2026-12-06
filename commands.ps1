# Reproducible Windows commands for the Qwen4-35B-A3B / llamafile investigation.
# PowerShell 5.1+ on Windows 11. Every flag was taken from the installed binaries' own --help output.
# Run from anywhere; paths are absolute.

$ErrorActionPreference = "Continue"

$Root      = "C:\workspace"
$Bin       = "$Root\bin"
$Models    = "$Root\models"
$Logs      = "$Root\logs"
$Llamafile = "$Bin\llamafile-0.10.7.exe"
$LlamaCli  = "$Bin\llamacpp-b12977\llama-completion.exe"
$MetaShard = "$Models\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
$MetaOnly  = "$Models\Qwen4-35B-A3B-metadata-only.gguf"

New-Item -ItemType Directory -Force -Path $Bin, $Models, $Logs | Out-Null

# ---------------------------------------------------------------------------------------------
# 1. Environment inspection (Phase 4)
# ---------------------------------------------------------------------------------------------
function Show-Environment {
  Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, TotalVisibleMemorySize, FreePhysicalMemory
  Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
  Get-CimInstance Win32_PhysicalMemory | Select-Object Manufacturer, Capacity, Speed
  Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate
  Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer, Model, TotalPhysicalMemory
  Get-PSDrive -PSProvider FileSystem | Select-Object Name,
    @{n = "UsedGB"; e = { [math]::Round($_.Used / 1GB, 1) } },
    @{n = "FreeGB"; e = { [math]::Round($_.Free / 1GB, 1) } }
  vulkaninfo --summary
  # memory heaps, per-allocation limits (maxMemoryAllocationSize / maxBufferSize) and extensions:
  vulkaninfo | Select-String -Pattern "memoryHeaps|size   =|budget|DEVICE_LOCAL|maxMemoryAllocationSize|maxBufferSize|maxStorageBufferRange|VK_EXT_memory_budget|shaderFloat16"
  wsl.exe -l -v
  foreach ($c in @("llama-cli", "llama-server", "ollama", "vulkaninfo", "nvidia-smi", "hipconfig", "aria2c")) {
    $p = Get-Command $c -ErrorAction SilentlyContinue
    "{0,-14} => {1}" -f $c, $(if ($p) { $p.Source } else { "(absent)" })
  }
  Get-ChildItem "C:\Users\$env:USERNAME" -Filter *.gguf -Recurse -Depth 3 -ErrorAction SilentlyContinue |
    Select-Object -First 20 FullName, Length
  Get-Process | Where-Object { $_.ProcessName -match "llama|ollama" } |
    Select-Object Id, ProcessName, StartTime
}

# ---------------------------------------------------------------------------------------------
# 2. Binaries (Phase 5)
# ---------------------------------------------------------------------------------------------
function Get-Binaries {
  # llamafile: official release asset, renamed to .exe (Windows needs the extension; < 4 GB so it runs)
  aria2c --continue=true --max-connection-per-server=8 --split=8 --dir=$Bin --out=llamafile-0.10.7.exe `
    "https://github.com/mozilla-ai/llamafile/releases/download/0.10.7/llamafile-0.10.7"

  # upstream llama.cpp for the Phase 7 comparison (b12977 = v1.1.1 nightly; anything >= b12969 has Qwen4)
  aria2c --continue=true --dir=$Bin --out=llama-b12977-bin-win-vulkan-x64.zip `
    "https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-vulkan-x64.zip"
  Expand-Archive -Force "$Bin\llama-b12977-bin-win-vulkan-x64.zip" "$Bin\llamacpp-b12977"

  # metadata-only shard of the official Q4_K_M GGUF (10.9 MB, tokenizer + hparams, 0 tensors)
  aria2c --continue=true --dir=$Models --out=Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf `
    "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
}

function Show-BinaryInfo {
  & $Llamafile --version
  & $Llamafile --help                    # wrapper flags + default-mode llama.cpp options
  & $Llamafile --cli --help              # CLI-mode option list (authoritative for --override-kv, --spec-type, ...)
  & $Llamafile --server --help           # server-mode option list
  & $LlamaCli --help
  & "$Bin\llamacpp-b12977\llama-server.exe" --help
  & $LlamaCli --list-devices             # Vulkan device + free memory
}

# ---------------------------------------------------------------------------------------------
# 3. Model-load tests (Phase 6A) - no weights required
# ---------------------------------------------------------------------------------------------
function Test-Load {
  # A: official split shard -> fails at split handling (shards 2/3 absent)
  & $Llamafile -m $MetaShard --cli -p "hi" -n 1 --gpu disable --verbose *>&1 |
    Tee-Object "$Logs\testA-llamafile-load.txt"
  "exit=$LASTEXITCODE"

  # A2: single-file metadata-only variant -> reaches the vocabulary stage and fails there
  & $Llamafile -m $MetaOnly --cli -p "hi" -n 1 --gpu disable --verbose *>&1 |
    Tee-Object "$Logs\testA2-llamafile-load-metadata-only.txt"
  "exit=$LASTEXITCODE"

  # A3: same file on upstream b12977 -> vocabulary loads, fails only on the 0-tensor synthetic file
  & $LlamaCli -m $MetaOnly -p "hi" -n 1 --no-warmup -no-cnv *>&1 |
    Tee-Object "$Logs\testA3-llamacpp-b12977-load-metadata-only.txt"
  "exit=$LASTEXITCODE"

  # A4: llamafile Vulkan backend probe (backend init independent of model support)
  & $Llamafile -m $MetaOnly --cli -p "hi" -n 1 --gpu vulkan --verbose *>&1 |
    Tee-Object "$Logs\testA4-llamafile-vulkan-probe.txt"
  "exit=$LASTEXITCODE"

  # A5: workaround - override the pre-tokenizer key so v0.8.0 accepts the vocabulary
  & $Llamafile -m $MetaOnly --cli -p "hi" -n 1 --gpu disable `
    --override-kv "tokenizer.ggml.pre=str:qwen35" *>&1 |
    Tee-Object "$Logs\testA5-llamafile-override-kv.txt"
  "exit=$LASTEXITCODE"
}

# ---------------------------------------------------------------------------------------------
# 4. API-surface probe (Phase 6F) - uses the pre-existing local LFM3-1.7B model, NOT Qwen4
# ---------------------------------------------------------------------------------------------
function Test-ApiSurface {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\llamafile-api-test.ps1"
}

# ---------------------------------------------------------------------------------------------
# 5. Qwen4-35B-A3B weights + inference tests (Phases 5-8) - REQUIRES EXPLICIT APPROVAL
# ---------------------------------------------------------------------------------------------
$RunQwen4 = $false   # set to $true only after the download has been approved

function Get-Qwen4Weights {
  # unsloth UD-Q4_K_M: 35.18 GB in 2 shards (shard 2 is the 20.5 B-parameter PLE table),
  # plus the MTP drafter (2.01 GB) and the vision projector (0.90 GB). Resumable, no duplicates.
  $items = @(
    @{ out = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"; url = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" },
    @{ out = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"; url = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" },
    @{ out = "mtp-Qwen4-35B-A3B-Q8_0.gguf";                 url = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" },
    @{ out = "mmproj-F16.gguf";                            url = "mmproj-F16.gguf" }
  )
  foreach ($it in $items) {
    aria2c --continue=true --max-connection-per-server=8 --split=8 --dir=$Models --out="$($it.out)" `
      "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/$($it.url)"
  }
}

function Test-Qwen4 {
  if (-not $RunQwen4) { throw "Weights not downloaded/approved." }
  # All measured results in REPORT.md come from scripts/qwen4-tests.ps1, which drives both runtimes
  # through llama.cpp's HTTP API so that llamafile's timings are measured identically to upstream.
  $driver = "$Root\scripts\qwen4-tests.ps1"
  $suites = "Test-A-Load; Test-B-Cpu; Test-C-Vulkan; " +
            "Test-D-Context -Sizes 4096,16384,32768,65536,131072,262144 -Needle; " +
            "Test-D-Context -Sizes 32768,131072 -Needle -Q8; Test-E-Mtp; Test-F-Api -Vulkan"
  foreach ($rt in @("llamacpp", "llamafile")) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "& { . '$driver' -Runtime $rt; $suites }"
  }
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\collect-benchmarks.ps1"
}

# ---------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------
# Show-Environment
# Get-Binaries
# Show-BinaryInfo
# Test-Load
# Test-ApiSurface
# Get-Qwen4Weights      # only after approval
# Test-Qwen4            # only after approval
