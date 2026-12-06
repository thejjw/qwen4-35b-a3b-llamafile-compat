# Stages the finished deliverables into a clean repository and pushes them to the public GitHub repo.
# Large local artefacts (bin/, models/, the llamafile clone, generated needle prompts) are NOT copied;
# REPORT.md and SOURCES.md reference them by URL / path instead.
#
# Usage:  .\scripts\publish-to-github.ps1
param(
  [string]$Source = "C:\workspace",
  [string]$Stage = "C:\workspace-stage",
  [string]$Remote = "https://github.com/thejjw/qwen4-35b-a3b-llamafile-compat.git",
  [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"

if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

# top-level deliverables
foreach ($f in @("REPORT.md", "COMPATIBILITY.md", "BENCHMARKS.csv", "SOURCES.md", "commands.ps1", ".gitignore")) {
  Copy-Item "$Source\$f" "$Stage\$f"
}

# scripts and logs
Copy-Item -Recurse "$Source\scripts" "$Stage\scripts"
Copy-Item -Recurse "$Source\logs" "$Stage\logs"
Get-ChildItem "$Stage\logs" -Filter "needle-*.txt" | Remove-Item -Force

# upstream source snapshots used as evidence (2.4 MB)
Copy-Item -Recurse "$Source\research\llamacpp" "$Stage\research\llamacpp"

Push-Location $Stage
git init -q -b $Branch
git add -A
git -c user.name="omp" -c user.email="omp@localhost" commit -q -m "docs: Qwen4-35B-A3B llamafile compatibility report, matrix, benchmarks and logs"
git remote add origin $Remote
git push -u origin $Branch
Pop-Location

"pushed to $Remote ($Branch)" | Write-Host
Get-ChildItem $Stage -Recurse -File | Measure-Object -Property Length -Sum |
  Select-Object Count, @{n = "MB"; e = { [math]::Round($_.Sum / 1MB, 2) } } | Format-List
