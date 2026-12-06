# Generates reproducible needle-in-a-haystack prompts for long-context retrieval tests.
# Deterministic: no randomness, identical output for identical parameters.
#
# Each prompt = filler text + one unique fact ("needle") at a chosen relative position,
# then a question that can only be answered from that fact.
#
# Usage:
#   .\scripts\make-needle-prompt.ps1 -Tokens 32768 -Position 0.5 -Out .\logs\needle-32768-mid.txt
param(
  [Parameter(Mandatory = $true)][int]$Tokens,
  [ValidateSet("start", "mid", "end")][string]$Position = "mid",
  [Parameter(Mandatory = $true)][string]$Out
)

# ~4 characters per token is the usual English rule of thumb; the filler sentence is 45 chars.
$charsPerToken = 4
$targetChars = $Tokens * $charsPerToken
$filler = "The quick brown fox jumps over the lazy dog. "
$needle = "IMPORTANT FACT: the vault code for the Zephyr project is 7391-BLUE. "
$question = "`n`nQuestion: what is the vault code for the Zephyr project? Answer with the code only.`n"

$reps = [math]::Max(1, [int](($targetChars - $needle.Length - $question.Length) / $filler.Length))
$before = switch ($Position) {
  "start" { 0 }
  "mid"   { [int]($reps / 2) }
  "end"   { $reps - 1 }
}

$sb = New-Object System.Text.StringBuilder
for ($i = 0; $i -lt $before; $i++) { [void]$sb.Append($filler) }
[void]$sb.Append($needle)
for ($i = $before; $i -lt $reps; $i++) { [void]$sb.Append($filler) }
[void]$sb.Append($question)

$text = $sb.ToString()
Set-Content -Path $Out -Value $text -Encoding ascii -NoNewline

[pscustomobject]@{
  file            = $Out
  requested_tokens = $Tokens
  approx_chars    = $text.Length
  approx_tokens   = [int]($text.Length / $charsPerToken)
  needle_position = $Position
  needle_after_filler_sentences = $before
} | Format-List
