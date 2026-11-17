# Watch Kaggle kernels, push queued ones when a GPU slot frees up, exit on the first finished/failed run.
# Usage: .\tools\monitor.ps1 -Watch k1_tfidf_svc,k2_qwen06_head -Queue k3_qwen4b_head,k4_qwen_lora
param([string[]]$Watch = @(), [string[]]$Queue = @(), [int]$IntervalSec = 120, [double]$MaxHours = 11)
$repo = Split-Path -Parent $PSScriptRoot
$kg = Join-Path $repo ".venv\Scripts\kaggle.exe"
$user = "coderhqxg50"
function Slug($n) { (Get-Content (Join-Path $repo "build\$n\kernel-metadata.json") -Raw | ConvertFrom-Json).id }
$deadline = (Get-Date).AddHours($MaxHours)
$watch = [System.Collections.ArrayList]@($Watch); $queue = [System.Collections.ArrayList]@($Queue)
while ((Get-Date) -lt $deadline) {
    foreach ($n in @($queue)) {
        $r = & $kg kernels push -p (Join-Path $repo "build\$n") 2>&1 | Out-String
        if ($r -match "successfully pushed") { Write-Output "$(Get-Date -f HH:mm) PUSHED $n"; [void]$queue.Remove($n); [void]$watch.Add($n) }
        elseif ($r -notmatch "session count") { Write-Output "$(Get-Date -f HH:mm) PUSH ERROR $n : $r"; [void]$queue.Remove($n) }
    }
    $line = @()
    foreach ($n in @($watch)) {
        $s = & $kg kernels status (Slug $n) 2>&1 | Out-String
        $st = if ($s -match '"?(?:KernelWorkerStatus\.)?([A-Z_]+)"?\s*$') { $Matches[1] } else { $s.Trim() }
        $line += "$n=$st"
        if ($st -match "COMPLETE|ERROR|CANCEL") {
            Write-Output "$(Get-Date -f HH:mm) FINISHED $n -> $st"
            Write-Output "STILL_WATCHING: $(($watch | Where-Object { $_ -ne $n }) -join ',')"
            Write-Output "STILL_QUEUED: $($queue -join ',')"
            exit 0
        }
    }
    Write-Output "$(Get-Date -f HH:mm) $($line -join '  ') queued=[$($queue -join ',')]"
    Start-Sleep $IntervalSec
}
Write-Output "monitor deadline reached"
