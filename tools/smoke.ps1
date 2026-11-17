# Run bundled kernels locally in smoke mode (tiny pool sample, fp16 like Kaggle T4).
# Usage: .\tools\smoke.ps1 [k1_tfidf_svc k2_qwen06_head ...]
param([string[]]$Names = @("k1_tfidf_svc", "k2_qwen06_head", "k3_qwen4b_head", "k4_qwen_lora", "k5_ensemble_submit"))
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo ".venv\Scripts\python.exe"
$env:NTL_REPO = $repo; $env:NTL_SMOKE = "1"; $env:NTL_FP16 = "1"; $env:HF_HUB_OFFLINE = "1"
# stand-ins for models not downloaded locally (local smoke only; Kaggle mounts the real ones)
$env:NTL_QWEN_EMB4B = "Qwen/Qwen3-Embedding-0.6B"; $env:NTL_QWEN3_06 = "Qwen/Qwen3-Embedding-0.6B"
$work = Join-Path $repo "runs\_smoke_cwd"; New-Item -ItemType Directory -Force $work | Out-Null
Push-Location $work
foreach ($n in $Names) {
    Write-Output "===== $n"
    & $py (Join-Path $repo "build\$n\$n.py") 2>$null
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $n (exit $LASTEXITCODE)"; Pop-Location; exit 1 }
}
Pop-Location
Write-Output "ALL SMOKE RUNS PASSED"
