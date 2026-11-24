# One-shot setup for the Oahu LLM-agent nowcasting experiment.
# Run from the project folder AFTER activating a dedicated env, either
#     conda activate nowcast                      (conda)
#     C:\Users\<you>\envs\nowcast\Scripts\Activate.ps1   (python -m venv)
# then:  .\setup_all.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$isConda = $env:CONDA_DEFAULT_ENV -and $env:CONDA_DEFAULT_ENV -ne 'base'
$isVenv  = [bool]$env:VIRTUAL_ENV
if (-not ($isConda -or $isVenv)) {
    throw 'Activate a dedicated env first (conda activate nowcast, or <venv>\Scripts\Activate.ps1)'
}
$env:PYTHONNOUSERSITE = '1'

Write-Host "`n[1/6] Interpreter" -ForegroundColor Cyan
python -c "import sys; print(sys.executable); print(sys.version)"
if ($isConda) { conda env config vars set PYTHONNOUSERSITE=1 -n $env:CONDA_DEFAULT_ENV | Out-Null }

Write-Host "`n[2/6] Installing packages from https://pypi.org/simple" -ForegroundColor Cyan
python -m pip install --isolated --index-url https://pypi.org/simple -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }

Write-Host "`n[3/6] Checking imports" -ForegroundColor Cyan
python -c "import numpy, pandas, pyarrow, pvlib, lightgbm, sklearn, xgboost, torch; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| lightgbm', lightgbm.__version__, '| torch', torch.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'import check failed' }

Write-Host "`n[4/6] Freezing versions -> environment_freeze.txt" -ForegroundColor Cyan
$freeze = python -m pip freeze
$ver = python --version
($freeze + $ver) | Set-Content environment_freeze.txt -Encoding utf8

Write-Host "`n[5/6] Verifying evaluate.py (expect RMSE_GHI ~223.8 and ~133.9, causal true)" -ForegroundColor Cyan
$test = 'D:\private\test.csv'
if (-not (Test-Path $test)) { $test = Read-Host "$test not found. Full path of test.csv" }
python evaluate.py --run baselines/smart_persistence --test $test
python evaluate.py --run baselines/lightgbm --test $test

Write-Host "`n[6/6] Creating clean run folders in D:/agent_runs" -ForegroundColor Cyan
& (Join-Path $PSScriptRoot 'setup_runs.ps1')

Write-Host "`nDone. Next:  code D:/agent_runs\claude_1" -ForegroundColor Green
