# Run the complete project end to end on Windows PowerShell.
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1            # everything
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -SkipTrain # reuse saved model
param([switch]$SkipTrain, [switch]$SkipDocker)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Creating virtual environment (.venv, Python 3.12)..."
    py -3.12 -m venv .venv
    if (-not $?) { uv venv --python 3.12 .venv }
    & $py -m pip install -r requirements.txt
}

Write-Host "`n[1/5] Building feature tables (cached in data/processed)..."
& $py -m src.data_processing

if (-not $SkipTrain) {
    Write-Host "`n[2/5] Training, comparing and saving models..."
    & $py -m src.train
}

Write-Host "`n[3/5] Executing the EDA / results notebook..."
& $py -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_modeling.ipynb `
    --ExecutePreprocessor.timeout=1800

Write-Host "`n[4/5] Running tests..."
& $py -m pytest -q

if (-not $SkipDocker) {
    Write-Host "`n[5/5] Building and smoke-testing the Docker image..."
    docker build -t home-credit-api .
    docker rm -f home-credit-api 2>$null | Out-Null
    docker run -d --name home-credit-api -p 8000:8000 home-credit-api | Out-Null
    Start-Sleep -Seconds 8
    Invoke-RestMethod http://127.0.0.1:8000/health
    $body = Get-Content examples\predict_request.json -Raw
    Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
    Write-Host "API running at http://127.0.0.1:8000/docs  (stop with: docker rm -f home-credit-api)"
}
