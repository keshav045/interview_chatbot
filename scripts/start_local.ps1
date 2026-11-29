param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 5173
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PythonExe = Join-Path $RepoRoot "venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Python virtualenv not found at $PythonExe. Create it and install requirements/base.txt first."
}

New-Item -ItemType Directory -Force (Join-Path $RepoRoot "storage") | Out-Null

if (-not $env:LLM_PROVIDER) { $env:LLM_PROVIDER = "mock" }
if (-not $env:PRIVACY_MODE) { $env:PRIVACY_MODE = "local" }
if (-not $env:CORS_ORIGINS) { $env:CORS_ORIGINS = "http://localhost:$WebPort,http://127.0.0.1:$WebPort" }
$env:VITE_API_PROXY_TARGET = "http://127.0.0.1:$ApiPort"

Write-Host "Running Alembic migrations..."
Push-Location (Join-Path $RepoRoot "apps\api")
& (Join-Path $RepoRoot "venv\Scripts\alembic.exe") upgrade head
Pop-Location

Write-Host "Starting InterviewX API on http://127.0.0.1:$ApiPort (LLM_PROVIDER=$env:LLM_PROVIDER)..."
$ApiProc = Start-Process -FilePath $PythonExe -ArgumentList @(
    "-m", "uvicorn", "app.main:app", "--app-dir", (Join-Path $RepoRoot "apps\api"),
    "--host", "127.0.0.1", "--port", "$ApiPort"
) -PassThru -NoNewWindow

try {
    Write-Host "Starting InterviewX Web UI on http://127.0.0.1:$WebPort..."
    Push-Location (Join-Path $RepoRoot "apps\web")
    npm run dev -- --host 127.0.0.1 --port $WebPort
}
finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force
    }
}
