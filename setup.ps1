# Quickstart: creates the virtual environment (Python 3.11 if available),
# installs dependencies, and walks you through a first run.
# See GUIDE.md for the full walkthrough.

$ErrorActionPreference = "Stop"

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (Test-Path $venvPython) {
    Write-Host "Virtual environment already exists - skipping creation."
} else {
    $has311 = $false
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 --version 2>$null | Out-Null
        $has311 = ($LASTEXITCODE -eq 0)
    }

    if ($has311) {
        Write-Host "Creating virtual environment with Python 3.11..."
        py -3.11 -m venv $venvDir
    } else {
        Write-Host "Python 3.11 not found via the 'py' launcher - falling back to 'python' on PATH." -ForegroundColor Yellow
        Write-Host "(Python 3.11 is recommended for smoother statsmodels/scikit-learn wheel installs on Windows.)" -ForegroundColor Yellow
        python -m venv $venvDir
    }
}

Write-Host "Installing dependencies (this can take a minute)..."
& $venvPython -m pip install --upgrade pip -q
& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt") -q

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host ""

$capitalInput = ""
try {
    $capitalInput = Read-Host "Enter an amount of capital to run with (e.g. 10000), or press Enter to skip"
} catch {
    Write-Host "(No interactive terminal detected - skipping the prompt.)" -ForegroundColor Yellow
}

if ([string]::IsNullOrWhiteSpace($capitalInput)) {
    Write-Host "Skipped. Run it yourself whenever you're ready:"
    Write-Host "  $venvPython -m algotrading run --capital 10000"
    exit 0
}

$parsedCapital = 0.0
if (-not [double]::TryParse($capitalInput, [ref]$parsedCapital) -or $parsedCapital -le 0) {
    Write-Host "'$capitalInput' isn't a valid positive number - skipping the first run." -ForegroundColor Yellow
    Write-Host "Run it yourself with:"
    Write-Host "  $venvPython -m algotrading run --capital 10000"
    exit 0
}

Write-Host ""
Write-Host "Running: python -m algotrading run --capital $parsedCapital"
Write-Host ""
& $venvPython -m algotrading run --capital $parsedCapital

Write-Host ""
Write-Host "Next steps:"
Write-Host "  Train the ML confirmation model:  $venvPython -m algotrading train"
Write-Host "  Compare strategies:                $venvPython -m algotrading compare-strategies --capital $parsedCapital"
Write-Host "  Full walkthrough:                  GUIDE.md"
