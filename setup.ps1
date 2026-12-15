# One-time Windows setup for a HALO laptop.
# Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1

$ErrorActionPreference = 'Stop'

$venvDir = Join-Path $PSScriptRoot '.venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
$requirements = Join-Path $PSScriptRoot 'requirements.txt'

# 1. Virtual environment
if (-not (Test-Path $venvPython)) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'The Python launcher (py) was not found. Install Python 3.11 and run this script again.'
    }
    if (-not ((py --list) -match '3\.11')) {
        throw 'Python 3.11 was not found. Install it and run this script again.'
    }
    py -3.11 -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
}

# An existing .venv may have been made with another Python version.
$version = & $venvPython -c 'import sys; print(*sys.version_info[:2], sep=chr(46))'
if ($version -ne '3.11') {
    throw "The virtual environment uses Python $version, but HALO needs 3.11. Delete .venv and run this script again."
}

# 2. Dependencies
& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Could not install the dependencies.' }

# 3. Firewall rule for the peer port
# TODO (task 1.5): add once the peer ports are set in config.yaml.

# 4. Self-signed HTTPS certificates in certs/
# TODO (task 1.5)

Write-Host 'Python environment ready. Activate it with: .\.venv\Scripts\Activate.ps1'
Write-Host 'Not set up yet: firewall rule and HTTPS certificates (task 1.5).'
