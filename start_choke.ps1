<#
  CHOKE live demo: one-command start on Windows (PowerShell 5.1+ or 7).

    powershell -ExecutionPolicy Bypass -File .\start_choke.ps1                 # first run: installs + downloads
    powershell -ExecutionPolicy Bypass -File .\start_choke.ps1 -Offline        # later: no network at all
    powershell -ExecutionPolicy Bypass -File .\start_choke.ps1 -MiniCheck      # also fetch MiniCheck weights

  Groq (optional): set the key in THIS shell only, never in a file:   $env:GROQ_API_KEY = "gsk_..."
  Ollama (local):  install from https://ollama.com/download, then:     ollama pull llama3.2:3b
#>
param([switch]$Offline, [switch]$MiniCheck, [int]$Port = 8787, [string]$OllamaModel = "llama3.2:3b")
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Say($m) { Write-Host "[choke] $m" -ForegroundColor Cyan }

# 1. Python 3.10+
$py = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
& $py -c "import sys; assert sys.version_info >= (3, 10), sys.version"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10+ is required (https://www.python.org/downloads/)" }

# 2. Virtual environment and packages
if (-not (Test-Path ".venv\Scripts\python.exe")) { Say "creating .venv"; & $py -m venv .venv }
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not $Offline) {
    Say "installing packages (CPU torch)"
    & $vpy -m pip install --upgrade pip | Out-Null
    & $vpy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    & $vpy -m pip install -r requirements-demo.txt
    Say "downloading verifier weights into the Hugging Face cache"
    if ($MiniCheck) { & $vpy scripts\download_verifiers.py --minicheck } else { & $vpy scripts\download_verifiers.py }
} else {
    $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
    & $vpy scripts\download_verifiers.py --check
    if ($LASTEXITCODE -ne 0) { throw "Verifier weights are not cached: run once without -Offline" }
}

# 3. Ollama (optional local generator)
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 2 | Out-Null }
    catch { Say "starting ollama serve"; Start-Process -WindowStyle Hidden ollama "serve"; Start-Sleep 3 }
    $tags = (Invoke-RestMethod http://127.0.0.1:11434/api/tags).models.name
    if ($tags -notcontains $OllamaModel) {
        if ($Offline) { Write-Warning "Ollama model $OllamaModel is not installed (see docs\LIVE_DEMO.md, offline setup)" }
        else { Say "pulling $OllamaModel"; ollama pull $OllamaModel }
    }
    $env:OLLAMA_MODEL = $OllamaModel
} else { Write-Warning "Ollama not found: only Groq (GROQ_API_KEY) will be available" }
if (-not $env:GROQ_API_KEY) { Say "GROQ_API_KEY not set in this shell: Groq is disabled (that is fine for Ollama)" }

# 4. Start
$env:CHOKE_PORT = "$Port"
Say "starting server on http://127.0.0.1:$Port  (Ctrl+C to stop)"
Start-Job { Start-Sleep 6; Start-Process "http://127.0.0.1:$using:Port" } | Out-Null
& $vpy -m choke.server
