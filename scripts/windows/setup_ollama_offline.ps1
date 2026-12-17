<#
  Offline Ollama setup for a demo machine without internet.

  On a machine WITH internet (same OS):
      ollama pull llama3.2:3b
      powershell -File scripts\windows\setup_ollama_offline.ps1 -Export E:\ollama-models
  Copy E:\ollama-models (USB) and the Ollama installer (OllamaSetup.exe from https://ollama.com/download).

  On the OFFLINE demo machine, after installing Ollama:
      powershell -File scripts\windows\setup_ollama_offline.ps1 -Import E:\ollama-models
#>
param([string]$Export, [string]$Import, [string]$Model = "llama3.2:3b")
$ErrorActionPreference = "Stop"
$store = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE ".ollama\models" }
if ($Export) {
    if (-not (Test-Path $store)) { throw "No Ollama model store at ${store}: run 'ollama pull $Model' first" }
    robocopy $store $Export /E /NFL /NDL | Out-Null
    Write-Host "Exported $store -> $Export"
} elseif ($Import) {
    New-Item -ItemType Directory -Force -Path $store | Out-Null
    robocopy $Import $store /E /NFL /NDL | Out-Null
    Write-Host "Imported models into $store. Check with: ollama list"
    try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 2 | Out-Null } catch { Start-Process -WindowStyle Hidden ollama "serve"; Start-Sleep 3 }
    ollama list
} else { Get-Help $MyInvocation.MyCommand.Path }
