$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:PYTHONPATH = "$Root\engine"
$env:PATH = "$Root\.venv\Scripts;$env:PATH"
Write-Host "start-engine.ps1 is retained for standalone LM Studio evaluation. For SaaS training use start-agent.ps1."
& "$Root\.venv\Scripts\python.exe" "$Root\engine\run.py"
