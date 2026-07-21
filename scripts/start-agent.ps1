$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $env:ABIOTIC_CONTROL_PLANE_URL -or -not $env:ABIOTIC_AGENT_TOKEN) {
  throw "Set ABIOTIC_CONTROL_PLANE_URL and ABIOTIC_AGENT_TOKEN from Abiotic Mind > Runners."
}
$env:PYTHONPATH = "$Root\engine;$env:PYTHONPATH"
$env:PATH = "$Root\.venv\Scripts;$env:PATH"
& "$Root\.venv\Scripts\python.exe" "$Root\engine\run_agent.py"

