$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:PYTHONPATH = "$Root\engine;$env:PYTHONPATH"
& "$Root\.venv\Scripts\python.exe" "$Root\engine\api.py"

