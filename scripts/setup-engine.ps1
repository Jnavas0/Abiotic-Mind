$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Venv = Join-Path $Root ".venv"
$LlamaFactoryRef = if ($env:LLAMA_FACTORY_REF) { $env:LLAMA_FACTORY_REF } else { "7af909522a951e3ad9f022ea6f88b6755257eaa5" }

python -m venv $Venv
& "$Venv\Scripts\python.exe" -m pip install --upgrade pip
& "$Venv\Scripts\pip.exe" install -r "$Root\engine\requirements.txt" "git+https://github.com/hiyouga/LlamaFactory.git@$LlamaFactoryRef" "bitsandbytes==0.49.2"
Write-Host "Abiotic Mind is ready. Start an API with .\scripts\start-api.ps1 or enroll this machine with .\scripts\start-agent.ps1."
