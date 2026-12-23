# DD Nifty paper loop (Windows). Paper only: there is no live switch.
#   .\run_dd.ps1
Set-Location $PSScriptRoot
& uv run python -m scalp.run_dd
