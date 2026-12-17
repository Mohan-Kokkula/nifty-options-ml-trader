# GRP scalper launcher (Windows). Paper mode unless you pass -Live AND
# config\settings.env has DRY_RUN=false.
#   .\run_scalp.ps1            -> paper
#   .\run_scalp.ps1 -Live      -> live orders through Kotak Neo
param([switch]$Live)

Set-Location $PSScriptRoot
$argsList = @("run", "python", "-m", "scalp.run_scalp")
if ($Live) { $argsList += "--live" }
& uv @argsList
