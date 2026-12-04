# Pipeline v2: modelos base + LightGBM, stacking, FP/FN, interpretacion.
# Uso (desde la raiz del proyecto):  .\run_all_v2.ps1 [-Source csv] [-Seeds 3] [-SkipBase]
# Requiere el entorno C:\lempa_env (ver requirements.txt + lightgbm). No modifica results/ ni figures/ originales:
# todo va a results/v2 y figures/v2.
param(
    [ValidateSet("csv", "glofas")][string]$Source = "csv",
    [int]$Seeds = 3,
    [switch]$SkipBase
)
$ErrorActionPreference = "Stop"
$py = "C:\lempa_env\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force results\v2, figures\v2, results\v2\models | Out-Null

function Run-Stage($name, $script, $extra) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $t = Get-Date
    $ErrorActionPreference = "Continue"      # los avisos de statsmodels por stderr no son errores
    & $py -W ignore -u "scripts\$script" --source $Source @extra 2>&1 | ForEach-Object { "$_" } |
        Where-Object { $_ -notmatch "EstimationWarning|start_params" } |
        Tee-Object -FilePath "results\v2\log_$($script -replace '\.py$','')_$Source.txt"
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "Fallo $script" }
    Write-Host ("{0:N0} s" -f ((Get-Date) - $t).TotalSeconds)
}

if (-not $SkipBase) { Run-Stage "10 modelos base (ARIMA, GRU, LightGBM)" "10_base_forecasts.py" @("--seeds", $Seeds) }
Run-Stage "11 stacking y calibracion" "11_stacking.py" @()
Run-Stage "12 eventos: FP/FN, PR, bootstrap" "12_events_fpfn.py" @()
Run-Stage "13 interpretacion" "13_interpretation.py" @()
Write-Host "`nListo. Resultados en results\v2 y figures\v2" -ForegroundColor Green
