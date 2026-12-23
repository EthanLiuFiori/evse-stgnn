[CmdletBinding()]
param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$NetworkDir = "",
    [string]$HostCombined = "",
    [string]$PowerCombined = "",
    [string]$OutDir = "",
    [ValidateSet(5.0)][double]$WindowSeconds = 5.0,
    [string]$Python = "python",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
if (-not $NetworkDir) { $NetworkDir = Join-Path $ProjectRoot "data/Network" }
if (-not $HostCombined) { $HostCombined = Join-Path $ProjectRoot "data/Host/EVSE-B-HPC-Kernel-Events-Combined.csv" }
if (-not $PowerCombined) { $PowerCombined = Join-Path $ProjectRoot "data/Power/EVSE-B-PowerCombined.csv" }
if (-not $OutDir) { $OutDir = Join-Path $ProjectRoot "data/Graphs" }

$parserArgs = @(
    "-B", "-m", "cicevse_parser.build_scenario_graphs",
    "--network-dir", $NetworkDir,
    "--host-combined", $HostCombined,
    "--power-combined", $PowerCombined,
    "--out-dir", $OutDir,
    "--windows", "$WindowSeconds",
    "--manifest-json"
)
if ($DryRun) { $parserArgs += "--dry-run" }

$previousPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    & $Python @parserArgs
    if ($LASTEXITCODE -ne 0) { throw "Graph export failed with exit code $LASTEXITCODE." }
}
finally {
    $env:PYTHONPATH = $previousPath
}
