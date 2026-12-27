[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$seed = $env:PYTHONHASHSEED
Push-Location -LiteralPath $repo
try {
    $env:PYTHONHASHSEED = '42'
    & 'D:\Software\Anaconda\envs\DyG-RAG\python.exe' -B -X utf8 -u -m experiments.ectqa656.prepare_ectqa656
    if ($LASTEXITCODE -ne 0) { throw "ECT offline checks failed ($LASTEXITCODE)" }
} finally {
    $env:PYTHONHASHSEED = $seed
    Pop-Location
}
