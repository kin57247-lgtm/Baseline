[CmdletBinding()]
param(
    [switch]$Build,
    [string]$ResumeDir
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$seed = $env:PYTHONHASHSEED
$arguments = @('-B','-X','utf8','-u','-m','experiments.ectqa656.run_build_ectqa656')
if ($Build) { $arguments += '--build' }
if ($ResumeDir) { $arguments += @('--resume-dir',(Resolve-Path -LiteralPath $ResumeDir).Path) }
Push-Location -LiteralPath $repo
try {
    $env:PYTHONHASHSEED = '42'
    & 'D:\Software\Anaconda\envs\DyG-RAG\python.exe' @arguments
    if ($LASTEXITCODE -ne 0) { throw "ECT-QA build command exited with code $LASTEXITCODE" }
}
finally {
    $env:PYTHONHASHSEED = $seed
    Pop-Location
}
