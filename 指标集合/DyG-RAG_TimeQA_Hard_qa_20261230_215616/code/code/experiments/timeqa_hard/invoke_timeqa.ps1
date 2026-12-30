function Invoke-TimeqaExperiment {
    param([string]$Module, [string[]]$Options)
    $ErrorActionPreference = 'Stop'
    $repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $seed = $env:PYTHONHASHSEED
    Push-Location -LiteralPath $repo
    try {
        $env:PYTHONHASHSEED = '42'
        & 'D:\Software\Anaconda\envs\DyG-RAG\python.exe' -B -X utf8 -u -m "experiments.timeqa_hard.$Module" @Options
        if ($LASTEXITCODE -ne 0) { throw "$Module exited with code $LASTEXITCODE" }
    }
    finally {
        $env:PYTHONHASHSEED = $seed
        Pop-Location
    }
}
