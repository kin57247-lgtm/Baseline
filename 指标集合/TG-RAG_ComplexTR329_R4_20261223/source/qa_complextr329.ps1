[CmdletBinding(DefaultParameterSetName='Check')]
param(
    [Parameter(Mandatory=$true,ParameterSetName='Live')]
    [switch]$Live,
    [Parameter(ParameterSetName='Live')]
    [switch]$QAOnly,
    [Parameter(Mandatory=$true,ParameterSetName='Score')]
    [switch]$ScoreOnly,
    [ValidateSet('cpu','cuda')]
    [string]$Device='cpu'
)
$ErrorActionPreference='Stop'
$python='D:\Software\Anaconda\envs\TG-RAG\python.exe'
$oldSeed=$env:PYTHONHASHSEED
$oldEncoding=[Console]::OutputEncoding
Push-Location -LiteralPath $PSScriptRoot
try {
    [Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
    $env:PYTHONHASHSEED='0'
    if (-not $ScoreOnly) {
        $options=@('-B','-u','-X','utf8','-m','complextr329.qa','--device',$Device.ToLowerInvariant())
        if ($Live) { $options+='--live' }
        & $python @options
        if ($LASTEXITCODE -ne 0) { throw "QA stopped. Scoring skipped. Exit $LASTEXITCODE" }
    }
    if ($ScoreOnly -or ($Live -and -not $QAOnly)) {
        & $python -B -u -X utf8 -m complextr329.score --score
        if ($LASTEXITCODE -ne 0) { throw "Offline scoring stopped. Exit $LASTEXITCODE" }
    }
} finally {
    $env:PYTHONHASHSEED=$oldSeed
    [Console]::OutputEncoding=$oldEncoding
    Pop-Location
}
