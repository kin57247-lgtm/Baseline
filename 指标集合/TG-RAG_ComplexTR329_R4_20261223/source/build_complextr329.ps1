[CmdletBinding()]
param(
    [switch]$Live,
    [ValidateSet('cpu', 'cuda')]
    [string]$Device = 'cpu',
    [ValidateRange(1, 8)]
    [int]$Concurrency = 1
)

$ErrorActionPreference = 'Stop'
$python = 'D:\Software\Anaconda\envs\TG-RAG\python.exe'
$previousSeed = $env:PYTHONHASHSEED
$oldOutput = [Console]::OutputEncoding
Push-Location -LiteralPath $PSScriptRoot
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $env:PYTHONHASHSEED = '0'
    $options = @('-B', '-u', '-X', 'utf8', '-m', 'complextr329.build',
                 '--device', $Device.ToLowerInvariant(), '--concurrency', $Concurrency)
    if ($Live) { $options += '--live' }
    & $python @options
    if ($LASTEXITCODE -ne 0) {
        throw "ComplexTR329 build did not complete (exit $LASTEXITCODE). Check the log and ledger."
    }
} finally {
    $env:PYTHONHASHSEED = $previousSeed
    [Console]::OutputEncoding = $oldOutput
    Pop-Location
}
