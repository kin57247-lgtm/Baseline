[CmdletBinding()]
param([string]$RunDir)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'invoke_timeqa.ps1')
$options=@()
if ($RunDir) { $options += @('--run-dir',(Resolve-Path -LiteralPath $RunDir).Path) }
Invoke-TimeqaExperiment -Module 'package' -Options $options
