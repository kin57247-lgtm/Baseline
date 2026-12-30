[CmdletBinding()]
param([switch]$Smoke)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'invoke_timeqa.ps1')
$options=@()
if ($Smoke) { $options += '--smoke' }
Invoke-TimeqaExperiment -Module 'prepare_timeqa_hard' -Options $options
