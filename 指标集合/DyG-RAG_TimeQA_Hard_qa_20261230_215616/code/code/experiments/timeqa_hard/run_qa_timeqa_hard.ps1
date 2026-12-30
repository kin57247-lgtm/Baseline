[CmdletBinding()]
param([switch]$Fresh, [string]$RetryFailedFrom, [string]$ApprovedLedger, [switch]$Run, [switch]$Resume, [switch]$AllowPartialBuild, [string]$BuildDir, [string]$ResumeDir)
& (Join-Path $PSScriptRoot 'run_qa_timeqa_hard_gpt-6.1-terra.ps1') @PSBoundParameters
