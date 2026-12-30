[CmdletBinding()]
param([switch]$Fresh, [string]$RetryFailedFrom, [switch]$Build, [string]$ResumeDir, [string]$SupplementFrom, [string]$ApprovedLedger)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'invoke_timeqa.ps1')
$options=@()
if ($Fresh) { $options += '--fresh' }
if ($RetryFailedFrom) { $options += @('--retry-failed-from',(Resolve-Path -LiteralPath $RetryFailedFrom).Path) }
if ($Build) { $options += '--build' }
if ($ResumeDir) { $options += @('--resume-dir',(Resolve-Path -LiteralPath $ResumeDir).Path) }
if ($SupplementFrom) { $options += @('--supplement-from',(Resolve-Path -LiteralPath $SupplementFrom).Path) }
if ($ApprovedLedger) { $options += @('--approved-ledger',$ApprovedLedger) }
Invoke-TimeqaExperiment -Module 'run_build_timeqa_hard_glm_5_3_flash' -Options $options
