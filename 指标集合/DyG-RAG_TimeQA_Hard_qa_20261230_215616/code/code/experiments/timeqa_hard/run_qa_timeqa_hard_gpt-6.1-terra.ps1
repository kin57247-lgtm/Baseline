[CmdletBinding()]
param([switch]$Fresh, [string]$RetryFailedFrom, [string]$ApprovedLedger, [switch]$Run, [switch]$Resume, [switch]$AllowPartialBuild, [string]$BuildDir, [string]$ResumeDir)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'invoke_timeqa.ps1')
$options=@()
if ($Fresh) { $options += '--fresh' }
if ($RetryFailedFrom) { $options += @('--retry-failed-from',(Resolve-Path -LiteralPath $RetryFailedFrom).Path) }
if ($ApprovedLedger) { $options += @('--approved-ledger',$ApprovedLedger) }
if ($Run) { $options += '--run' }
if ($Resume) { $options += '--resume' }
if ($AllowPartialBuild) { $options += '--allow-partial-build' }
if ($BuildDir) { $options += @('--build-dir',(Resolve-Path -LiteralPath $BuildDir).Path) }
if ($ResumeDir) { $options += @('--resume-dir',(Resolve-Path -LiteralPath $ResumeDir).Path) }
Invoke-TimeqaExperiment -Module 'run_qa_timeqa_hard_gpt_6_1_terra' -Options $options
