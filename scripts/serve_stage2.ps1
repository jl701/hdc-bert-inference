[CmdletBinding()]
param([ValidateRange(30,1800)][int]$DurationSeconds=600,
      [ValidateRange(1024,65535)][int]$Port=8765)
$ErrorActionPreference='Stop'
$projectRoot=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$outputRoot=Join-Path $projectRoot 'outputs/stage2_20261207'
$budgetRoot=Join-Path $projectRoot 'outputs/moe_agnews_20261205'
$freezePath=Join-Path $outputRoot 'final_configuration_freeze.json'
if (-not (Test-Path -LiteralPath $freezePath)) { throw 'Select and freeze a validated service configuration first.' }
if (Test-Path -LiteralPath (Join-Path $budgetRoot 'gpu_job_active.json')) { throw 'Another GPU job is active; run services serially.' }
$freeze=Get-Content -LiteralPath $freezePath -Raw -Encoding UTF8 | ConvertFrom-Json
$ledger=Get-Content -LiteralPath (Join-Path $budgetRoot 'gpu_budget.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($DurationSeconds+30 -gt 21600-$ledger.charged_seconds) { throw 'Requested duration exceeds the remaining original GPU budget (including cleanup reserve).' }
foreach($asset in $freeze.asset_sha256.PSObject.Properties) {
    $observed=(Get-FileHash -LiteralPath $asset.Name -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($observed -ne $asset.Value) { throw ('Frozen asset changed: '+$asset.Name) }
}
$gpuPython=Join-Path $budgetRoot 'process_runtime/python.exe'
$frontendPython=Join-Path (Split-Path $projectRoot -Parent) 'hdc-latency-20261108/.venv/Scripts/python.exe'
$runPath=Join-Path $outputRoot ('runs/'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')+'_manual_service')
New-Item -ItemType Directory -Path $runPath | Out-Null
$worker=@($gpuPython,'-X','utf8','-m','benchmarks.stage2_entry','gpu','benchmarks.stage2_worker',
    '--variant','N1','--engine','tensorrt_rtx','--precision','fp16','--max-seconds',([string]($DurationSeconds+20)),'--prewarm')
$commandPath=Join-Path $runPath 'worker_command.json'
[IO.File]::WriteAllText($commandPath,($worker|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
$mode=if($freeze.service_mode.StartsWith('direct')) {'direct'} else {'dynamic'}
$frontArgs=@('-I','-S',(Join-Path $projectRoot 'serving_stage2/entry.py'),'serve',
    '--worker-command-json',$commandPath,'--worker-cwd',$projectRoot,
    '--tokenizer-dir',(Join-Path $outputRoot 'artifacts/D1/hf_direct_cls'),
    '--mode',$mode,'--max-batch-size','32','--max-wait-ms',([string]$freeze.max_wait_ms),
    '--port',([string]$Port),'--duration-seconds',([string]$DurationSeconds),
    '--request-timeout','120','--metrics-output',(Join-Path $runPath 'metrics.json'),
    '--worker-stderr',(Join-Path $runPath 'worker.log'),'--buckets')
$frontArgs+=@($freeze.buckets|ForEach-Object {[string]$_})
Write-Host ('Local service: http://127.0.0.1:'+$Port+' ; bounded duration '+$DurationSeconds+' seconds')
Write-Host ('Logs and metrics: '+$runPath)
& $frontendPython @frontArgs
if($LASTEXITCODE -ne 0) { throw ('Frontend exited with code '+$LASTEXITCODE) }
