<#
.SYNOPSIS
Starts sp-daemon for benching: one env file of engine settings, a model, a port. Waits until it answers.

.DESCRIPTION
`sp-daemon start` spawns the daemon and exits, so this applies the env file to that one process, runs
`start`, then waits for /v1/metrics. The daemon logs to bench\daemon-<port>.log, which bench.py reads
for the daemon's own per-turn timings (--log). -Stop runs `sp-daemon stop`.

.EXAMPLE
.\bench\run-daemon.ps1 -Model D:\models\g26b.sp-model -Tokenizer D:\models\g26b.sp-tokenizer
python bench\bench.py --kind sp --url http://127.0.0.1:3010 --log bench\daemon-3010.log --name g26b
.\bench\run-daemon.ps1 -Stop
#>
param(
    [string]$Model,
    [string]$Tokenizer,
    [string]$Env = (Join-Path $PSScriptRoot "env\gemma4-26b-kairos.env"),
    [int]$Port = 3010,
    [string]$Exe = (Join-Path $PSScriptRoot "..\tools\sp_daemon\target-wirecuda\release\sp-daemon.exe"),
    [int]$WaitSeconds = 300,
    [switch]$Stop
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Exe)) { throw "$Exe not built: run build-core-cpu.bat, build-cuda-backend.bat, build-wirecuda.bat" }
$Exe = (Resolve-Path $Exe).Path

if ($Stop) { & $Exe stop; return }
if (-not $Model -or -not $Tokenizer) { throw "give -Model and -Tokenizer" }

$busy = $false
try { $c = [System.Net.Sockets.TcpClient]::new(); $c.Connect("127.0.0.1", $Port); $busy = $true; $c.Close() } catch {}
if ($busy) { throw "something already listens on port $Port" }

$psi = [System.Diagnostics.ProcessStartInfo]::new($Exe)
foreach ($a in "start", "--model", $Model, "--tokenizer", $Tokenizer, "--port", "$Port") { $psi.ArgumentList.Add($a) }
foreach ($line in Get-Content $Env) {
    if ($line -match '^\s*([A-Z0-9_]+)=(.*)$') { $psi.Environment[$Matches[1]] = $Matches[2] }
}
$log = Join-Path $PSScriptRoot "daemon-$Port.log"
$psi.Environment["SP_DAEMON_LOG"] = $log
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$p = [System.Diagnostics.Process]::Start($psi)
$p.WaitForExit()
if ($p.ExitCode -ne 0) { throw "sp-daemon start failed ($($p.ExitCode))" }

$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSeconds) {
    Start-Sleep 2
    try {
        Invoke-RestMethod "http://127.0.0.1:$Port/v1/metrics" -TimeoutSec 5 | Out-Null
        "up on :$Port after {0:N0} s; log {1}" -f ((Get-Date) - $t0).TotalSeconds, $log
        return
    } catch {}
}
throw "sp-daemon didn't answer within $WaitSeconds s; see $log"
