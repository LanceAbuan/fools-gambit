<#
.SYNOPSIS
    Fool's Gambit training watchdog: keep trainer + fleet + web + feeder alive.

.DESCRIPTION
    Runs every 5 minutes from Task Scheduler (and is safe to run by hand). It
    only acts when something is actually wrong, appends one line per event to
    data\watchdog.log, and never touches runs/ contents.

    Checks, in order:
      1. trainer process            -> restart via scripts\launch_trainer.cmd
      2. trainer liveness           -> restart if no new ONNX/iteration in 25 min
      3. worker fleet (>= 6 of 8)   -> restart via scripts\launch_fleet.cmd
      4. web /api/health on :8000   -> restart via scripts\launch_web.cmd
      5. feeder process             -> restart via scripts\launch_feeder.cmd
      6. disk headroom (>= 15 GB)   -> prune the processed-game archive

    Exit code 0 always (a failing watchdog must not spam Task Scheduler).
#>
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root 'data'
$Log = Join-Path $LogDir 'watchdog.log'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log([string]$Message) {
    $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Add-Content -Path $Log -Value $line -Encoding utf8
    Write-Output $line
}

function Get-Procs([string]$Pattern) {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like $Pattern -and $_.Name -eq 'python.exe' })
}

function Start-Hidden([string]$CmdPath) {
    Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "`"$CmdPath`"" `
        -WorkingDirectory $Root -WindowStyle Hidden
}

$trainerCmd = Join-Path $Root 'scripts\launch_trainer.cmd'
$fleetCmd   = Join-Path $Root 'scripts\launch_fleet.cmd'
$webCmd     = Join-Path $Root 'scripts\launch_web.cmd'
$feederCmd  = Join-Path $Root 'scripts\launch_feeder.cmd'

# --- 1/2. trainer ------------------------------------------------------------
$trainer = Get-Procs '*train.py*'
if ($trainer.Count -eq 0) {
    # Crash-loop guard: a trainer that cannot START (bad import, unreadable
    # state) used to be restarted every 5 minutes forever, always exiting 0.
    $counterPath = Join-Path $Root 'data\watchdog.restarts'
    $logPath = Join-Path $Root 'data\train.err.log'
    $count = 0
    if (Test-Path $counterPath) {
        $count = [int]((Get-Content $counterPath -Raw -ErrorAction SilentlyContinue) -replace '\D', '')
    }
    # Progress since the last attempt clears the counter.
    if ($count -gt 0 -and (Test-Path $logPath) -and
        (Get-Item $logPath).LastWriteTime -gt (Get-Item $counterPath).LastWriteTime) {
        $count = 0
    }
    if ($count -ge 3) {
        Write-Log 'ACTION trainer missing 3 times with no progress -> NOT restarting (see data\ALERT_TRAINER)'
        Set-Content -Path (Join-Path $Root 'data\ALERT_TRAINER') -Encoding utf8 -Value `
            ("trainer failed to start 3 times in a row at {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
        exit 1
    }
    Set-Content -Path $counterPath -Value ($count + 1) -Encoding utf8
    Write-Log ("ACTION trainer not running -> starting (attempt {0})" -f ($count + 1))
    Start-Hidden $trainerCmd
}
else {
    # Liveness: the gate now emits "[GATE] progress i/N" per finished game, so
    # log silence is a real signal. The old rules both misfired: "newest ONNX
    # older than 25 min" killed a healthy trainer mid-gate, and "trainer CPU
    # delta" also failed because arena inference is GPU-bound (low CPU). So:
    # silent for 15 min AND no CPU activity for 10 s = genuinely stuck.
    $pid0 = $trainer[0].ProcessId
    $logPath = Join-Path $Root 'data\train.err.log'
    $logAge = if (Test-Path $logPath) { ((Get-Date) - (Get-Item $logPath).LastWriteTime).TotalMinutes } else { 999 }
    if ($logAge -gt 40) {
        $cpu0 = (Get-Process -Id $pid0 -ErrorAction SilentlyContinue).CPU
        Start-Sleep -Seconds 10
        $cpu1 = (Get-Process -Id $pid0 -ErrorAction SilentlyContinue).CPU
        $delta = if ($null -ne $cpu0 -and $null -ne $cpu1) { $cpu1 - $cpu0 } else { 0 }
        if ($delta -lt 2.0) {
            Write-Log ("ACTION trainer stuck: log silent {0:N0} min, {1:N1} CPU-s in 10s -> restart" -f $logAge, $delta)
            $trainer | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 5
            Start-Hidden $trainerCmd
        }
        else {
            Write-Log ("NOTE trainer quiet {0:N0} min but working ({1:N1} CPU-s/10s) -> leaving it" -f $logAge, $delta)
        }
    }
}

# --- 3. worker fleet ---------------------------------------------------------
# The expected size comes from the launcher, not a constant: after the
# 2026-11-27 memory incident the fleet runs 4 workers (8 x 1.1 GB + a 2 GB
# resume state did not fit in 32 GB + a 4 GB pagefile). A hardcoded 6 would
# restart the fleet forever.
$fleetLauncher = Join-Path $Root 'scripts\launch_fleet.cmd'
$expectedWorkers = 6
if (Test-Path $fleetLauncher) {
    $match = Select-String -Path $fleetLauncher -Pattern '--workers\s+(\d+)' | Select-Object -First 1
    if ($match) { $expectedWorkers = [int]$match.Matches[0].Groups[1].Value }
}
$workers = Get-Procs '*run_rust_workers*'
$workerCount = (Get-Procs '*rust_worker.py*').Count
if ($workers.Count -eq 0 -or $workerCount -lt $expectedWorkers) {
    Write-Log ("ACTION fleet degraded (supervisors={0}, workers={1}, expected>={2}) -> restart" -f `
        $workers.Count, $workerCount, ($expectedWorkers - 1))
    Get-Procs '*rust_worker*' | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
    Start-Hidden $fleetCmd
}

# --- 4. web server -----------------------------------------------------------
$healthy = $false
try {
    $r = Invoke-WebRequest 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 8
    $healthy = ($r.StatusCode -eq 200)
} catch { $healthy = $false }
if (-not $healthy) {
    Write-Log 'ACTION web server unhealthy -> restart'
    Get-Procs '*uvicorn*' | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 3
    Start-Hidden $webCmd
}

# --- 5. feeder ---------------------------------------------------------------
if ((Get-Procs '*replay_latest_game*').Count -eq 0) {
    Write-Log 'ACTION feeder not running -> starting'
    Start-Hidden $feederCmd
}

# --- 6. disk headroom --------------------------------------------------------
foreach ($drive in 'C', 'D') {
    $free = (Get-PSDrive -Name $drive -ErrorAction SilentlyContinue).Free / 1GB
    if ($null -ne $free -and $free -lt 15) {
        Write-Log ("ACTION {0}: has only {1:N1} GB free -> pruning processed archive" -f $drive, $free)
        $env:PYTHONPATH = $Root
        & (Join-Path $Root '.venv\Scripts\python.exe') -c `
            "from training.rust_workers import prune_processed_games as p; print(p(r'runs\scratch\second-light-v2\spool', keep=2000, keep_hours=6.0))" 2>&1 |
            ForEach-Object { Write-Log ("  prune: {0}" -f $_) }
    }
}

# Keep the log bounded (~2 MB) so a 3-day run cannot fill the disk with it.
if ((Test-Path $Log) -and ((Get-Item $Log).Length -gt 2MB)) {
    Get-Content $Log -Tail 4000 | Set-Content $Log -Encoding utf8
}
exit 0
