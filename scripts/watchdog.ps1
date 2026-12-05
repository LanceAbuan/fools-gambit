<#
.SYNOPSIS
    Fool's Gambit training watchdog: keep trainer + fleet + web + feeder alive.

.DESCRIPTION
    Runs every 5 minutes from Task Scheduler (and is safe to run by hand). A
    named mutex prevents overlapping instances. It only acts when something is
    actually wrong, appends one line per event to data\watchdog.log, and never
    touches runs/ contents.

    Checks, in order:
      1. trainer process            -> restart via scripts\launch_trainer.cmd
      2. trainer liveness           -> heartbeat/state advancement, not CPU time
      3. worker fleet (expected)    -> restart via scripts\launch_fleet.cmd
      4. web /api/health on :8000   -> require the JSON `ok` field
      5. feeder process             -> restart via scripts\launch_feeder.cmd
      6. disk headroom (>= 15 GB)   -> prune the processed-game archive

    Exit code is non-zero only when operator intervention is required (the
    trainer exhausted its restart budget); ordinary recovery actions exit 0.
#>
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root 'data'
$Log = Join-Path $LogDir 'watchdog.log'
$HeartbeatPath = Join-Path $LogDir 'trainer_heartbeat.json'
$WatchdogStatePath = Join-Path $LogDir 'watchdog.state.json'
$FleetStatePath = Join-Path $LogDir 'watchdog.fleet.json'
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

function Read-JsonFile([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    try {
        return (Get-Content $Path -Raw -ErrorAction Stop | ConvertFrom-Json)
    }
    catch {
        return $null
    }
}

function Save-WatchdogState([string]$RunId, [int]$StaleObservations, [int]$Iteration = 0) {
    @{
        run_id = $RunId
        stale_observations = $StaleObservations
        iteration = $Iteration
        updated_at = (Get-Date).ToString('o')
    } | ConvertTo-Json | Set-Content -Path $WatchdogStatePath -Encoding utf8
}

function Save-FleetState([int]$DegradedObservations) {
    @{
        degraded_observations = $DegradedObservations
        updated_at = (Get-Date).ToString('o')
    } | ConvertTo-Json | Set-Content -Path $FleetStatePath -Encoding utf8
}

# Single-instance guard: Task Scheduler can overlap a slow run with the next
# tick. A second instance must not race the first one's restarts.
$mutex = New-Object System.Threading.Mutex($false, 'Local\FoolsGambitWatchdog')
if (-not $mutex.WaitOne(0)) {
    Write-Output 'watchdog already running; exiting'
    exit 0
}

$operatorAlert = $false
$trainerCmd = Join-Path $Root 'scripts\launch_trainer.cmd'
$fleetCmd   = Join-Path $Root 'scripts\launch_fleet.cmd'
$webCmd     = Join-Path $Root 'scripts\launch_web.cmd'
$feederCmd  = Join-Path $Root 'scripts\launch_feeder.cmd'

# --- 1/2. trainer ------------------------------------------------------------
$trainer = Get-Procs '*train.py*'
if ($trainer.Count -eq 0) {
    $lastHeartbeat = Read-JsonFile $HeartbeatPath
    if ($lastHeartbeat -and $lastHeartbeat.stage -eq "done") {
        Write-Log ("NOTE trainer run {0} completed (iteration {1}); not restarting" -f `
            $lastHeartbeat.run_id, $lastHeartbeat.iteration)
    }
    else {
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
            $operatorAlert = $true
        }
        else {
            Set-Content -Path $counterPath -Value ($count + 1) -Encoding utf8
            Write-Log ("ACTION trainer not running -> starting (attempt {0})" -f ($count + 1))
            Start-Hidden $trainerCmd
        }
    }
}
else {
    # Liveness: the trainer writes an explicit heartbeat at stage boundaries
    # and after every arena game. A fresh heartbeat is proof of progress even
    # when the process is GPU-bound and CPU time is near zero. Require two
    # consecutive stale observations before restarting.
    $heartbeat = Read-JsonFile $HeartbeatPath
    $state = Read-JsonFile $WatchdogStatePath
    $staleObservations = if ($state -and $state.stale_observations) {
        [int]$state.stale_observations
    }
    else { 0 }
    $savedIteration = if ($state -and $state.iteration) { [int]$state.iteration } else { 0 }
    $runId = if ($heartbeat -and $heartbeat.run_id) { [string]$heartbeat.run_id } else { '' }
    if ($state -and [string]$state.run_id -ne $runId) {
        $staleObservations = 0
        $savedIteration = 0
    }

    if ($heartbeat -and $heartbeat.ts) {
        $heartbeatTime = [DateTimeOffset]::FromUnixTimeSeconds([int64]$heartbeat.ts).LocalDateTime
        $heartbeatAge = ((Get-Date) - $heartbeatTime).TotalMinutes
        $currentIteration = if ($heartbeat.iteration) { [int]$heartbeat.iteration } else { 0 }
        if ($heartbeatAge -le 5) {
            # Only genuine forward progress clears the crash-loop budget. A
            # process that starts, writes one heartbeat, then dies must still
            # exhaust its restart budget.
            if ($currentIteration -gt $savedIteration) {
                $savedIteration = $currentIteration
                $alertTrainer = Join-Path $LogDir 'ALERT_TRAINER'
                if (Test-Path $alertTrainer) {
                    Remove-Item $alertTrainer -Force -ErrorAction SilentlyContinue
                    Write-Log 'ALERT_TRAINER cleared: trainer advanced an iteration'
                }
                $restartCounter = Join-Path $LogDir 'watchdog.restarts'
                if (Test-Path $restartCounter) {
                    Remove-Item $restartCounter -Force -ErrorAction SilentlyContinue
                }
            }
            Save-WatchdogState $runId 0 $savedIteration
            Write-Log ("NOTE trainer heartbeat fresh ({0:N1} min, stage={1}, iter={2}) -> leaving it" -f `
                $heartbeatAge, $heartbeat.stage, $heartbeat.iteration)
        }
        else {
            $staleObservations += 1
            Save-WatchdogState $runId $staleObservations $savedIteration
            if ($staleObservations -ge 2) {
                Write-Log ("ACTION trainer heartbeat stale {0:N0} min (stage={1}, iter={2}) for {3} observations -> restart" -f `
                    $heartbeatAge, $heartbeat.stage, $heartbeat.iteration, $staleObservations)
                $trainer | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                Start-Sleep -Seconds 5
                Start-Hidden $trainerCmd
                Save-WatchdogState $runId 0 $savedIteration
            }
            else {
                Write-Log ("NOTE trainer heartbeat stale {0:N0} min (observation {1}/2) -> waiting" -f `
                    $heartbeatAge, $staleObservations)
            }
        }
    }
    else {
        # Backward-compatible fallback for a trainer that predates heartbeats:
        # log silence + no CPU activity. Kept only when no heartbeat exists.
        $logPath = Join-Path $Root 'data\train.err.log'
        $logAge = if (Test-Path $logPath) {
            ((Get-Date) - (Get-Item $logPath).LastWriteTime).TotalMinutes
        }
        else { 999 }
        if ($logAge -gt 40) {
            $pid0 = $trainer[0].ProcessId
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
# Consume supervisor alerts. ALERT_FLEET means a slot exhausted its restart
# budget; surface it once, clear it, and require operator attention.
# Alerts live beside the regime dir (parent of <run>/spool), or in data/.
# Use bounded wildcard paths rather than recursing through millions of spool
# files on a large run.
$alertPaths = @(
    (Join-Path $Root 'runs\*\ALERT_FLEET'),
    (Join-Path $Root 'data\ALERT_FLEET')
)
$alertFiles = Get-ChildItem -Path $alertPaths -File -ErrorAction SilentlyContinue
if ($alertFiles) {
    $alertFiles |
        ForEach-Object {
            $content = [string](Get-Content $_.FullName -Raw -ErrorAction SilentlyContinue)
            Write-Log ("ALERT_FLEET consumed: {0}" -f ($content.Trim()))
            Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue
            $operatorAlert = $true
        }
}

$workers = Get-Procs '*run_rust_workers*'
$workerCount = (Get-Procs '*rust_worker.py*').Count
$fleetDegraded = ($workers.Count -eq 0 -or $workerCount -lt $expectedWorkers)
$fleetState = Read-JsonFile $FleetStatePath
$degradedObservations = if ($fleetState -and $fleetState.degraded_observations) {
    [int]$fleetState.degraded_observations
}
else { 0 }
if ($fleetDegraded) {
    $degradedObservations += 1
    Save-FleetState $degradedObservations
    if ($degradedObservations -ge 2) {
        Write-Log ("ACTION fleet degraded (supervisors={0}, workers={1}, expected>={2}) for {3} observations -> restart" -f `
            $workers.Count, $workerCount, $expectedWorkers, $degradedObservations)
        Get-Procs '*rust_worker*' | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 5
        Start-Hidden $fleetCmd
        Save-FleetState 0
    }
    else {
        Write-Log ("NOTE fleet degraded (supervisors={0}, workers={1}, expected>={2}); observation {3}/2 -> waiting" -f `
            $workers.Count, $workerCount, $expectedWorkers, $degradedObservations)
    }
}
elseif ($degradedObservations -ne 0) {
    Save-FleetState 0
}

# --- 4. web server -----------------------------------------------------------
$healthy = $false
try {
    $r = Invoke-WebRequest 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 8
    $body = $r.Content | ConvertFrom-Json
    $healthy = ($r.StatusCode -eq 200 -and $body.ok -eq $true)
}
catch { $healthy = $false }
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

$mutex.ReleaseMutex()
$mutex.Dispose()
if ($operatorAlert) { exit 1 }
exit 0