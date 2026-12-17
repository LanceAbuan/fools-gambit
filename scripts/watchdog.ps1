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
$FeederStatePath = Join-Path $LogDir 'watchdog.feeder.json'
$FeederHeartbeatPath = Join-Path $LogDir 'train_log.jsonl.feeder_heartbeat.json'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log([string]$Message) {
    $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Add-Content -Path $Log -Value $line -Encoding utf8
    # Host stream only: Write-Output would become part of Invoke-WatchdogMain's
    # return value and turn every informational log line into a truthy alert.
    Write-Host $line
}

function Get-Procs([string]$Pattern, [string]$PathFragment = '') {
    # Scope matches to this repository's interpreter/root (with a path boundary
    # and case-insensitive comparison) so sibling checkouts sharing a prefix or
    # a python -c string that merely mentions the script name cannot be
    # adopted or killed by the watchdog. Optional PathFragment narrows matches
    # to one run (e.g. runs\scratch\<run-id>\) so old-run processes cannot mask
    # a newly started run.
    $rootPrefix = $Root.TrimEnd('\') + '\'
    $needle = if ($PathFragment) { $PathFragment.Replace('/', '\') } else { '' }
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Name -eq 'python.exe' -and
            $_.CommandLine -like $Pattern -and
            (
                ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) -or
                ($_.CommandLine -and $_.CommandLine.IndexOf($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)
            ) -and
            (
                -not $needle -or
                ($_.CommandLine -and ($_.CommandLine.Replace('/', '\')).IndexOf($needle, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)
            )
        })
}

function Get-ScopedProcs([string]$Pattern, [string]$RunId) {
    # Fail safe: without a valid run id, return nothing rather than matching
    # processes from every run (cleanup must never become global).
    if (-not $RunId) {
        return @()
    }
    return @(Get-Procs $Pattern ("runs\scratch\{0}\" -f $RunId))
}

function Test-RepoRootedProcess($Proc) {
    if (-not $Proc) { return $false }
    $rootPrefix = $Root.TrimEnd('\') + '\'
    $exe = [string]$Proc.ExecutablePath
    $cmd = [string]$Proc.CommandLine
    if ($exe -and $exe.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }
    if ($cmd -and $cmd.IndexOf($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
        return $true
    }
    return $false
}

function Test-RepoOwnedProcess([int]$ProcessId) {
    # Port owners may be uvicorn reload children; verify this repository owns
    # the process via executable/command-line root path, or a parent/child
    # relation to a repo-rooted process, before it is eligible to be killed.
    $proc = Get-CimInstance Win32_Process -Filter ("ProcessId = {0}" -f $ProcessId) -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    if (Test-RepoRootedProcess $proc) { return $true }
    $cmd = [string]$proc.CommandLine
    $name = [string]$proc.Name
    $looksLikeWeb = ($name -eq 'python.exe' -and $cmd -and (
        $cmd -match '(?i)uvicorn\s+server\.main:app' -or
        $cmd -match '(?i)scripts[\\/]serve\.py'
    ))
    if (-not $looksLikeWeb) { return $false }
    # Fallback: only accept an entrypoint-shaped python process when it is
    # linked by ancestry/descendant to a process rooted in this repo. An
    # arbitrary uvicorn server.main:app elsewhere on the box is not ours.
    $seen = @{}
    $currentParent = $proc.ParentProcessId
    for ($depth = 0; $depth -lt 8 -and $currentParent; $depth++) {
        $parentKey = [int]$currentParent
        if ($seen.ContainsKey($parentKey)) { break }
        $seen[$parentKey] = $true
        $parent = Get-CimInstance Win32_Process -Filter ("ProcessId = {0}" -f $parentKey) -ErrorAction SilentlyContinue
        if (-not $parent) { break }
        if (Test-RepoRootedProcess $parent) { return $true }
        $currentParent = $parent.ParentProcessId
    }
    $children = @(Get-CimInstance Win32_Process -Filter ("ParentProcessId = {0}" -f $ProcessId) -ErrorAction SilentlyContinue)
    foreach ($child in $children) {
        if (Test-RepoRootedProcess $child) { return $true }
    }
    return $false
}

function Write-TextAtomic([string]$Path, [string]$Text) {
    $dir = Split-Path -Parent $Path
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    $tmp = Join-Path $dir (".{0}.{1}.tmp" -f (Split-Path -Leaf $Path), ([guid]::NewGuid().ToString('N')))
    try {
        Set-Content -LiteralPath $tmp -Value $Text -Encoding utf8
        if (Test-Path -LiteralPath $Path) {
            $backup = "$tmp.bak"
            try {
                [System.IO.File]::Replace($tmp, $Path, $backup)
            }
            finally {
                if (Test-Path -LiteralPath $backup) {
                    Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
                }
            }
        }
        else {
            Move-Item -LiteralPath $tmp -Destination $Path -Force
        }
    }
    finally {
        if (Test-Path -LiteralPath $tmp) {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        }
    }
}

function Start-Hidden([string]$CmdPath, [string]$RunId = '') {
    $previousRunId = $env:FSG_RUN_ID
    if ($RunId) { $env:FSG_RUN_ID = $RunId }
    try {
        Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "`"$CmdPath`"" `
            -WorkingDirectory $Root -WindowStyle Hidden
    }
    finally {
        if ($null -eq $previousRunId) {
            Remove-Item Env:FSG_RUN_ID -ErrorAction SilentlyContinue
        }
        else {
            $env:FSG_RUN_ID = $previousRunId
        }
    }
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

function Save-WatchdogState([string]$RunId, [int]$StaleObservations, [int]$Iteration = 0, [bool]$IdentityReset = $false) {
    $payload = @{
        run_id = $RunId
        stale_observations = $StaleObservations
        iteration = $Iteration
        identity_reset = $IdentityReset
        updated_at = (Get-Date).ToString('o')
    } | ConvertTo-Json
    Write-TextAtomic $WatchdogStatePath $payload
}

function Clear-TrainerRunState([string]$Reason) {
    $counterPath = Join-Path $Root 'data\watchdog.restarts'
    if (Test-Path -LiteralPath $counterPath) {
        Remove-Item -LiteralPath $counterPath -Force -ErrorAction SilentlyContinue
        Write-Log ("trainer restart budget reset: {0}" -f $Reason)
    }
    $alertPath = Join-Path $LogDir 'ALERT_TRAINER'
    if (Test-Path -LiteralPath $alertPath) {
        Remove-Item -LiteralPath $alertPath -Force -ErrorAction SilentlyContinue
        Write-Log ("ALERT_TRAINER cleared: {0}" -f $Reason)
    }
}

function Save-FleetState([int]$DegradedObservations, [string]$RunId = '') {
    $payload = @{
        run_id = $RunId
        degraded_observations = $DegradedObservations
        updated_at = (Get-Date).ToString('o')
    } | ConvertTo-Json
    Write-TextAtomic $FleetStatePath $payload
}

function Save-FeederState([int]$Attempts, [int64]$LastStartEpoch, [int]$AliveObservations = 0, [string]$RunId = '') {
    $payload = @{
        run_id = $RunId
        attempts = $Attempts
        last_start_epoch = $LastStartEpoch
        alive_observations = $AliveObservations
        updated_at = (Get-Date).ToString('o')
    } | ConvertTo-Json
    Write-TextAtomic $FeederStatePath $payload
}

# Single-instance guard: Task Scheduler can overlap a slow run with the next
# tick. A second instance must not race the first one's restarts. An abandoned
# mutex means the previous owner died while holding it; WaitOne throws in that
# case, and we now own it.
$sha = [System.Security.Cryptography.SHA256]::Create()
try {
    $rootKey = [System.BitConverter]::ToString(
        $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Root.ToLowerInvariant()))
    ).Replace('-', '').Substring(0, 12)
}
finally {
    $sha.Dispose()
}
$mutexName = "Global\FoolsGambitWatchdog-$rootKey"
try {
    $mutex = New-Object System.Threading.Mutex($false, $mutexName)
}
catch {
    Write-Log ("WARN could not open global watchdog mutex ({0}); using session-local mutex" -f $_.Exception.Message)
    $mutex = New-Object System.Threading.Mutex($false, "Local\FoolsGambitWatchdog-$rootKey")
}
$mutexAcquired = $false
try {
    $mutexAcquired = $mutex.WaitOne(0)
}
catch [System.Threading.AbandonedMutexException] {
    $mutexAcquired = $true
}
if (-not $mutexAcquired) {
    Write-Output 'watchdog already running; exiting'
    $mutex.Dispose()
    exit 0
}

function Invoke-WatchdogMain {
$operatorAlert = $false
$runCompleted = $false
$trainerCmd = Join-Path $Root 'scripts\launch_trainer.cmd'
$fleetCmd   = Join-Path $Root 'scripts\launch_fleet.cmd'
$webCmd     = Join-Path $Root 'scripts\launch_web.cmd'
$feederCmd  = Join-Path $Root 'scripts\launch_feeder.cmd'

# Python self-play runs (the current night-v2 tuning) do not use the Rust
# worker fleet or its spool feeder; do not restart them for that run.
$activeHeartbeat = Read-JsonFile $HeartbeatPath
$activeRunId = if ($activeHeartbeat -and $activeHeartbeat.run_id) { [string]$activeHeartbeat.run_id } else { '' }
# A missing/corrupt heartbeat must not erase the run identity: fall back to
# the newest run.json / persisted watchdog state so per-run restart resets and
# fleet/feeder scoping still work.
if (-not $activeRunId) {
    $runMetaCandidates = @(Get-ChildItem -Path (Join-Path $Root 'runs\scratch\*\run.json') -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending)
    if ($runMetaCandidates.Count -gt 0) {
        $activeRunId = Split-Path -Leaf (Split-Path -Parent $runMetaCandidates[0].FullName)
    }
}
if (-not $activeRunId) {
    $storedStateForRun = Read-JsonFile $WatchdogStatePath
    if ($storedStateForRun -and $storedStateForRun.run_id) {
        $activeRunId = [string]$storedStateForRun.run_id
    }
}
$selfplayBackend = ''
if ($activeRunId) {
    $activeRunMeta = Read-JsonFile (Join-Path $Root ("runs\scratch\{0}\run.json" -f $activeRunId))
    if ($activeRunMeta -and $activeRunMeta.effective_profile -and $activeRunMeta.effective_profile.selfplay_backend) {
        $selfplayBackend = [string]$activeRunMeta.effective_profile.selfplay_backend
    }
}
$useRustFleet = ($selfplayBackend -eq 'rust_workers')

# Fleet/feeder state is per-run. On a run change stop that old run's fleet and
# feeder (scoped by its run path) and reset the per-run counters.
$priorFleetState = Read-JsonFile $FleetStatePath
$priorFleetRunId = if ($priorFleetState -and $priorFleetState.run_id) { [string]$priorFleetState.run_id } else { '' }
if ($priorFleetRunId -and $activeRunId -and ($priorFleetRunId -ne $activeRunId)) {
    Write-Log ("NOTE fleet run changed {0} -> {1} -> stopping old fleet processes" -f $priorFleetRunId, $activeRunId)
    @(
        @(Get-ScopedProcs '*run_rust_workers*' $priorFleetRunId) +
        @(Get-ScopedProcs '*rust_worker.py*' $priorFleetRunId)
    ) | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Save-FleetState 0 $activeRunId
}
$priorFeederState = Read-JsonFile $FeederStatePath
$priorFeederRunId = if ($priorFeederState -and $priorFeederState.run_id) { [string]$priorFeederState.run_id } else { '' }
if ($priorFeederRunId -and $activeRunId -and ($priorFeederRunId -ne $activeRunId)) {
    Write-Log ("NOTE feeder run changed {0} -> {1} -> stopping old feeder process" -f $priorFeederRunId, $activeRunId)
    @(Get-ScopedProcs '*replay_latest_game*' $priorFeederRunId) |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Save-FeederState 0 0 0 $activeRunId
}

# --- 1/2. trainer ------------------------------------------------------------
# The current launcher runs scripts/launch_night.py; keep matching the legacy
# scripts/train.py entrypoint too so either can be supervised. Require the
# scripts\ path segment so scripts\bench_train.py cannot be adopted/killed as
# the trainer.
$trainer = @(
    @(Get-Procs '*scripts\launch_night.py*') +
    @(Get-Procs '*scripts/launch_night.py*') +
    @(Get-Procs '*scripts\train.py*') +
    @(Get-Procs '*scripts/train.py*')
)
if ($trainer.Count -eq 0) {
    $lastHeartbeat = Read-JsonFile $HeartbeatPath
    if ($lastHeartbeat -and $lastHeartbeat.stage -eq "done") {
        $runCompleted = $true
        # A completed run is not a crash: clear stale per-run restart budget
        # and any old alert so the next run starts with a full allowance.
        Clear-TrainerRunState 'trainer run completed'
        if ($activeRunId) {
            Save-WatchdogState $activeRunId 0 0
        }
        Write-Log ("NOTE trainer run {0} completed (iteration {1}); not restarting" -f `
            $lastHeartbeat.run_id, $lastHeartbeat.iteration)
    }
    else {
        # Crash-loop guard: a trainer that cannot START (bad import, unreadable
        # state) used to be restarted every 5 minutes forever, always exiting 0.
        # The counter is cleared ONLY by real forward progress (an advanced
        # heartbeat iteration below), never by log-file mtime: a crashing
        # process writes logs too, and treating that as progress made the guard
        # ineffective.
        $priorState = Read-JsonFile $WatchdogStatePath
        $priorStateRunId = if ($priorState -and $priorState.run_id) { [string]$priorState.run_id } else { '' }
        $missingRunId = if ($lastHeartbeat -and $lastHeartbeat.run_id) {
            [string]$lastHeartbeat.run_id
        }
        elseif ($activeRunId) { $activeRunId }
        else { $priorStateRunId }
        if ($missingRunId -and (-not $priorState -or -not $priorStateRunId -or ($priorStateRunId -ne $missingRunId))) {
            $resetReason = if ($priorStateRunId) {
                "run changed {0} -> {1}" -f $priorStateRunId, $missingRunId
            }
            else {
                "watchdog state missing/corrupt for run {0}" -f $missingRunId
            }
            Clear-TrainerRunState $resetReason
            Save-WatchdogState $missingRunId 0 0
        }
        elseif (-not $missingRunId) {
            # No run identity anywhere: clear a previous run's stale shared
            # restart budget/alert once (persist a marker so repeated ticks
            # still enforce the crash-loop counter), never wedge forever.
            $identityResetDone = $false
            if ($priorState -and ($priorState.PSObject.Properties.Name -contains 'identity_reset')) {
                $identityResetDone = [bool]$priorState.identity_reset
            }
            if (-not $identityResetDone) {
                Clear-TrainerRunState 'trainer run identity missing/corrupt'
                Save-WatchdogState '' 0 0 $true
            }
        }
        $counterPath = Join-Path $Root 'data\watchdog.restarts'
        $count = 0
        if (Test-Path $counterPath) {
            $count = [int]((Get-Content $counterPath -Raw -ErrorAction SilentlyContinue) -replace '\D', '')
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
            Start-Hidden $trainerCmd $missingRunId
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
    $stateRunId = if ($state -and $state.run_id) { [string]$state.run_id } else { '' }
    $staleObservations = if ($state -and $state.stale_observations) {
        [int]$state.stale_observations
    }
    else { 0 }
    $savedIteration = if ($state -and $state.iteration) { [int]$state.iteration } else { 0 }
    $runId = if ($heartbeat -and $heartbeat.run_id) { [string]$heartbeat.run_id } else { $activeRunId }
    if ($runId -and (-not $state -or -not $stateRunId -or ($stateRunId -ne $runId))) {
        $staleObservations = 0
        $savedIteration = 0
        $resetReason = if ($stateRunId) {
            "run changed {0} -> {1}" -f $stateRunId, $runId
        }
        else {
            "watchdog state missing/corrupt for run {0}" -f $runId
        }
        Clear-TrainerRunState $resetReason
        Save-WatchdogState $runId 0 0
    }

    if ($heartbeat -and $heartbeat.ts) {
        # The background heartbeat thread refreshes `ts` every minute so a live
        # process is easy to see, but that must not mask a wedged main thread.
        # Prefer `progress_ts` (updated by real game/train/gate progress) and
        # fall back to `ts` for heartbeats written before progress tracking.
        $progressTs = if ($null -ne $heartbeat.progress_ts) {
            [int64]$heartbeat.progress_ts
        }
        else {
            [int64]$heartbeat.ts
        }
        # A stage transition is real main-thread progress too; during a
        # collect wait progress_ts intentionally stays put while stage_ts marks
        # when the bounded wait began. Background beats keep stage_ts fixed.
        $stageTs = if ($null -ne $heartbeat.stage_ts) {
            [int64]$heartbeat.stage_ts
        }
        else {
            $progressTs
        }
        $anchorTs = [int64]([Math]::Max([int64]$progressTs, [int64]$stageTs))
        $heartbeatTime = [DateTimeOffset]::FromUnixTimeSeconds($anchorTs).LocalDateTime
        $heartbeatAge = ((Get-Date) - $heartbeatTime).TotalMinutes
        $currentIteration = if ($heartbeat.iteration) { [int]$heartbeat.iteration } else { 0 }
        # A collect stage may legitimately block for spool_timeout_s without
        # progress_ts moving (e.g. rust workers busy). Allow that bounded wait
        # plus a small grace, but never reset the clock across starved retries:
        # progress_ts stays old, so endless starvation still becomes stale.
        $staleLimitMinutes = 5.0
        if ($heartbeat.stage -eq 'collect' -and $null -ne $heartbeat.collect_timeout_s) {
            $collectTimeout = 0.0
            try { $collectTimeout = [double]$heartbeat.collect_timeout_s } catch { $collectTimeout = 0.0 }
            if ($collectTimeout -gt 0) {
                $staleLimitMinutes = [Math]::Max($staleLimitMinutes, ($collectTimeout + 300.0) / 60.0)
            }
        }
        if ($heartbeatAge -le $staleLimitMinutes) {
            # Only genuine forward progress clears the crash-loop budget. A
            # process that starts, writes one heartbeat, then dies must still
            # exhaust its restart budget.
            if ($currentIteration -gt $savedIteration) {
                $savedIteration = $currentIteration
                Clear-TrainerRunState 'trainer advanced an iteration'
            }
            Save-WatchdogState $runId 0 $savedIteration
            Write-Log ("NOTE trainer heartbeat fresh ({0:N1} min, stage={1}, iter={2}, limit={3:N1} min) -> leaving it" -f `
                $heartbeatAge, $heartbeat.stage, $heartbeat.iteration, $staleLimitMinutes)
        }
        else {
            $staleObservations += 1
            Save-WatchdogState $runId $staleObservations $savedIteration
            if ($staleObservations -ge 2) {
                $counterPath = Join-Path $Root 'data\watchdog.restarts'
                $restartCount = 0
                if (Test-Path $counterPath) {
                    $restartCount = [int]((Get-Content $counterPath -Raw -ErrorAction SilentlyContinue) -replace '\D', '')
                }
                if ($restartCount -ge 3) {
                    Write-Log ("ACTION trainer heartbeat stale {0:N0} min (stage={1}, iter={2}) -> NOT restarting (restart budget exhausted)" -f `
                        $heartbeatAge, $heartbeat.stage, $heartbeat.iteration)
                    Set-Content -Path (Join-Path $Root 'data\ALERT_TRAINER') -Encoding utf8 -Value `
                        ("trainer wedged 3 times in a row at {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
                    $operatorAlert = $true
                }
                else {
                    Set-Content -Path $counterPath -Value ($restartCount + 1) -Encoding utf8
                    Write-Log ("ACTION trainer heartbeat stale {0:N0} min (stage={1}, iter={2}) for {3} observations -> restart (attempt {4})" -f `
                        $heartbeatAge, $heartbeat.stage, $heartbeat.iteration, $staleObservations, ($restartCount + 1))
                    $trainer | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                    Start-Sleep -Seconds 5
                    Start-Hidden $trainerCmd $runId
                }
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
                $counterPath = Join-Path $Root 'data\watchdog.restarts'
                $restartCount = 0
                if (Test-Path $counterPath) {
                    $restartCount = [int]((Get-Content $counterPath -Raw -ErrorAction SilentlyContinue) -replace '\D', '')
                }
                if ($restartCount -ge 3) {
                    Write-Log ("ACTION trainer stuck: log silent {0:N0} min, {1:N1} CPU-s in 10s -> NOT restarting (restart budget exhausted)" -f $logAge, $delta)
                    Set-Content -Path (Join-Path $Root 'data\ALERT_TRAINER') -Encoding utf8 -Value `
                        ("trainer stuck 3 times in a row at {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
                    $operatorAlert = $true
                }
                else {
                    Set-Content -Path $counterPath -Value ($restartCount + 1) -Encoding utf8
                    Write-Log ("ACTION trainer stuck: log silent {0:N0} min, {1:N1} CPU-s in 10s -> restart (attempt {2})" -f $logAge, $delta, ($restartCount + 1))
                    $trainer | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                    Start-Sleep -Seconds 5
                    Start-Hidden $trainerCmd $runId
                }
            }
            else {
                Write-Log ("NOTE trainer quiet {0:N0} min but working ({1:N1} CPU-s/10s) -> leaving it" -f $logAge, $delta)
            }
        }
    }
}

# Consume supervisor alerts. ALERT_FLEET means a slot exhausted its restart
# budget; surface it once, clear it, and require operator attention. Runs
# even after the trainer completed or on a python-backend run so an alert is
# never stranded.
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

# A completed run owns no fleet/feeder processes or per-run retry state.
if ($runCompleted) {
    if (-not $activeRunId) {
        Write-Log 'WARN trainer run completed but active run id is missing/corrupt; skipping fleet/feeder cleanup (fail safe)'
    }
    else {
        $completedFleet = @(
            @(Get-ScopedProcs '*run_rust_workers*' $activeRunId) +
            @(Get-ScopedProcs '*rust_worker.py*' $activeRunId)
        )
        if ($completedFleet.Count -gt 0) {
            Write-Log ("ACTION trainer run {0} completed -> stopping {1} fleet process(es)" -f `
                $activeRunId, $completedFleet.Count)
            $completedFleet | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        }
        $completedFeeder = @(Get-ScopedProcs '*replay_latest_game*' $activeRunId)
        if ($completedFeeder.Count -gt 0) {
            Write-Log ("ACTION trainer run {0} completed -> stopping {1} feeder process(es)" -f `
                $activeRunId, $completedFeeder.Count)
            $completedFeeder | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        }
        Save-FleetState 0 $activeRunId
        Save-FeederState 0 0 0 $activeRunId
    }
}

# --- 3. worker fleet ---------------------------------------------------------
if ($useRustFleet -and -not $runCompleted) {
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

$workers = @(Get-ScopedProcs '*run_rust_workers*' $activeRunId)
$workerCount = @(Get-ScopedProcs '*rust_worker.py*' $activeRunId).Count
$fleetDegraded = ($workers.Count -eq 0 -or $workerCount -lt $expectedWorkers)
$fleetState = Read-JsonFile $FleetStatePath
$fleetStateRunId = if ($fleetState -and $fleetState.run_id) { [string]$fleetState.run_id } else { '' }
$degradedObservations = 0
if ($fleetState -and $fleetStateRunId -eq $activeRunId -and $fleetState.degraded_observations) {
    $degradedObservations = [int]$fleetState.degraded_observations
}
if ($fleetDegraded) {
    $degradedObservations += 1
    Save-FleetState $degradedObservations $activeRunId
    if ($degradedObservations -ge 2) {
        Write-Log ("ACTION fleet degraded (supervisors={0}, workers={1}, expected>={2}) for {3} observations -> restart" -f `
            $workers.Count, $workerCount, $expectedWorkers, $degradedObservations)
        @(
            @(Get-ScopedProcs '*run_rust_workers*' $activeRunId) +
            @(Get-ScopedProcs '*rust_worker.py*' $activeRunId)
        ) | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 5
        Start-Hidden $fleetCmd $activeRunId
        Save-FleetState 0 $activeRunId
    }
    else {
        Write-Log ("NOTE fleet degraded (supervisors={0}, workers={1}, expected>={2}); observation {3}/2 -> waiting" -f `
            $workers.Count, $workerCount, $expectedWorkers, $degradedObservations)
    }
}
elseif ($degradedObservations -ne 0 -or $fleetStateRunId -ne $activeRunId) {
    Save-FleetState 0 $activeRunId
}
}

# --- 4. web server -----------------------------------------------------------
# Restart decisions use the process-liveness endpoint. /api/health and
# /api/health/ready also fold in DB/disk/champion state, which a web restart
# cannot repair; treating those as liveness caused pointless restart loops.
$healthy = $false
try {
    $r = Invoke-WebRequest 'http://127.0.0.1:8000/api/health/live' -UseBasicParsing -TimeoutSec 8
    $body = $r.Content | ConvertFrom-Json
    $healthy = ($r.StatusCode -eq 200 -and $body.ok -eq $true)
}
catch { $healthy = $false }
if (-not $healthy) {
    Write-Log 'ACTION web server unhealthy -> restart'
    $webPids = @{}
    foreach ($webProc in (@(Get-Procs '*uvicorn*') + @(Get-Procs '*serve.py*'))) {
        $webPids[[int]$webProc.ProcessId] = $true
    }
    # uvicorn --reload spawns multiprocessing children (`-c spawn_main`) that
    # no longer match *uvicorn*: kill each root's process tree and the port
    # owner so an orphaned reloader child cannot keep holding :8000.
    try {
        foreach ($conn in @(Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) {
            if (-not $conn.OwningProcess) { continue }
            $ownerPid = [int]$conn.OwningProcess
            if ($webPids.ContainsKey($ownerPid)) { continue }
            if (Test-RepoOwnedProcess $ownerPid) {
                $webPids[$ownerPid] = $true
            }
            else {
                $owner = Get-CimInstance Win32_Process -Filter ("ProcessId = {0}" -f $ownerPid) -ErrorAction SilentlyContinue
                $ownerName = if ($owner -and $owner.Name) { [string]$owner.Name } else { 'unknown' }
                Write-Log ("NOTE web port 8000 listener PID {0} ({1}) is not a repo-owned process; not killing" -f $ownerPid, $ownerName)
            }
        }
    }
    catch { }
    foreach ($webPid in @($webPids.Keys)) {
        & taskkill.exe /PID $webPid /T /F 2>$null | Out-Null
        Stop-Process -Id $webPid -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 3
    Start-Hidden $webCmd
}

# --- 5. feeder ---------------------------------------------------------------
if ($useRustFleet -and -not $runCompleted) {
    $feederState = Read-JsonFile $FeederStatePath
    $feederStateRunId = if ($feederState -and $feederState.run_id) { [string]$feederState.run_id } else { '' }
    $feederAttempts = 0
    $feederLastStart = 0
    $feederAlive = 0
    if ($feederState -and $feederStateRunId -eq $activeRunId) {
        if ($feederState.attempts) {
            $feederAttempts = [int]$feederState.attempts
        }
        if ($feederState.last_start_epoch) {
            $feederLastStart = [int64]$feederState.last_start_epoch
        }
        if ($null -ne $feederState.alive_observations) {
            $feederAlive = [int]$feederState.alive_observations
        }
    }
    $feederProcs = @(Get-ScopedProcs '*replay_latest_game*' $activeRunId)
    if ($feederProcs.Count -eq 0) {
        $nowEpoch = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        $backoffSeconds = [int][Math]::Min(3600, 300 * [Math]::Pow(2, [Math]::Min($feederAttempts, 4)))
        if ($feederLastStart -gt 0 -and ($nowEpoch - $feederLastStart) -lt $backoffSeconds) {
            Write-Log ("NOTE feeder missing; backing off ({0}s since last start, next attempt >= {1}s)" -f `
                ($nowEpoch - $feederLastStart), $backoffSeconds)
        }
        else {
            $nextAttempt = $feederAttempts + 1
            Save-FeederState $nextAttempt $nowEpoch 0 $activeRunId
            Write-Log ("ACTION feeder not running -> starting (attempt {0})" -f $nextAttempt)
            Start-Hidden $feederCmd $activeRunId
        }
    }
    else {
        $nowEpoch = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        $lastActivityEpoch = 0
        if (Test-Path -LiteralPath $FeederHeartbeatPath) {
            $beat = Read-JsonFile $FeederHeartbeatPath
            if ($beat -and ([string]$beat.run_id -eq $activeRunId)) {
                if ($null -ne $beat.updated_at) {
                    try { $lastActivityEpoch = [int64][Math]::Floor([double]$beat.updated_at) } catch { $lastActivityEpoch = 0 }
                }
                if ($lastActivityEpoch -le 0) {
                    try {
                        $lastActivityEpoch = [int64]([DateTimeOffset]::new(
                            (Get-Item -LiteralPath $FeederHeartbeatPath).LastWriteTimeUtc
                        )).ToUnixTimeSeconds()
                    }
                    catch { $lastActivityEpoch = 0 }
                }
            }
        }
        if ($lastActivityEpoch -le 0) {
            $cursorPath = Join-Path $LogDir 'train_log.jsonl.feeder_cursor.json'
            if (Test-Path -LiteralPath $cursorPath) {
                $cursor = Read-JsonFile $cursorPath
                if ($cursor -and ([string]$cursor.run_id -eq $activeRunId)) {
                    try {
                        $lastActivityEpoch = [int64]([DateTimeOffset]::new(
                            (Get-Item -LiteralPath $cursorPath).LastWriteTimeUtc
                        )).ToUnixTimeSeconds()
                    }
                    catch { $lastActivityEpoch = 0 }
                }
            }
        }
        if ($lastActivityEpoch -le 0) {
            $lastActivityEpoch = if ($feederLastStart -gt 0) { $feederLastStart } else { $nowEpoch }
        }
        $feederIdleSeconds = $nowEpoch - $lastActivityEpoch
        $feederRunningSeconds = if ($feederLastStart -gt 0) { $nowEpoch - $feederLastStart } else { $feederIdleSeconds }
        $feederStaleLimitSeconds = 600
        if ($feederIdleSeconds -gt $feederStaleLimitSeconds -and $feederRunningSeconds -gt 60) {
            $feederPids = ($feederProcs | ForEach-Object { $_.ProcessId }) -join ','
            Write-Log ("ACTION feeder alive (pid(s) {0}) but no progress for {1}s (limit {2}s) -> restarting" -f `
                $feederPids, $feederIdleSeconds, $feederStaleLimitSeconds)
            $feederProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 3
            $nextAttempt = $feederAttempts + 1
            Save-FeederState $nextAttempt $nowEpoch 0 $activeRunId
            Start-Hidden $feederCmd $activeRunId
        }
        else {
            $nextAlive = $feederAlive + 1
            if ($nextAlive -ge 2) {
                if ($feederAttempts -ne 0 -or $feederAlive -ne 0 -or $feederStateRunId -ne $activeRunId) {
                    Save-FeederState 0 0 0 $activeRunId
                }
            }
            else {
                Save-FeederState $feederAttempts $feederLastStart $nextAlive $activeRunId
            }
        }
    }
}

# --- 6. disk headroom --------------------------------------------------------
# Prune only spools that actually live on the low drive. The old loop pruned a
# hardcoded D: run path even when C: was the low disk (freeing the wrong
# volume), and missed every other run id.
$rootDrive = (Get-Item $Root).PSDrive.Name
foreach ($drive in (Get-PSDrive -PSProvider FileSystem -ErrorAction SilentlyContinue)) {
    if ($null -eq $drive.Free) { continue }
    $free = $drive.Free / 1GB
    if ($free -ge 15) { continue }
    if ($drive.Name -ne $rootDrive) {
        Write-Log ("NOTE {0}: has only {1:N1} GB free, but run spools live on {2}:; not pruning" -f `
            $drive.Name, $free, $rootDrive)
        continue
    }
    $spools = @(Get-ChildItem -Path (Join-Path $Root 'runs\*\*\spool') -Directory -ErrorAction SilentlyContinue)
    if ($spools.Count -eq 0) {
        Write-Log ("NOTE {0}: has only {1:N1} GB free; no run spools found to prune" -f `
            $drive.Name, $free)
        continue
    }
    foreach ($spool in $spools) {
        Write-Log ("ACTION {0}: has only {1:N1} GB free -> pruning {2}" -f `
            $drive.Name, $free, $spool.FullName)
        $env:PYTHONPATH = $Root
        & (Join-Path $Root '.venv\Scripts\python.exe') -c `
            "import sys; from training.rust_workers import prune_processed_games as p; print(p(sys.argv[1], keep=2000, keep_hours=6.0))" `
            $spool.FullName 2>&1 |
            ForEach-Object { Write-Log ("  prune: {0}" -f $_) }
        if ($LASTEXITCODE -ne 0) {
            Write-Log ("WARN prune failed for {0}" -f $spool.FullName)
        }
    }
}

# Keep the log bounded (~2 MB) so a 3-day run cannot fill the disk with it.
# Rotate through a sibling temp file so a crash mid-rotation cannot truncate
# the live log.
if ((Test-Path $Log) -and ((Get-Item $Log).Length -gt 2MB)) {
    $tmpLog = "$Log.tmp"
    try {
        Get-Content -LiteralPath $Log -Tail 4000 | Set-Content -LiteralPath $tmpLog -Encoding utf8
        Move-Item -LiteralPath $tmpLog -Destination $Log -Force
    }
    catch {
        Write-Log ("WARN log rotation failed: {0}" -f $_.Exception.Message)
        Remove-Item -LiteralPath $tmpLog -Force -ErrorAction SilentlyContinue
    }
}

return $operatorAlert
}

$alert = $false
try {
    $alert = Invoke-WatchdogMain
}
catch {
    Write-Log ("watchdog ERROR: {0}" -f $_.Exception.Message)
    $alert = $true
}
finally {
    if ($mutexAcquired) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
if ($alert) { exit 1 }
exit 0
