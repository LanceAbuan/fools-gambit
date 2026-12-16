<#
.SYNOPSIS
    Off-drive backup of the run's irreplaceable files.

.DESCRIPTION
    Everything that matters lives on D:. This copies the champion pointers, the
    newest resume states, a rolling window of checkpoints, the arena ledger, and
    a consistent SQLite snapshot of data/gambit.db to a second drive, verifies
    the copies, and writes a manifest. A missing destination, copy failure, or
    hash mismatch is a hard failure (non-zero exit), never a false success.

    Registered as the scheduled task ``FoolsGambitBackup`` (daily). Read-only
    with respect to the run: it never deletes or moves anything under runs/.
#>
param(
    [string]$RunId = 'night-v2-2026-12-09d',
    [string]$Destination = 'E:\foolsgambit-backup',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('RunId') -and $env:FSG_RUN_ID) { $RunId = $env:FSG_RUN_ID }
$Root = Split-Path -Parent $PSScriptRoot
$Run = Join-Path $Root ("runs\scratch\{0}" -f $RunId)
$Dest = $Destination
$Log = Join-Path $Root 'data\backup.log'
$LogDir = Split-Path -Parent $Log
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
}

function Write-Log([string]$Message) {
    $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Add-Content -Path $Log -Value $line -Encoding utf8
    # Host stream only: Write-Output would leak log strings into function
    # return values (e.g. Copy-Verified's DryRun manifest entry).
    Write-Host $line
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLower()
}

function Move-Atomic([string]$Source, [string]$Target) {
    # Same-volume atomic replacement: readers see either the old complete file
    # or the new complete file, never a partially written one.
    if (Test-Path $Target) {
        [System.IO.File]::Replace($Source, $Target, $null)
    }
    else {
        [System.IO.File]::Move($Source, $Target)
    }
}

function Copy-Verified([string]$Source, [string]$Target) {
    if (-not (Test-Path $Source)) {
        throw ("selected backup source disappeared before copy: {0}" -f $Source)
    }
    if ($DryRun) {
        Write-Log ("DRYRUN copy {0} -> {1}" -f $Source, $Target)
        return @{ name = Split-Path $Target -Leaf; source = $Source; dry_run = $true }
    }
    $targetDir = Split-Path -Parent $Target
    $tempName = ".{0}.{1}.tmp" -f ([IO.Path]::GetFileName($Target)), ([guid]::NewGuid().ToString('N'))
    $temp = Join-Path $targetDir $tempName
    try {
        # Copy + verify the temp sibling first; only a fully verified file may
        # replace the previous good backup.
        Copy-Item $Source $temp -Force -ErrorAction Stop
        $src = Get-Item $Source
        $tmp = Get-Item $temp
        if ($src.Length -ne $tmp.Length) {
            throw ("size mismatch after copy: {0} ({1} != {2})" -f $Source, $src.Length, $tmp.Length)
        }
        $srcHash = Get-Sha256 $Source
        $tmpHash = Get-Sha256 $temp
        if ($srcHash -ne $tmpHash) {
            throw ("hash mismatch after copy: {0}" -f $Source)
        }
        Move-Atomic $temp $Target
    }
    finally {
        if (Test-Path $temp) {
            Remove-Item $temp -Force -ErrorAction SilentlyContinue
        }
    }
    $dst = Get-Item $Target
    return @{ name = $dst.Name; bytes = $dst.Length; sha256 = $tmpHash }
}

try {
    if (-not (Test-Path $Run)) {
        throw ("run directory not found: {0}" -f $Run)
    }
    $destinationRoot = Split-Path -Path $Dest -Qualifier
    if ($destinationRoot -and -not (Test-Path ($destinationRoot + '\'))) {
        throw ("backup destination {0} is not available" -f $destinationRoot)
    }
    foreach ($dir in @($Dest, (Join-Path $Dest 'state'), (Join-Path $Dest 'data'), (Join-Path $Dest 'checkpoints'))) {
        if (-not (Test-Path $dir)) {
            if ($DryRun) {
                Write-Log ("DRYRUN create directory {0}" -f $dir)
            }
            else {
                New-Item -ItemType Directory -Force -Path $dir -ErrorAction Stop | Out-Null
            }
        }
    }

    $manifest = @{
        run_id = $RunId
        created_at = (Get-Date).ToString('o')
        dry_run = [bool]$DryRun
        files = @()
    }

    # Champion pointers: keep the regime-level and run-level files distinct.
    # Resolve checkpoints from the EXACT pointer snapshot that was copied so a
    # concurrent promotion cannot pair an old pointer with a new checkpoint.
    $regimeChampion = Join-Path $Root 'runs\scratch\champion.json'
    $runChampion = Join-Path $Run 'champion.json'
    $championPointers = @()
    if (Test-Path -LiteralPath $regimeChampion -PathType Leaf) {
        $backupPointer = Join-Path $Dest 'champion-regime.json'
        $entry = Copy-Verified $regimeChampion $backupPointer
        if ($entry) { $manifest.files += $entry }
        $championPointers += @{ Source = $regimeChampion; Backup = $backupPointer }
    }
    if (Test-Path -LiteralPath $runChampion -PathType Leaf) {
        $backupPointer = Join-Path $Dest 'champion-run.json'
        $entry = Copy-Verified $runChampion $backupPointer
        if ($entry) { $manifest.files += $entry }
        $championPointers += @{ Source = $runChampion; Backup = $backupPointer }
    }

    # Small data files.
    foreach ($name in @('arena.jsonl', 'metrics.json')) {
        $source = Join-Path $Root ("data\{0}" -f $name)
        if (Test-Path $source) {
            $entry = Copy-Verified $source (Join-Path $Dest ("data\{0}" -f $name))
            if ($entry) { $manifest.files += $entry }
        }
    }
    $runMeta = Join-Path $Run 'run.json'
    if (Test-Path $runMeta) {
        $entry = Copy-Verified $runMeta (Join-Path $Dest 'run.json')
        if ($entry) { $manifest.files += $entry }
    }

    # Checkpoints: copy the newest window plus whatever champion pointers point
    # at (regime-level and run-level). Champion checkpoints are protected from
    # the rolling retention prune below even when newer checkpoints exist.
    $checkpointFiles = @{}
    $protectedCheckpointNames = @()
    $runCheckpoints = Join-Path $Run 'checkpoints'
    if (Test-Path $runCheckpoints) {
        Get-ChildItem $runCheckpoints -Filter 'ckpt-*.pt' -ErrorAction SilentlyContinue |
            Sort-Object Name | Select-Object -Last 8 |
            ForEach-Object { $checkpointFiles[$_.FullName] = $_ }
    }
    foreach ($pointerInfo in $championPointers) {
        $pointerPath = if ($DryRun) { $pointerInfo.Source } else { $pointerInfo.Backup }
        if (-not (Test-Path -LiteralPath $pointerPath -PathType Leaf)) {
            throw ("champion pointer snapshot missing: {0}" -f $pointerPath)
        }
        try {
            $pointer = Get-Content -LiteralPath $pointerPath -Raw -ErrorAction Stop | ConvertFrom-Json
            $raw = [string]$pointer.checkpoint_path
            if (-not $raw) {
                throw "pointer has no checkpoint_path"
            }
            $champPath = if ([System.IO.Path]::IsPathRooted($raw)) { $raw } else { Join-Path $Root $raw }
            if (-not (Test-Path -LiteralPath $champPath -PathType Leaf)) {
                throw ("champion checkpoint missing: {0}" -f $champPath)
            }
            $champItem = Get-Item -LiteralPath $champPath
            $checkpointFiles[$champItem.FullName] = $champItem
            $protectedCheckpointNames += $champItem.Name
        }
        catch {
            throw ("could not resolve champion checkpoint from {0}: {1}" -f $pointerPath, $_.Exception.Message)
        }
    }
    foreach ($ckpt in $checkpointFiles.Values) {
        $entry = Copy-Verified $ckpt.FullName (Join-Path $Dest ("checkpoints\{0}" -f $ckpt.Name))
        if ($entry) { $manifest.files += $entry }
    }

    # SQLite archive: use SQLite's online backup API so WAL state is consistent.
    # Fail closed on an explicitly configured path that is missing/unreadable;
    # only fall back to data\gambit.db when no archive path was configured.
    $dbSource = $null
    if ($env:FSG_ARCHIVE_DB) {
        $candidate = [string]$env:FSG_ARCHIVE_DB
        if (-not [System.IO.Path]::IsPathRooted($candidate)) { $candidate = Join-Path $Root $candidate }
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            throw ("configured FSG_ARCHIVE_DB not found: {0}" -f $candidate)
        }
        $dbSource = (Get-Item -LiteralPath $candidate).FullName
    }
    if (-not $dbSource -and (Test-Path -LiteralPath $runMeta -PathType Leaf)) {
        try {
            $runMetaJson = Get-Content -LiteralPath $runMeta -Raw -ErrorAction Stop | ConvertFrom-Json
        }
        catch {
            throw ("could not read run metadata {0}: {1}" -f $runMeta, $_.Exception.Message)
        }
        $configured = [string]$runMetaJson.effective_profile.archive_db_path
        if ($configured) {
            $candidate = if ([System.IO.Path]::IsPathRooted($configured)) { $configured } else { Join-Path $Root $configured }
            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                throw ("configured archive_db_path not found: {0}" -f $candidate)
            }
            $dbSource = (Get-Item -LiteralPath $candidate).FullName
        }
    }
    if (-not $dbSource) {
        $defaultDb = Join-Path $Root 'data\gambit.db'
        if (-not (Test-Path -LiteralPath $defaultDb -PathType Leaf)) {
            throw ("archive database not found: {0}" -f $defaultDb)
        }
        $dbSource = (Get-Item -LiteralPath $defaultDb).FullName
    }
    if ($DryRun) {
        Write-Log ("DRYRUN sqlite backup {0} -> {1}" -f $dbSource, (Join-Path $Dest 'data\gambit.db'))
    }
    else {
        $python = Join-Path $Root '.venv\Scripts\python.exe'
        if (-not (Test-Path $python)) {
            throw "python environment missing; cannot back up gambit.db consistently"
        }
        $dbTarget = Join-Path $Dest 'data\gambit.db'
        $dbTemp = Join-Path $Dest ("data\.gambit.db.{0}.tmp" -f ([guid]::NewGuid().ToString('N')))
        try {
            & $python -c "import sqlite3,sys; src=sqlite3.connect(sys.argv[1]); dst=sqlite3.connect(sys.argv[2]); src.backup(dst); row=dst.execute('PRAGMA quick_check').fetchone(); dst.close(); src.close(); sys.exit(0 if row and str(row[0]).lower()=='ok' else 1)" $dbSource $dbTemp
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $dbTemp)) {
                throw "sqlite backup failed for $dbSource"
            }
            Move-Atomic $dbTemp $dbTarget
        }
        finally {
            if (Test-Path $dbTemp) { Remove-Item $dbTemp -Force -ErrorAction SilentlyContinue }
        }
        $dbDst = Get-Item $dbTarget
        $manifest.files += @{ name = 'gambit.db'; bytes = $dbDst.Length; sha256 = (Get-Sha256 $dbTarget) }
    }

    # Newest resume states (~0.7 GB each) - enough to resume from.
    $states = Get-ChildItem (Join-Path $Run 'state') -Filter 'state-*.pt' -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 2
    foreach ($state in $states) {
        $entry = Copy-Verified $state.FullName (Join-Path $Dest ("state\{0}" -f $state.Name))
        if ($entry) { $manifest.files += $entry }
    }

    if ($manifest.files.Count -eq 0) {
        throw "no backup artifacts found for run $RunId"
    }

    # Bound backup retention only after every copy verified.
    $oldStates = Get-ChildItem (Join-Path $Dest 'state') -Filter 'state-*.pt' -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -SkipLast 4
    foreach ($old in $oldStates) {
        if ($DryRun) {
            Write-Log ("DRYRUN prune {0}" -f $old.FullName)
        }
        else {
            Remove-Item $old.FullName -Force -ErrorAction Stop
            Write-Log ("pruned old backup state {0}" -f $old.Name)
        }
    }
    $backupCheckpoints = @(Get-ChildItem (Join-Path $Dest 'checkpoints') -Filter 'ckpt-*.pt' -ErrorAction SilentlyContinue)
    $keepCheckpointNames = @{}
    foreach ($keep in ($backupCheckpoints | Sort-Object Name | Select-Object -Last 12)) {
        $keepCheckpointNames[$keep.Name] = $true
    }
    foreach ($protectedName in $protectedCheckpointNames) {
        $keepCheckpointNames[$protectedName] = $true
    }
    $oldCheckpoints = $backupCheckpoints | Where-Object { -not $keepCheckpointNames.ContainsKey($_.Name) }
    foreach ($old in $oldCheckpoints) {
        if ($DryRun) {
            Write-Log ("DRYRUN prune checkpoint backup {0}" -f $old.FullName)
        }
        else {
            Remove-Item $old.FullName -Force -ErrorAction Stop
            Write-Log ("pruned old backup checkpoint {0}" -f $old.Name)
        }
    }

    if (-not $DryRun) {
        $manifestPath = Join-Path $Dest 'manifest.json'
        $manifestTemp = Join-Path $Dest (".manifest.{0}.tmp" -f ([guid]::NewGuid().ToString('N')))
        $manifest | ConvertTo-Json -Depth 5 |
            Set-Content -Path $manifestTemp -Encoding utf8
        Move-Atomic $manifestTemp $manifestPath
    }
    $bytes = 0
    foreach ($entry in $manifest.files) {
        if ($entry.bytes) { $bytes += [int64]$entry.bytes }
    }
    Write-Log ("backup ok: run={0} files={1} bytes={2} dry_run={3}" -f `
        $RunId, $manifest.files.Count, $bytes, [bool]$DryRun)
    exit 0
}
catch {
    Write-Log ("backup FAILED: {0}" -f $_.Exception.Message)
    exit 1
}