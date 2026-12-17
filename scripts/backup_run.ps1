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
# RunId is joined into both source and destination paths: accept only a single
# safe path segment (no separators, drive/root prefixes, dot segments, trailing
# dots/spaces, or Windows reserved device names such as CON/NUL/COM1).
$runIdValid = $RunId -and
    ($RunId -match '^[A-Za-z0-9][A-Za-z0-9._-]*$') -and
    (-not $RunId.EndsWith('.')) -and
    (-not $RunId.EndsWith(' ')) -and
    ($RunId -notmatch '^(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)') -and
    (-not [System.IO.Path]::IsPathRooted($RunId))
if (-not $runIdValid) {
    [Console]::Error.WriteLine(("backup FAILED: invalid RunId: {0}" -f $RunId))
    exit 1
}
$Root = Split-Path -Parent $PSScriptRoot
$Run = Join-Path $Root ("runs\scratch\{0}" -f $RunId)
# Namespace the destination by run id so retention pruning/pointers/manifests
# from different runs can never delete or reference each other's artifacts.
$Dest = Join-Path $Destination $RunId
function Assert-ChildPath([string]$Child, [string]$Parent, [string]$Label) {
    $parentFull = [System.IO.Path]::GetFullPath($Parent).TrimEnd('\')
    $childFull = [System.IO.Path]::GetFullPath($Child)
    if (-not $childFull.StartsWith($parentFull + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw ("{0} escapes {1}: {2}" -f $Label, $parentFull, $childFull)
    }
    return $childFull
}
try {
    $Run = Assert-ChildPath $Run (Join-Path $Root 'runs') 'run path'
    $Dest = Assert-ChildPath $Dest $Destination 'backup destination'
    $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    $runFull = [System.IO.Path]::GetFullPath($Run).TrimEnd('\')
    $destFull = [System.IO.Path]::GetFullPath($Dest).TrimEnd('\')
    $rootPrefix = $rootFull + '\'
    if ($destFull.Equals($rootFull, [System.StringComparison]::OrdinalIgnoreCase) -or
        $destFull.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw ("backup destination must not overlap the source tree: {0} is inside {1}" -f $destFull, $rootFull)
    }
    if ($runFull.Equals($destFull, [System.StringComparison]::OrdinalIgnoreCase) -or
        $runFull.StartsWith($destFull + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw ("backup destination must not equal or contain the live run: {0} vs {1}" -f $destFull, $runFull)
    }
}
catch {
    [Console]::Error.WriteLine(("backup FAILED: {0}" -f $_.Exception.Message))
    exit 1
}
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
    # or the new complete file, never a partially written one. File.Replace on
    # PowerShell 5.1 binds a $null third argument as "" and throws, so pass a
    # real backup filename and remove it afterwards.
    if (Test-Path -LiteralPath $Target) {
        $backup = "{0}.{1}.bak" -f $Target, ([guid]::NewGuid().ToString('N'))
        try {
            [System.IO.File]::Replace($Source, $Target, $backup)
        }
        finally {
            if (Test-Path -LiteralPath $backup) {
                Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
            }
        }
    }
    else {
        [System.IO.File]::Move($Source, $Target)
    }
}

function Copy-Verified([string]$Source, [string]$Target) {
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
        throw ("selected backup source disappeared before copy: {0}" -f $Source)
    }
    if ($DryRun) {
        Write-Log ("DRYRUN copy {0} -> {1}" -f $Source, $Target)
        return @{ name = Split-Path $Target -Leaf; source = $Source; dry_run = $true }
    }
    $targetDir = Split-Path -Parent $Target
    $tempName = ".{0}.{1}.tmp" -f ([IO.Path]::GetFileName($Target)), ([guid]::NewGuid().ToString('N'))
    $temp = Join-Path $targetDir $tempName
    $sha = $null
    $sourceStream = $null
    $targetStream = $null
    $tmpHash = $null
    [int64]$bytes = 0
    $srcHash = $null
    try {
        # Stream-copy while hashing the exact byte snapshot we read: a live
        # append-only source may keep growing, so never compare against a
        # second read of the live source after the copy. Close the temp handle
        # BEFORE hashing/reopening it: Get-Sha256 reopens the sibling path and
        # fails on Windows while the FileShare.None Create stream is still open.
        try {
            $sha = [System.Security.Cryptography.SHA256]::Create()
            $share = [System.IO.FileShare](
                [int][System.IO.FileShare]::ReadWrite -bor [int][System.IO.FileShare]::Delete
            )
            $sourceStream = [System.IO.File]::Open(
                $Source, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share
            )
            $targetStream = [System.IO.File]::Create($temp)
            $buffer = New-Object byte[] (1024 * 1024)
            while (($read = $sourceStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
                $targetStream.Write($buffer, 0, $read)
                [void]$sha.TransformBlock($buffer, 0, $read, $null, 0)
                $bytes += $read
            }
            $targetStream.Flush()
            [void]$sha.TransformFinalBlock([byte[]]@(), 0, 0)
            $srcHash = ([System.BitConverter]::ToString($sha.Hash)).Replace('-', '').ToLowerInvariant()
        }
        finally {
            if ($targetStream) { $targetStream.Dispose(); $targetStream = $null }
            if ($sourceStream) { $sourceStream.Dispose(); $sourceStream = $null }
            if ($sha) { $sha.Dispose(); $sha = $null }
        }
        $tmp = Get-Item -LiteralPath $temp
        if ($tmp.Length -ne $bytes) {
            throw ("size mismatch after copy: {0} ({1} != {2})" -f $Source, $bytes, $tmp.Length)
        }
        $tmpHash = Get-Sha256 $temp
        if ($srcHash -ne $tmpHash) {
            throw ("hash mismatch after copy: {0}" -f $Source)
        }
        Move-Atomic $temp $Target
    }
    finally {
        if (Test-Path -LiteralPath $temp) {
            Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
        }
    }
    $dst = Get-Item -LiteralPath $Target
    return @{ name = $dst.Name; source = $Source; bytes = $dst.Length; sha256 = $tmpHash }
}

function ConvertTo-StateFileInfo([System.IO.FileInfo]$File) {
    # state-<step>[ _<sequence>][-nobuf].pt: parse step/sequence numerically
    # (the trainer emits retry and OOM-fallback suffixed names).
    $step = [int64]-1
    $sequence = [int64]-1
    $buffered = $true
    if ($File.BaseName -match '^state-(\d+)(?:_(\d+))?(-nobuf)?$') {
        $step = [int64]$Matches[1]
        $sequence = if ($Matches[2]) { [int64]$Matches[2] } else { [int64]0 }
        $buffered = if ($Matches[3]) { $false } else { $true }
    }
    [pscustomobject]@{
        File = $File
        Step = $step
        Sequence = $sequence
        Buffered = $buffered
        Name = $File.Name
    }
}

function Get-CheckpointBackupName([string]$SourcePath) {
    # A champion pointer may reference a checkpoint from another run with the
    # same leaf name as one in this run. Namespace external-run checkpoints by
    # source run id + path hash so they never overwrite or duplicate a rolling
    # checkpoint target; same-run checkpoints keep their historical leaf name.
    $fullPath = [System.IO.Path]::GetFullPath($SourcePath)
    $leaf = Split-Path -Leaf $fullPath
    $sourceDir = Split-Path -Parent $fullPath
    $runCheckpointsFull = [System.IO.Path]::GetFullPath((Join-Path $Run 'checkpoints'))
    if ($sourceDir.Equals($runCheckpointsFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $leaf
    }
    $runName = ''
    if ((Split-Path -Leaf $sourceDir) -ieq 'checkpoints') {
        $runDir = Split-Path -Parent $sourceDir
        if ($runDir) { $runName = Split-Path -Leaf $runDir }
    }
    if (-not $runName) { $runName = Split-Path -Leaf $sourceDir }
    $runName = ($runName -replace '[^A-Za-z0-9._-]', '_')
    if (-not $runName) { $runName = 'external' }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $digest = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($fullPath.ToLowerInvariant()))
        $shortHash = ([System.BitConverter]::ToString($digest)).Replace('-', '').Substring(0, 8).ToLowerInvariant()
    }
    finally {
        $sha.Dispose()
    }
    $extension = [System.IO.Path]::GetExtension($leaf)
    $stem = [System.IO.Path]::GetFileNameWithoutExtension($leaf)
    return ("{0}__{1}-{2}{3}" -f $stem, $runName, $shortHash, $extension)
}

# Single-instance guard: overlapping backups must not race pointer/DB
# publication or retention pruning. Keyed by repo root + destination so
# independent destinations remain independent.
$sha = [System.Security.Cryptography.SHA256]::Create()
try {
    $mutexKeyMaterial = "{0}|{1}" -f `
        ([System.IO.Path]::GetFullPath($Root).ToLowerInvariant()),
        ([System.IO.Path]::GetFullPath($Destination).ToLowerInvariant())
    $mutexKey = [System.BitConverter]::ToString(
        $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($mutexKeyMaterial))
    ).Replace('-', '').Substring(0, 12)
}
finally {
    $sha.Dispose()
}
$mutexName = "Global\FoolsGambitBackup-$mutexKey"
try {
    $mutex = New-Object System.Threading.Mutex($false, $mutexName)
}
catch {
    Write-Host ("WARN could not open global backup mutex ({0}); using session-local mutex" -f $_.Exception.Message)
    $mutex = New-Object System.Threading.Mutex($false, "Local\FoolsGambitBackup-$mutexKey")
}
$mutexAcquired = $false
try {
    $mutexAcquired = $mutex.WaitOne(0)
}
catch [System.Threading.AbandonedMutexException] {
    $mutexAcquired = $true
}
if (-not $mutexAcquired) {
    Write-Host 'backup already running for this root/destination; exiting'
    $mutex.Dispose()
    exit 0
}

$stagedPublishes = @()
$exitCode = 1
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
    $pointerStagingId = [guid]::NewGuid().ToString('N')
    if (Test-Path -LiteralPath $regimeChampion -PathType Leaf) {
        $backupPointer = Join-Path $Dest 'champion-regime.json'
        if ($DryRun) {
            $entry = Copy-Verified $regimeChampion $backupPointer
            if ($entry) { $manifest.files += $entry }
            $pointerSnapshot = $regimeChampion
        }
        else {
            # Stage the pointer snapshot; publish it only after every copy, DB
            # backup, and state copy has verified so a failed backup never
            # replaces the last known-good destination pointers.
            $pointerSnapshot = Join-Path $Dest (".champion-regime.{0}.staged" -f $pointerStagingId)
            $entry = Copy-Verified $regimeChampion $pointerSnapshot
            if ($entry) {
                $entry.name = Split-Path $backupPointer -Leaf
                $manifest.files += $entry
            }
            $stagedPublishes += @{ Stage = $pointerSnapshot; Target = $backupPointer }
        }
        $championPointers += @{ Source = $regimeChampion; Backup = $pointerSnapshot }
    }
    if (Test-Path -LiteralPath $runChampion -PathType Leaf) {
        $backupPointer = Join-Path $Dest 'champion-run.json'
        if ($DryRun) {
            $entry = Copy-Verified $runChampion $backupPointer
            if ($entry) { $manifest.files += $entry }
            $pointerSnapshot = $runChampion
        }
        else {
            $pointerSnapshot = Join-Path $Dest (".champion-run.{0}.staged" -f $pointerStagingId)
            $entry = Copy-Verified $runChampion $pointerSnapshot
            if ($entry) {
                $entry.name = Split-Path $backupPointer -Leaf
                $manifest.files += $entry
            }
            $stagedPublishes += @{ Stage = $pointerSnapshot; Target = $backupPointer }
        }
        $championPointers += @{ Source = $runChampion; Backup = $pointerSnapshot }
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
            ForEach-Object {
                $step = [int64]-1
                $games = [int64]-1
                if ($_.BaseName -match '^ckpt-(\d+)-(\d+)') {
                    $step = [int64]$Matches[1]
                    $games = [int64]$Matches[2]
                }
                elseif ($_.BaseName -match '^ckpt-(\d+)') {
                    $step = [int64]$Matches[1]
                }
                [pscustomobject]@{ File = $_; Step = $step; Games = $games; Name = $_.Name }
            } |
            Sort-Object Step, Games, Name | Select-Object -Last 8 |
            ForEach-Object { $checkpointFiles[$_.File.FullName] = $_.File }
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
            $protectedCheckpointNames += (Get-CheckpointBackupName $champItem.FullName)
        }
        catch {
            throw ("could not resolve champion checkpoint from {0}: {1}" -f $pointerPath, $_.Exception.Message)
        }
    }
    $checkpointDestinationSources = @{}
    foreach ($ckpt in ($checkpointFiles.Values | Sort-Object FullName)) {
        $backupCheckpointName = Get-CheckpointBackupName $ckpt.FullName
        if ($checkpointDestinationSources.ContainsKey($backupCheckpointName)) {
            $otherSource = $checkpointDestinationSources[$backupCheckpointName]
            if ($otherSource -ne $ckpt.FullName) {
                throw ("checkpoint backup name collision: {0} <- {1} and {2}" -f $backupCheckpointName, $otherSource, $ckpt.FullName)
            }
            continue
        }
        $checkpointDestinationSources[$backupCheckpointName] = $ckpt.FullName
        $entry = Copy-Verified $ckpt.FullName (Join-Path $Dest ("checkpoints\{0}" -f $backupCheckpointName))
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
        $dbTemp = Join-Path $Dest ("data\.gambit.db.{0}.staged" -f ([guid]::NewGuid().ToString('N')))
        try {
            & $python -c "import sqlite3,sys; src=sqlite3.connect(sys.argv[1]); dst=sqlite3.connect(sys.argv[2]); src.backup(dst); row=dst.execute('PRAGMA quick_check').fetchone(); dst.close(); src.close(); sys.exit(0 if row and str(row[0]).lower()=='ok' else 1)" $dbSource $dbTemp
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $dbTemp)) {
                throw "sqlite backup failed for $dbSource"
            }
            $dbDst = Get-Item -LiteralPath $dbTemp
            $manifest.files += @{ name = 'gambit.db'; bytes = $dbDst.Length; sha256 = (Get-Sha256 $dbTemp) }
            $stagedPublishes += @{ Stage = $dbTemp; Target = $dbTarget }
        }
        catch {
            if (Test-Path -LiteralPath $dbTemp) {
                Remove-Item -LiteralPath $dbTemp -Force -ErrorAction SilentlyContinue
            }
            throw
        }
    }

    # Newest resume states (~0.7 GB each) - enough to resume from. Parse
    # step + retry sequence numerically (including -nobuf suffix) and always
    # include the newest buffered state, matching resume preference.
    $states = Get-ChildItem (Join-Path $Run 'state') -Filter 'state-*.pt' -ErrorAction SilentlyContinue |
        ForEach-Object { ConvertTo-StateFileInfo $_ }
    $selectedStateNames = @{}
    foreach ($state in ($states | Sort-Object Step, Sequence, Name | Select-Object -Last 2)) {
        $selectedStateNames[$state.Name] = $true
    }
    foreach ($buffered in @($states | Where-Object { $_.Buffered } | Sort-Object Step, Sequence, Name | Select-Object -Last 1)) {
        $selectedStateNames[$buffered.Name] = $true
    }
    foreach ($state in @($states | Where-Object { $selectedStateNames.ContainsKey($_.Name) } | Sort-Object Step, Sequence, Name)) {
        $entry = Copy-Verified $state.File.FullName (Join-Path $Dest ("state\{0}" -f $state.Name))
        if ($entry) { $manifest.files += $entry }
        # Catalog metadata sidecar (training.resume): copy alongside the state
        # so rating provenance survives backup/restore.
        $stateMetaSource = $state.File.FullName + '.meta.json'
        if (Test-Path -LiteralPath $stateMetaSource -PathType Leaf) {
            $metaEntry = Copy-Verified $stateMetaSource (Join-Path $Dest ("state\{0}.meta.json" -f $state.Name))
            if ($metaEntry) { $manifest.files += $metaEntry }
        }
    }

    if ($manifest.files.Count -eq 0) {
        throw "no backup artifacts found for run $RunId"
    }

    # Protect checkpoints referenced by the destination's existing pointers too:
    # when a source pointer is absent the prior backup pointer remains in place,
    # and its checkpoint must not be pruned into a dangling reference.
    $destinationProtectedNames = @()
    foreach ($pointerName in @('champion-regime.json', 'champion-run.json')) {
        $destinationPointer = Join-Path $Dest $pointerName
        if (-not (Test-Path -LiteralPath $destinationPointer -PathType Leaf)) { continue }
        try {
            $pointerJson = Get-Content -LiteralPath $destinationPointer -Raw -ErrorAction Stop | ConvertFrom-Json
            $rawCheckpoint = [string]$pointerJson.checkpoint_path
            if ($rawCheckpoint) {
                $resolvedPointerCheckpoint = if ([System.IO.Path]::IsPathRooted($rawCheckpoint)) {
                    $rawCheckpoint
                }
                else {
                    Join-Path $Root ($rawCheckpoint -replace '/', '\')
                }
                $destinationProtectedNames += (Get-CheckpointBackupName $resolvedPointerCheckpoint)
            }
        }
        catch {
            throw ("could not read destination champion pointer {0}: {1}" -f $destinationPointer, $_.Exception.Message)
        }
    }

    # Every copy/DB/state verified: publish staged pointer snapshots and the
    # consistent DB snapshot, then write the manifest. Pruning happens only
    # after the new manifest is durable, so a late failure cannot delete files
    # still referenced by the previous manifest/pointers.
    if (-not $DryRun) {
        foreach ($publish in @($stagedPublishes)) {
            if (-not (Test-Path -LiteralPath $publish.Stage -PathType Leaf)) {
                throw ("staged backup artifact missing before publish: {0}" -f $publish.Stage)
            }
            Move-Atomic $publish.Stage $publish.Target
        }
        $stagedPublishes = @()
        $manifestPath = Join-Path $Dest 'manifest.json'
        $manifestTemp = Join-Path $Dest (".manifest.{0}.tmp" -f ([guid]::NewGuid().ToString('N')))
        try {
            $manifest | ConvertTo-Json -Depth 5 |
                Set-Content -Path $manifestTemp -Encoding utf8
            Move-Atomic $manifestTemp $manifestPath
        }
        finally {
            if (Test-Path -LiteralPath $manifestTemp) {
                Remove-Item -LiteralPath $manifestTemp -Force -ErrorAction SilentlyContinue
            }
        }
    }

    # Bound backup retention only after the new manifest is live. Sort by
    # parsed step/game numbers (not lexicographic names, which reorder once a
    # fixed-width counter widens), and always keep every artifact referenced
    # by the just-published manifest.
    $keepStateNames = @{}
    $keepCheckpointNames = @{}
    foreach ($entry in $manifest.files) {
        $entryName = [string]$entry.name
        if ($entryName -like 'state-*.pt') {
            $keepStateNames[$entryName] = $true
        }
        elseif ($entryName -like 'ckpt-*.pt') {
            $keepCheckpointNames[$entryName] = $true
        }
    }
    $stateEntries = @(
        Get-ChildItem (Join-Path $Dest 'state') -Filter 'state-*.pt' -ErrorAction SilentlyContinue |
            ForEach-Object { ConvertTo-StateFileInfo $_ }
    )
    foreach ($buffered in @($stateEntries | Where-Object { $_.Buffered } | Sort-Object Step, Sequence, Name | Select-Object -Last 1)) {
        $keepStateNames[$buffered.Name] = $true
    }
    $oldStates = @($stateEntries | Sort-Object Step, Sequence, Name | Select-Object -SkipLast 4 |
        Where-Object { -not $keepStateNames.ContainsKey($_.Name) } |
        ForEach-Object { $_.File })
    foreach ($old in $oldStates) {
        if ($DryRun) {
            Write-Log ("DRYRUN prune {0}" -f $old.FullName)
        }
        else {
            Remove-Item $old.FullName -Force -ErrorAction Stop
            Write-Log ("pruned old backup state {0}" -f $old.Name)
        }
        $oldMeta = $old.FullName + '.meta.json'
        if (Test-Path -LiteralPath $oldMeta -PathType Leaf) {
            if ($DryRun) {
                Write-Log ("DRYRUN prune {0}" -f $oldMeta)
            }
            else {
                Remove-Item -LiteralPath $oldMeta -Force -ErrorAction Stop
                Write-Log ("pruned old backup state metadata {0}" -f (Split-Path -Leaf $oldMeta))
            }
        }
    }
    $checkpointEntries = @(Get-ChildItem (Join-Path $Dest 'checkpoints') -Filter 'ckpt-*.pt' -ErrorAction SilentlyContinue | ForEach-Object {
        $step = [int64]-1
        $games = [int64]-1
        if ($_.BaseName -match '^ckpt-(\d+)-(\d+)') {
            $step = [int64]$Matches[1]
            $games = [int64]$Matches[2]
        }
        elseif ($_.BaseName -match '^ckpt-(\d+)') {
            $step = [int64]$Matches[1]
        }
        [pscustomobject]@{ File = $_; Step = $step; Games = $games; Name = $_.Name }
    })
    foreach ($keep in ($checkpointEntries | Sort-Object Step, Games, Name | Select-Object -Last 12)) {
        $keepCheckpointNames[$keep.Name] = $true
    }
    foreach ($protectedName in $protectedCheckpointNames) {
        $keepCheckpointNames[$protectedName] = $true
    }
    foreach ($protectedName in $destinationProtectedNames) {
        $keepCheckpointNames[$protectedName] = $true
    }
    $oldCheckpoints = $checkpointEntries | Where-Object { -not $keepCheckpointNames.ContainsKey($_.Name) }
    foreach ($old in $oldCheckpoints) {
        if ($DryRun) {
            Write-Log ("DRYRUN prune checkpoint backup {0}" -f $old.File.FullName)
        }
        else {
            Remove-Item $old.File.FullName -Force -ErrorAction Stop
            Write-Log ("pruned old backup checkpoint {0}" -f $old.File.Name)
        }
    }
    $bytes = 0
    foreach ($entry in $manifest.files) {
        if ($entry.bytes) { $bytes += [int64]$entry.bytes }
    }
    Write-Log ("backup ok: run={0} files={1} bytes={2} dry_run={3}" -f `
        $RunId, $manifest.files.Count, $bytes, [bool]$DryRun)
    $exitCode = 0
}
catch {
    foreach ($publish in @($stagedPublishes)) {
        if ($publish -and $publish.Stage -and (Test-Path -LiteralPath $publish.Stage)) {
            Remove-Item -LiteralPath $publish.Stage -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Log ("backup FAILED: {0}" -f $_.Exception.Message)
    $exitCode = 1
}
finally {
    if ($mutexAcquired) {
        try { $mutex.ReleaseMutex() } catch { }
    }
    if ($mutex) { $mutex.Dispose() }
}
exit $exitCode
