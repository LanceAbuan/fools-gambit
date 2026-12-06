<#
.SYNOPSIS
    Off-drive backup of the run's irreplaceable files.

.DESCRIPTION
    Everything that matters lives on D:. This copies the champion pointers, the
    newest resume states and the arena ledger to a second drive, verifies the
    copies, and writes a manifest. A missing destination, copy failure, or hash
    mismatch is a hard failure (non-zero exit), never a false success.

    Registered as the scheduled task ``FoolsGambitBackup`` (daily). Read-only
    with respect to the run: it never deletes or moves anything under runs/.
#>
param(
    [string]$RunId = 'second-light-v2',
    [string]$Destination = 'E:\foolsgambit-backup',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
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
    Write-Output $line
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
    if (-not (Test-Path $Source)) { return $null }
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
    $destinationRoot = Split-Path -Path $Dest -Qualifier
    if ($destinationRoot -and -not (Test-Path ($destinationRoot + '\'))) {
        throw ("backup destination {0} is not available" -f $destinationRoot)
    }
    foreach ($dir in @($Dest, (Join-Path $Dest 'state'), (Join-Path $Dest 'data'))) {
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
    $regimeChampion = Join-Path $Root 'runs\scratch\champion.json'
    $runChampion = Join-Path $Run 'champion.json'
    if (Test-Path $regimeChampion) {
        $entry = Copy-Verified $regimeChampion (Join-Path $Dest 'champion-regime.json')
        if ($entry) { $manifest.files += $entry }
    }
    if (Test-Path $runChampion) {
        $entry = Copy-Verified $runChampion (Join-Path $Dest 'champion-run.json')
        if ($entry) { $manifest.files += $entry }
    }

    # Small data files.
    foreach ($name in @('arena.jsonl', 'metrics.json')) {
        $source = Join-Path $Root ("data\{0}" -f $name)
        if (Test-Path $source) {
            $entry = Copy-Verified $source (Join-Path $Dest ("data\{0}" -f $name))
            if ($entry) { $manifest.files += $entry }
        }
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