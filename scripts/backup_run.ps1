<#
.SYNOPSIS
    Off-drive backup of the run's irreplaceable files.

.DESCRIPTION
    Everything that matters lives on D:. This copies the champion pointer, the
    newest resume states and the arena ledger to a second drive, so a disk
    failure costs one checkpoint instead of the whole lineage.

    Registered as the scheduled task ``FoolsGambitBackup`` (daily). Read-only
    with respect to the run: it never deletes or moves anything under runs/.
#>
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$Run = Join-Path $Root 'runs\scratch\second-light-v2'
$Dest = 'E:\foolsgambit-backup'
$Log = Join-Path $Root 'data\backup.log'

New-Item -ItemType Directory -Force -Path $Dest, (Join-Path $Dest 'state'), (Join-Path $Dest 'data') | Out-Null

function Write-Log([string]$Message) {
    Add-Content -Path $Log -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message) -Encoding utf8
}

# 1) Champion pointer (both levels) - the smallest, most critical file.
foreach ($p in @((Join-Path $Root 'runs\scratch\champion.json'), (Join-Path $Run 'champion.json'))) {
    if (Test-Path $p) { Copy-Item $p (Join-Path $Dest 'champion.json') -Force }
}
Copy-Item (Join-Path $Root 'data\arena.jsonl') (Join-Path $Dest 'data\arena.jsonl') -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $Root 'data\metrics.json') (Join-Path $Dest 'data\metrics.json') -Force -ErrorAction SilentlyContinue

# 2) The two newest resume states (~0.7 GB each) - enough to resume from.
$states = Get-ChildItem (Join-Path $Run 'state') -Filter 'state-*.pt' -ErrorAction SilentlyContinue |
    Sort-Object Name | Select-Object -Last 2
foreach ($s in $states) {
    $target = Join-Path $Dest ('state\' + $s.Name)
    if (-not (Test-Path $target) -or (Get-Item $target).Length -ne $s.Length) {
        Copy-Item $s.FullName $target -Force
    }
}
# Keep the backup directory from growing without bound.
Get-ChildItem (Join-Path $Dest 'state') -Filter 'state-*.pt' |
    Sort-Object Name | Select-Object -SkipLast 4 |
    Remove-Item -Force -ErrorAction SilentlyContinue

$freed = [math]::Round((Get-PSDrive E -ErrorAction SilentlyContinue).Free / 1GB, 1)
Write-Log ("backup ok: champion={0} states={1} E: free {2} GB" -f `
    (Test-Path (Join-Path $Dest 'champion.json')), $states.Count, $freed)
exit 0
