# SRE / on-call review — TheFoolsGambitPython @ fix/eval-scorer-name-shadowing

Scope: scripts/watchdog.ps1, scripts/backup_run.ps1, scripts/launch_*.cmd, server/api|main health,
training/pipeline.py alert/fail-soft paths, data/*.log, docs/TODO.md.
Read-only review. Nothing was executed, restarted, or built.

Ranking: 2 BLOCKER, 3 HIGH, 1 MEDIUM, 0 LOW.

---

## BLOCKER 1 — `/api/health` is a constant `{"ok": true}`; the watchdog trusts it as "web healthy"

`server/main.py:81`

```python
@app.get("/api/health")
def health() -> dict[str, bool]:
    return {"ok": True}
```

**Scenario it breaks.** SQLite is unreadable/corrupt, the champion pointer is missing (it *was* missing
after the 2026-11-27 crash — see scripts/restore_champion.py docstring), or the play path is 500ing.
The route still returns 200 in ~1 ms. The watchdog's only web check is
`$healthy = ($r.StatusCode -eq 200)` (`scripts/watchdog.ps1:124`), so it never restarts, never logs,
and never escalates. A human opening `/api/health` at 3am gets `{"ok":true}` while the board is dead.
This is the one endpoint that is supposed to answer "healthy or broken in under a minute", and it
cannot answer "broken" at all. (Tracked as open item 5 in docs/TODO.md:315 — still true.)

**Fix.** Make health a real probe and make it cheap but honest:
`SELECT 1` on the SQLite handle + `PRAGMA quick_check` on a slow path; champion file exists and
`model_server` has a loaded model; free disk on D:; trainer heartbeat age from
`data/train.err.log`/metrics.json. Return `{"ok": bool, "degraded": [reasons], "version", "uptime_s",
"trainer_age_s", "champion"}`, 503 when a hard dependency is down and 200+`ok:false` when degraded.
Then have the watchdog branch on the reasons (restart web only for `web` reasons, alert for the rest)
instead of killing uvicorn for a DB problem it cannot fix. Add a `/api/health/live` (process only) so
the watchdog is not restarting the web for trainer/champion trouble.

---

## BLOCKER 2 — the watchdog has no single-instance lock, but is documented as safe to run by hand

`scripts/watchdog.ps1:6` and `scripts/watchdog.ps1:71`

```
    Runs every 5 minutes from Task Scheduler (and is safe to run by hand). It
...
    Start-Hidden $trainerCmd
```

**Scenario it breaks.** The box has one 5-minute scheduled run and an operator who is told to run the
same script manually. With no `Mutex`/lock file (grep: none in the file), a manual run that overlaps a
scheduled run — easy, because the liveness path deliberately sits in `Start-Sleep -Seconds 10` and
then `-Seconds 5` (`watchdog.ps1:84-90`), so a run can be ~20 s long — produces two trainers via
`Start-Hidden $trainerCmd` (line 71/91) and two fleets via `launch_fleet.cmd` (line 117). Two trainers
append to the same `data/train.err.log`, write the same `state-*.pt` and `metrics.json`, and both drive
the same spool; two fleets means 8 × ~1.1 GB workers — the RAM/commit pressure from the 2026-11-27
pagefile crash, now caused by the supervisor itself. "Is it safe to run by hand?" is the exact question
an on-call engineer asks before touching it, and the answer is currently no.

**Fix.** Wrap the whole body in a named mutex (`New-Object System.Threading.Mutex($false,'Global\FoolsGambitWatchdog')`
+ `WaitOne(0)`; exit 0 quietly if not acquired), and write `data/watchdog.pid` so a human can see a run
is in flight. Make `Start-Hidden` refuse to start a launcher whose process pattern already exists
(a check-and-set under the same mutex), so even two racing watchdogs cannot double-start. Cheap
alternative: `Start-Process` the launcher and log its PID so the next run can see it.

---

## HIGH 3 — the crash-loop guard is defeated by its own "progress" heuristic, and its alarm path abandons every other check

`scripts/watchdog.ps1:58-67`

```
    # Progress since the last attempt clears the counter.
    if ($count -gt 0 -and (Test-Path $logPath) -and
        (Get-Item $logPath).LastWriteTime -gt (Get-Item $counterPath).LastWriteTime) {
        $count = 0
    }
...
        exit 1
```

**Scenario it breaks.** This guard exists for "a trainer that cannot START (bad import, unreadable
state)" — its own comment, lines 50-51. But a trainer that cannot start *writes a traceback to stderr*,
which is redirected into `data/train.err.log` (`scripts/launch_trainer.cmd` last line: `2>> "data\train.err.log"`).
That traceback makes the log newer than the counter file, so the counter is zeroed on the next run and
the 3-strike stop never trips: the box restarts a doomed trainer every 5 minutes forever, logging
`ACTION trainer not running -> starting` each time. `data/watchdog.log` shows exactly this shape —
12 consecutive trainer restarts between 2026-11-26 23:06 and 2026-11-27 00:06, and again 10:26→11:36.
Second half of the bug: when the guard *does* fire it `exit 1`s at line 67, which aborts sections 3-6 —
fleet, web, feeder and disk headroom are simply not checked on the cycles where the trainer is worst
off. The header promise `Exit code 0 always` (line 18) is also now false, so a Task Scheduler "last
result" of 1 is the only paging signal and it is indistinguishable from a watchdog crash.

**Fix.** Count progress from something only a *working* trainer updates: the highest
`[METRICS] iter N` / `steps` in `data/metrics.json` or the newest `state-*.pt` mtime, never a shared
log's mtime (a traceback is not progress). Persist `{attempts, last_iter, last_attempt_at}` as JSON
instead of scraping digits out of a one-line file. Replace `exit 1` with `$script:failed = $true`,
run all six checks, then `exit 1` once at the end; make the ALERT file content include the last 40
lines of `train.err.log` so the 3am reader does not have to reconstruct it.

---

## HIGH 4 — the liveness rule kills a healthy trainer during a gate (GPU-bound = low CPU), and every false fire costs ~2-3 iterations

`scripts/watchdog.ps1:82-91`, contradictory evidence in `training/ladder.py:356`

```
    if ($logAge -gt 40) {
        $cpu0 = (Get-Process -Id $pid0 -ErrorAction SilentlyContinue).CPU
        ... if ($delta -lt 2.0) {
            ... Stop-Process -Id $_.ProcessId -Force ...
```
```
                # Heartbeat: the gate is GPU-bound (torch/ORT inference inside
                # the arena), so process CPU stays low and a log-silence or
                # CPU-activity watchdog cannot tell "gating" from "hung".
```

**Scenario it breaks.** Rule 2 requires *log silence* AND *low CPU* to call a trainer stuck. The
heartbeat that is supposed to break the silence is one line per **finished game** (`[GATE] progress
i/N`, ladder.py:361), and under fleet contention a gate game has taken minutes-to-tens-of-minutes
(docs/TODO.md:493 records 16 sequential games ≈ 2 h). If a single game runs > 40 min, or the log line
is not flushed, the trainer is silent while the main thread sits in `future.result()` — and the CPU
threshold, 2.0 CPU-s per 10 s = 20 % of one core, is exactly the level a GPU-bound inference loop stays
below. Result: the watchdog force-kills a gate that was making progress. That is the incident the team
already ate (`data/watchdog.log`: `2026-11-25 03:21:19 ACTION trainer stuck: log silent 16 min, 0.0
CPU-s in 10s -> restart`; docs/TODO.md:503: "rolled the run back three iterations ... 5568 -> 6144
discarded"). It is also why "durability checkpoint every 4 iterations" exists
(`training/pipeline.py:311`) — so each false positive silently costs up to ~3 iterations of self-play,
not "a restart".

**Fix.** Stop inferring liveness from a shared log and process CPU. Write a dedicated heartbeat file
(`data/trainer.heartbeat` with `{iter, stage, ts, games_done}`) updated by a watchdog *thread* in the
trainer every 60 s regardless of stage, and alert on heartbeat age only. Make the threshold generous
(3× the slowest observed gate), require *two* consecutive stale samples, and log
`NOTE`/`DEGRADED` on the first one before killing anything. Fix the stale doc block in the same file:
lines 12-13 say "no new ONNX/iteration in 25 min", line 78 says "15 min", the code runs 40 min, and
docs/TODO.md:505 says "30-min" — four different numbers for one rule.

---

## HIGH 5 — degraded-but-alive has no alert path: ALERT_* files nothing reads, process-count checks, and fail-soft errors that repeat forever

`scripts/run_rust_workers.py:135-139`, `scripts/watchdog.ps1:112-114`, `training/pipeline.py:1097`

```
                            alert = pathlib.Path(args.spool_dir).parent.parent / "ALERT_FLEET"
                            alert.parent.mkdir(parents=True, exist_ok=True)
                            alert.write_text(
```
```
$workerCount = (Get-Procs '*rust_worker.py*').Count
if ($workers.Count -eq 0 -or $workerCount -lt $expectedWorkers) {
    Write-Log ("ACTION fleet degraded (supervisors={0}, workers={1}, expected>={2}) -> restart" -f `
        $workers.Count, $workerCount, ($expectedWorkers - 1))
```

**Scenario it breaks.** Three separate ways the system is broken while every check says fine:
1. A worker slot exhausts its 10-restart budget, writes `ALERT_FLEET`, and the supervisor stays up
   with 3/4 workers. Nothing reads `ALERT_FLEET` (repo-wide grep: written here, referenced nowhere),
   and the watchdog's health model is process *count*, so `workers=3 < 4` would in fact restart — but
   only after the slot dies, and if two die while two live the supervisor looks fine while throughput
   halves. There is no throughput/last-game-age check at all.
2. The watchdog log line itself lies: `expected>= ($expectedWorkers - 1)` prints the target minus one,
   so during an incident the operator reads `expected>=3` on a 4-worker fleet (as `data/watchdog.log`
   already shows: `2026-11-27 13:56:10 ... expected>=1`). The one log line an on-call reads for fleet
   sizing understates the target.
3. `[EVAL] scoring failed; continuing without it` is logged as ERROR and swallowed for the rest of the
   run — `data/train.err.log` has 28 such lines (2026-11-27 → 2026-11-29). The comparable-progress
   series was empty for a day and `metrics.json` sat at a constant `elo=797.4`; nothing escalated.
   The branch fixes the *cause* (name shadowing), not the *policy*: the next eval regression will again
   be an ERROR nobody sees.
Plus the structural gap: `watchdog.log` is event-only — a healthy system and a **dead watchdog** produce
the same empty log. There is no heartbeat line, so "did the watchdog run at 03:00?" is unanswerable.

**Fix.** Watchdog reads `ALERT_*` markers as first-class state (restart + page, then delete on
recovery), and clears `ALERT_TRAINER`/`ALERT_FLEET` when the underlying progress resumes — today
`ALERT_TRAINER` is never removed, so it becomes a permanent "boy who cried wolf" artifact. Add a
per-run `STATUS <ok|degraded> trainer=<age>s fleet=<n>/<m> spool=<n> free=<GB>` line at the end of
every watchdog pass, and alert if that line is missing for 15 min (dead-man switch). Fix the
`expected>=` off-by-one. For eval: track consecutive eval failures and emit `data/ALERT_EVAL`/non-zero
state after 3, instead of one ERROR per interval forever.

---

## MEDIUM 6 — backup reports "backup ok" and exits 0 even when E: is missing or the copy failed

`scripts/backup_run.ps1:47-49` (with the unguarded copy at 26-27)

```
$freed = [math]::Round((Get-PSDrive E -ErrorAction SilentlyContinue).Free / 1GB, 1)
Write-Log ("backup ok: champion={0} states={1} E: free {2} GB" -f `
    (Test-Path (Join-Path $Dest 'champion.json')), $states.Count, $freed)
exit 0
```

**Scenario it breaks.** E: is a removable/second drive. If it is unplugged or the letter changes,
`New-Item -Force` on `E:\...` fails (`$ErrorActionPreference = 'Continue'`), the `Copy-Item`s fail —
`arena.jsonl`/`metrics.json` silently (`-ErrorAction SilentlyContinue`), the champion copy unsilenced
but non-fatal, the state copies unsilenced but non-fatal — and the final line still prints
`backup ok: champion=False states=0 E: free  GB`, `exit 0`. Task Scheduler shows green. The last
`data/backup.log` entries (`2026-11-29 09:21:48 backup ok: champion=True states=2 E: free 424.8 GB`)
are the only evidence backups run, and they are self-reported. On the day the D: drive dies, the
off-drive copy is the recovery plan, and there is no verification that it ever contained anything.
Also: `backup.log` has no rotation/retention (unbounded), and the state copy compares only
`.Length`, so a same-size corrupted target is never re-copied.

**Fix.** Verify, don't assume: require `Test-Path E:\`, `$ErrorActionPreference='Stop'` inside a
`try`, and after copying compare size+hash (or at least size) of each source/target pair; write
`backup FAILED: <reason>` and `exit 1` on any failure so the task goes red. Read back
`champion.json` and assert it parses and names an existing checkpoint. Emit the age of the newest
backed-up state in the log line ("newest state 4.2 h old") — that is the number that matters during
recovery — and rotate `backup.log` like `watchdog.log` (watchdog.ps1:152-154). Add a weekly
`restore_champion.py --dry-run` against the backup copy so the restore path is exercised.

---

## Watchdog rules — explicit assessment

| # | Rule (as coded) | Verdict |
|---|---|---|
| 1 | trainer process missing → restart, 3-strike stop, `exit 1` | Guard is defeated by counting any `train.err.log` write as progress (finding 3); `exit 1` abandons checks 3-6. |
| 2 | log silent > 40 min AND < 2 CPU-s/10 s → force kill | Unsound for the gate (GPU-bound, per-game heartbeat) and inconsistent with its own comments (15/25/30/40 min). Finding 4. |
| 3 | fleet: 1 supervisor and N workers where N parsed from launcher, else kill all + relaunch | Process-count only — cannot see a half-exhausted fleet (finding 5); default `6` (line 105) contradicts the documented post-incident `4`, so a launcher-parse miss means a permanent 5-min kill/relaunch of 4 × 1.1 GB workers. Fix: default 4, fail loud if the launcher cannot be parsed. |
| 4 | web 200 on `/api/health` → healthy | Meaningless (finding 1). Also `Stop-Process -Force` on every failed probe: a 8 s timeout (line 123) during a deploy/warmup drops all WS clients and orphans the per-game Stockfish children the lifespan shutdown would have reaped (`server/main.py:56`). Restart is not idempotent and not verified after start. |
| 5 | feeder process present → ok | Same process-count blindness; `replay_latest_game` alive with a dead loop is "healthy". |
| 6 | free < 15 GB → prune one hardcoded spool (`runs\scratch\second-light-v2\spool`, line 146) | Silently a no-op after any run-id change; does not touch `train.err.log` / `rust_workers.err.log` / `web.out.log`, which are unrotated (5.6 MB / 4.7 MB today). Prune is the only disk action, so a full disk from logs has no path to recovery. |

## Health endpoint — explicit assessment

Constant 200 (finding 1). It does not check the DB, the champion, the trainer, the spool, or disk;
it is not exempt from anything but is safe from the POST token bucket (`server/ratelimit.py:59` gates
on method == POST), so at least the probe cannot 429 itself into a restart. The watchdog's web rule and
the human's 3am glance both depend on this route, and both are wrong in the same direction: **it can
only report healthy**.

## Verified clean

- **Gate perspective** — `training/ladder.py:386-390` scores `(result == "1-0") == (candidate_color ==
  "white")` from the candidate's colour, with a comment naming the exact 0.500 cancellation bug. The
  branch's eval-scorer fix is also sound: `training/eval_set.score` is imported at `pipeline.py:49`,
  the gate uses `combined_score` (`pipeline.py:1378`) and no local `score =` binding remains in
  `run_training` (grep of the whole module finds none), so the 28 `UnboundLocalError` lines in
  `data/train.err.log` are historical, not reproducible on this HEAD.
- **State durability** — `training/resume.py:296-301` writes `*.tmp` then `os.replace`, so a forced
  kill cannot leave a torn `state-*.pt`; resume keeps the newest 2 (`data/train.err.log`: "pruned 1
  old state file(s); keeping newest 2"). A hard kill costs iterations, not the lineage.
- **Log hygiene where it exists** — `watchdog.log` is capped at ~2 MB / last 4000 lines
  (`watchdog.ps1:152-154`), and every ACTION line carries a timestamp and the numbers that triggered
  it (log_age, cpu delta, supervisor/worker counts) — good forensics, just no alerting on top.
- **Backup selection** — champion (both levels), arena ledger, metrics, two newest states, 4 retained
  off-drive; verified present in `data/backup.log` on 2026-11-28 and 2026-11-29. Selection is right;
  only the success reporting is wrong (finding 6).
- **Launchers** — all four `launch_*.cmd` derive ROOT from `%~dp0`, set PYTHONPATH, and redirect
  stdout/stderr to `data\*.log`; nothing depends on an interactive console, so `Start-Hidden` is
  legitimate. `launch_fleet.cmd` pins `--workers 4`, matching the post-incident fleet size.
