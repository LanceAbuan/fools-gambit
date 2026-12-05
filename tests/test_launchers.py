"""Static launcher contracts (OPS-001/OPS-003).

These scripts are not executed in CI, but their safety-critical defaults are
part of the deployment contract: loopback unless --lan, and a fresh heartbeat
before the trainer process starts.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_web_launcher_defaults_to_loopback_with_explicit_lan_opt_in() -> None:
    text = (ROOT / "scripts" / "launch_web.cmd").read_text(encoding="utf-8")
    assert 'set "HOST=127.0.0.1"' in text
    assert 'set "HOST=0.0.0.0"' in text
    assert "--lan" in text
    assert '--host "%HOST%"' in text


def test_trainer_launcher_publishes_a_launching_heartbeat() -> None:
    text = (ROOT / "scripts" / "launch_trainer.cmd").read_text(encoding="utf-8")
    assert "trainer_heartbeat.json" in text
    assert "'stage': 'launching'" in text
    assert '--run-id "%RUN_ID%"' in text
    assert '--resume "%RUN_ID%"' in text


def test_backup_script_verifies_copies_and_fails_closed() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "Get-FileHash" in text
    assert "hash mismatch" in text
    assert "DryRun" in text
    assert "catch" in text
    assert "exit 1" in text