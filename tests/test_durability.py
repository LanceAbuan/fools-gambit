"""Best-effort fsync helpers used by the atomic write paths."""

from training.durability import fsync_directory, fsync_file


def test_fsync_file_round_trip(tmp_path):
    target = tmp_path / "data.bin"
    target.write_bytes(b"payload")
    fsync_file(target)
    assert target.read_bytes() == b"payload"


def test_fsync_directory_accepts_directory(tmp_path):
    (tmp_path / "child").write_bytes(b"x")
    fsync_directory(tmp_path)


def test_fsync_directory_missing_path_is_noop(tmp_path):
    fsync_directory(tmp_path / "does-not-exist")