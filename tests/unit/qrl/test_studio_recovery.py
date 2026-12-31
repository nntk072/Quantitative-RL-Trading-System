"""Verify offline recovery after a process stops during a copy."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qrl.studio.recovery import backup_studio, restore_studio

_INTERRUPT_COPY = """
import os
import sys
from pathlib import Path
from unittest.mock import patch
from qrl.studio.recovery import backup_studio, restore_studio

def interrupted_copy(source, destination):
    Path(destination).write_bytes(Path(source).read_bytes()[:2])
    os._exit(23)

with patch("qrl.studio.recovery.shutil.copyfile", side_effect=interrupted_copy):
    source, destination = map(Path, sys.argv[2:])
    if sys.argv[1] == "backup":
        backup_studio(source, destination, offline=True)
    else:
        restore_studio(source, destination)
"""


class StudioRecoveryInterruptionTests(unittest.TestCase):
    """Keep original state usable when a backup or restore is interrupted."""

    def test_rollback_restores_pre_upgrade_state_without_overwriting_either_workspace(self):
        import sqlite3
        from contextlib import closing

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original"
            db = source / "logs/studio/alerts.sqlite3"
            db.parent.mkdir(parents=True)
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE fixture (value TEXT)")
                conn.execute("INSERT INTO fixture VALUES ('before upgrade')")
                conn.commit()
            backup = root / "backup"
            backup_studio(source, backup, offline=True)

            upgraded = root / "upgraded"
            restore_studio(backup, upgraded)
            upgraded_db = upgraded / "logs/studio/alerts.sqlite3"
            with closing(sqlite3.connect(upgraded_db)) as conn:
                conn.execute("UPDATE fixture SET value = 'after upgrade'")
                conn.commit()

            rollback = root / "rollback"
            restore_studio(backup, rollback)
            rollback_db = rollback / "logs/studio/alerts.sqlite3"
            for path, expected in (
                (db, "before upgrade"),
                (upgraded_db, "after upgrade"),
                (rollback_db, "before upgrade"),
            ):
                with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
                    self.assertEqual(
                        conn.execute("SELECT value FROM fixture").fetchone(), (expected,)
                    )

    def test_interrupted_copy_never_publishes_a_complete_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "workspace"
            note = source / "logs/studio/notes/example.md"
            note.parent.mkdir(parents=True)
            note.write_bytes(b"fixture note")
            partial_backup = root / "partial-backup"
            backup = root / "backup"
            partial_restore = root / "partial-restore"

            def interrupt(action: str, origin: Path, destination: Path) -> None:
                result = subprocess.run(
                    [sys.executable, "-c", _INTERRUPT_COPY, action, str(origin), str(destination)],
                    check=False,
                    timeout=30,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 23, result.stderr.decode())
                self.assertFalse((destination / "backup-manifest.json").exists())

            interrupt("backup", source, partial_backup)
            self.assertEqual(note.read_bytes(), b"fixture note")
            with self.assertRaises(ValueError):
                restore_studio(partial_backup, root / "invalid-restore")
            backup_studio(source, backup, offline=True)
            interrupt("restore", backup, partial_restore)
            self.assertEqual(note.read_bytes(), b"fixture note")
            restore_studio(backup, root / "complete-restore")
            self.assertEqual(
                (root / "complete-restore/logs/studio/notes/example.md").read_bytes(),
                b"fixture note",
            )

    def test_io_failure_preserves_source_and_allows_fresh_restore(self):
        import errno
        import shutil

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "workspace"
            note = source / "logs/studio/notes/example.md"
            note.parent.mkdir(parents=True)
            note.write_bytes(b"fixture note")
            backup = root / "backup"
            backup_studio(source, backup, offline=True)

            for error in (errno.ENOSPC, errno.EIO, errno.EACCES):
                with self.subTest(error=error):
                    partial = root / f"partial-{error}"

                    def fail_copy(origin, target, error=error):
                        Path(target).write_bytes(Path(origin).read_bytes()[:2])
                        raise OSError(error, "fixture I/O failure")

                    with (
                        patch.object(shutil, "copyfile", side_effect=fail_copy),
                        self.assertRaises(OSError),
                    ):
                        restore_studio(backup, partial)
                    self.assertFalse((partial / "backup-manifest.json").exists())
                    self.assertEqual(note.read_bytes(), b"fixture note")
                    with self.assertRaises(ValueError):
                        restore_studio(backup, partial)
            restored = root / "fresh-restore"
            restore_studio(backup, restored)
            self.assertEqual(
                (restored / "logs/studio/notes/example.md").read_bytes(), note.read_bytes()
            )

    def test_read_only_sqlite_backup_preserves_original_for_rollback(self):
        import hashlib
        import sqlite3
        from contextlib import closing

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "workspace"
            db = source / "logs/studio/alerts.sqlite3"
            db.parent.mkdir(parents=True)
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE fixture (value TEXT)")
                conn.execute("INSERT INTO fixture VALUES ('original')")
                conn.commit()
            db.chmod(0o444)
            digest = hashlib.sha256(db.read_bytes()).hexdigest()
            backup_studio(source, root / "backup", offline=True)
            restore_studio(root / "backup", root / "restored")
            restored = root / "restored/logs/studio/alerts.sqlite3"
            with closing(sqlite3.connect(f"{restored.as_uri()}?mode=ro", uri=True)) as conn:
                self.assertEqual(
                    conn.execute("SELECT value FROM fixture").fetchone(), ("original",)
                )
            self.assertEqual(hashlib.sha256(db.read_bytes()).hexdigest(), digest)
            with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
                self.assertEqual(
                    conn.execute("SELECT value FROM fixture").fetchone(), ("original",)
                )
