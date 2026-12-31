"""Exercise reviewed source edits against disposable files and a Git identity fixture."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from qrl.studio.assistant import AssistantWorkspace
from qrl.studio.assistant_routes import assistant_post
from qrl.studio.source_browser import SourceBrowser
from qrl.studio.source_edits import SourceEdits
from qrl.studio.workspace_tools import NotesEditor


class StudioSourceEditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "qrl/studio/example.py"
        self.source.parent.mkdir(parents=True)
        self.source.write_text("value = 1\n")
        browser = SourceBrowser(self.root)
        original = browser.read("qrl/studio/example.py")
        self.note = browser.draft(original["path"], original["sha256"], "account-a")
        self.editor = NotesEditor(self.root)
        self.edits = SourceEdits(self.root)
        self.clean = patch.object(SourceEdits, "_clean_revision", return_value="head")
        self.clean.start()
        self.addCleanup(self.clean.stop)
        self.state = SimpleNamespace(
            repo_root=self.root,
            assistant=AssistantWorkspace(self.root),
            account_registry=SimpleNamespace(active_account_id="account-a"),
        )

    def save_draft(self, content: Any) -> Any:
        note = self.editor.read(self.note["path"])
        proposal = self.editor.preview(note["path"], note["sha256"], content, actor="account-a")
        self.editor.apply(proposal["id"], actor="account-a")

    def test_review_apply_and_owned_undo_through_routes(self):
        self.assertEqual(self.note["source_path"], "qrl/studio/example.py")
        self.save_draft("value = 2\n")
        note = assistant_post(self.state, {"action": "editor_read", "path": self.note["path"]})
        self.assertEqual(note["source_path"], "qrl/studio/example.py")
        preview = assistant_post(
            self.state, {"action": "source_preview", "path": self.note["path"]}
        )
        self.assertIn("+value = 2", preview["diff"])
        self.assertEqual(self.source.read_text(), "value = 1\n")
        with self.assertRaises(ValueError):
            self.edits.apply(preview["id"], "account-b")
        result = assistant_post(self.state, {"action": "source_apply", "proposal": preview["id"]})
        self.assertEqual(self.source.read_text(), "value = 2\n")
        self.assertEqual(self.edits.active("account-b"), [])
        self.assertEqual(self.edits.active("account-a")[0]["id"], result["revision"])
        with self.assertRaises(ValueError):
            self.edits.undo(result["revision"], "account-b")
        self.source.write_text("value = 3\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.edits.undo(result["revision"], "account-a")
        self.assertEqual(self.source.read_text(), "value = 3\n")
        self.source.write_text("value = 2\n")
        assistant_post(self.state, {"action": "source_undo", "revision": result["revision"]})
        self.assertEqual(self.source.read_text(), "value = 1\n")
        self.assertEqual(self.edits.active("account-a"), [])

    def test_conflicts_and_invalid_drafts_never_modify_source(self):
        self.save_draft("def broken(:\n")
        with self.assertRaisesRegex(ValueError, "syntax"):
            self.edits.preview(self.note["path"], "account-a")
        self.save_draft("value = 2\n")
        proposal = self.edits.preview(self.note["path"], "account-a")
        self.save_draft("value = 3\n")
        with self.assertRaisesRegex(ValueError, "draft changed"):
            self.edits.apply(proposal["id"], "account-a")
        proposal = self.edits.preview(self.note["path"], "account-a")
        self.source.write_text("value = 4\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.edits.apply(proposal["id"], "account-a")
        self.assertEqual(self.source.read_text(), "value = 4\n")
        with self.assertRaises(ValueError):
            self.edits.preview(self.note["path"], "account-b")

    def test_interrupted_write_can_be_reconciled_without_touching_source(self):
        self.save_draft("value = 2\n")
        proposal = self.edits.preview(self.note["path"], "account-a")
        with (
            patch(
                "qrl.studio.source_edits.write_text_atomic", side_effect=OSError("fixture failure")
            ),
            self.assertRaises(OSError),
        ):
            self.edits.apply(proposal["id"], "account-a")
        self.assertEqual(self.edits.active("account-a")[0]["state"], "applying")
        self.edits.undo(proposal["id"], "account-a")
        self.assertEqual(self.source.read_text(), "value = 1\n")
        self.assertEqual(self.edits.active("account-a"), [])

    def test_interrupted_undo_can_be_reconciled(self):
        from artifacts.atomic import write_json_atomic

        self.save_draft("value = 2\n")
        proposal = self.edits.preview(self.note["path"], "account-a")
        self.edits.apply(proposal["id"], "account-a")

        def fail_final_record(path, value, **kwargs):
            if isinstance(value, dict) and value.get("state") == "undone":
                raise OSError("fixture interruption")
            return write_json_atomic(path, value, **kwargs)

        with (
            patch("qrl.studio.source_edits.write_json_atomic", side_effect=fail_final_record),
            self.assertRaises(OSError),
        ):
            self.edits.undo(proposal["id"], "account-a")
        self.assertEqual(self.source.read_text(), "value = 1\n")
        self.assertEqual(self.edits.active("account-a")[0]["state"], "undoing")
        self.edits.undo(proposal["id"], "account-a")
        self.assertEqual(self.edits.active("account-a"), [])

    def test_external_change_during_undo_is_preserved(self):
        from artifacts.atomic import write_json_atomic

        self.save_draft("value = 2\n")
        proposal = self.edits.preview(self.note["path"], "account-a")
        self.edits.apply(proposal["id"], "account-a")

        def concurrent_edit(path, value, **kwargs):
            result = write_json_atomic(path, value, **kwargs)
            if isinstance(value, dict) and value.get("state") == "undoing":
                self.source.write_text("value = 3\n")
            return result

        with (
            patch("qrl.studio.source_edits.write_json_atomic", side_effect=concurrent_edit),
            self.assertRaisesRegex(ValueError, "changed before undo"),
        ):
            self.edits.undo(proposal["id"], "account-a")
        self.assertEqual(self.source.read_text(), "value = 3\n")

    def test_source_line_endings_are_preserved(self):
        self.source.write_bytes(b"value = 1\r\n")
        original = SourceBrowser(self.root).read("qrl/studio/example.py")
        self.note = SourceBrowser(self.root).draft(
            original["path"], original["sha256"], "account-a"
        )
        self.save_draft("value = 2\n")
        proposal = self.edits.preview(self.note["path"], "account-a")
        self.edits.apply(proposal["id"], "account-a")
        self.assertEqual(self.source.read_bytes(), b"value = 2\r\n")
        self.edits.undo(proposal["id"], "account-a")
        self.assertEqual(self.source.read_bytes(), b"value = 1\r\n")

    def test_typescript_draft_keeps_its_extension_and_can_be_undone(self):
        source = self.root / "qrl/studio/Panel.tsx"
        source.write_text("export const value = 1;\n")
        original = SourceBrowser(self.root).read("qrl/studio/Panel.tsx")
        self.note = SourceBrowser(self.root).draft(
            original["path"], original["sha256"], "account-a"
        )
        self.assertTrue(self.note["path"].endswith(".tsx"))
        self.save_draft("export const value = 2;\n")
        proposal = self.edits.preview(self.note["path"], "account-a")
        self.edits.apply(proposal["id"], "account-a")
        self.assertEqual(source.read_text(), "export const value = 2;\n")
        self.edits.undo(proposal["id"], "account-a")
        self.assertEqual(source.read_text(), "export const value = 1;\n")


class StudioSourceRevisionTests(unittest.TestCase):
    def test_git_identity_rejects_staged_and_preserves_crlf_checkout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "qrl/example.py"
            source.parent.mkdir()
            source.write_bytes(b"value = 1\r\n")
            staged = False

            def git_result(command, **kwargs):
                args = command[2:] if command[1] == "--literal-pathspecs" else command[1:]
                if args[:2] == ["rev-parse", "--show-toplevel"]:
                    output = str(root)
                elif args[:2] == ["rev-parse", "HEAD"]:
                    output = "head"
                elif args[:1] == ["rev-parse"]:
                    output = "blob"
                elif args[:1] == ["hash-object"]:
                    output = "working-blob"
                elif args[:1] == ["cat-file"]:
                    return SimpleNamespace(returncode=0, stdout=b"value = 1\n")
                elif args[:1] == ["diff"]:
                    return SimpleNamespace(returncode=int(staged), stdout="")
                else:
                    output = ""
                return SimpleNamespace(returncode=0, stdout=output)

            edits = SourceEdits(root)
            with patch("qrl.studio.source_edits.subprocess.run", side_effect=git_result):
                self.assertEqual(edits._clean_revision("qrl/example.py"), "head")
                staged = True
                with self.assertRaisesRegex(ValueError, "tracked and clean"):
                    edits._clean_revision("qrl/example.py")


if __name__ == "__main__":
    unittest.main()
