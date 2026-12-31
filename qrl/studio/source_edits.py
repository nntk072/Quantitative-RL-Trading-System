"""Versioned, explicitly reviewed application of private drafts to clean source files."""

from __future__ import annotations

import difflib
import hashlib
import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from artifacts.atomic import exclusive_file_lock, write_json_atomic, write_text_atomic

from .source_browser import SourceBrowser
from .workspace_tools import NotesEditor, _identifier, authorize_note


def _digest(text: str) -> str:
    """Hash the exact source text associated with a draft.

    Args:
        text: Source text whose digest is computed.

    Returns:
        Hexadecimal SHA-256 of the source text.
    """
    return hashlib.sha256(text.encode()).hexdigest()


class SourceEdits:
    """Bind edits to an account, a copied draft and an unchanged tracked source file."""

    def __init__(self, root: Path):
        """Bind source edits and private notes to the repository root.

        Args:
            root: Repository root containing the registered artifacts.
        """
        self.root = root.resolve()
        self.browser = SourceBrowser(self.root)
        self.notes = NotesEditor(self.root)

    def _record(self, name: str) -> Path:
        """Resolve a source edit record while rejecting filesystem aliases.

        Args:
            name: Name of the requested command, field, or metric.

        Returns:
            Unaliased path to the source edit record.
        """
        path = self.root / "logs/studio/assistant/source-edits" / name
        for parent in (path, *path.parents):
            if parent == self.root:
                break
            if parent.is_symlink() or (parent.is_file() and parent.stat().st_nlink != 1):
                raise ValueError("aliased source edit state")
        return path

    def _clean_revision(self, relative: str, *, applied: bool = False) -> str:
        """Require a tracked file with no staged or unstaged changes.

        Args:
            relative: Repository-relative path to the tracked source.
            applied: Whether the applied revision must be clean.

        Returns:
            Git revision identifying the clean tracked source.
        """

        def git(*args: str) -> subprocess.CompletedProcess[str]:
            """Run a bounded Git query using literal pathspecs.

            Args:
                *args: Git subcommand and literal pathspec arguments.

            Returns:
                Completed bounded Git command and its output.
            """
            try:
                return subprocess.run(
                    ["git", "--literal-pathspecs", *args],
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError("source revision unavailable") from exc

        top = git("rev-parse", "--show-toplevel")
        head = git("rev-parse", "HEAD")
        tracked = git("ls-files", "--error-unmatch", "--", relative)
        staged = git("diff", "--cached", "--quiet", "--no-ext-diff", "--", relative)
        blob = git("rev-parse", f"HEAD:{relative}")
        working = git("hash-object", "--no-filters", "--", relative)
        if (
            top.returncode
            or Path(top.stdout.strip()).resolve() != self.root
            or head.returncode
            or tracked.returncode
            or staged.returncode
            or blob.returncode
            or working.returncode
        ):
            raise ValueError("source must be tracked and clean before applying a draft")
        if not applied and blob.stdout.strip() != working.stdout.strip():
            raw = self.browser._path(relative).read_bytes()
            normalized = raw.replace(b"\r\n", b"\n")
            try:
                stored = subprocess.run(
                    ["git", "cat-file", "blob", f"HEAD:{relative}"],
                    cwd=self.root,
                    capture_output=True,
                    timeout=10,
                    check=True,
                ).stdout
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError("source revision unavailable") from exc
            if b"\r\n" not in raw or b"\r" in normalized or normalized != stored:
                raise ValueError("source must be tracked and clean before applying a draft")
        return head.stdout.strip()

    def link(self, note: str, source: str, source_sha256: str, account: str) -> None:
        """Record the source identity when a private draft is created.

        Args:
            note: Private draft identifier.
            source: Repository-relative source path bound to the draft.
            source_sha256: Digest of the source file when the draft was created.
            account: Paper account identifier that owns the requested operation.
        """
        authorize_note(note, account)
        path = self._record(f"links/{_digest(note)}.json")
        write_json_atomic(
            path,
            {"note": note, "source": source, "sha256": source_sha256, "account": account},
            default=None,
            new_file_mode=0o600,
        )

    def binding(self, note: str, account: str) -> str | None:
        """Return the source bound to this account's private draft, if any.

        Args:
            note: Private draft identifier.
            account: Paper account identifier that owns the requested operation.

        Returns:
            Bound source path, or None if the draft has no source.
        """
        authorize_note(note, account)
        path = self._record(f"links/{_digest(note)}.json")
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        if record.get("account") != account or record.get("note") != note:
            raise ValueError("source draft belongs to another workspace")
        return str(record["source"])

    def _active_path(self, account: str) -> Path:
        """Resolve the active revision index for one account.

        Args:
            account: Paper account identifier that owns the requested operation.

        Returns:
            Path to the account’s active revision index.
        """
        return self._record(f"active/{_digest(account)}.json")

    def _active_ids(self, account: str) -> list[str]:
        """Read and validate the account’s active source revision identifiers.

        Args:
            account: Paper account identifier that owns the requested operation.

        Returns:
            Validated active revision identifiers.
        """
        path = self._active_path(account)
        if not path.exists():
            return []
        ids = json.loads(path.read_text())
        if not isinstance(ids, list):
            raise ValueError("invalid active source revisions")
        return [_identifier(identity) for identity in ids]

    def _set_active(self, account: str, ids: list[str]) -> None:
        """Publish the account’s active source revision identifiers.

        Args:
            account: Paper account identifier that owns the requested operation.
            ids: Identifiers of the active source revisions.
        """
        write_json_atomic(self._active_path(account), ids, default=None, new_file_mode=0o600)

    def active(self, account: str) -> list[dict[str, str]]:
        """List recoverable source revisions owned by this workspace.

        Args:
            account: Paper account identifier that owns the requested operation.

        Returns:
            Recoverable source revisions for the account.
        """
        rows = []
        for identity in self._active_ids(account):
            record = json.loads(self._record(f"revisions/{identity}.json").read_text())
            if record.get("account") == account and record.get("state") in {
                "applying",
                "applied",
                "undoing",
            }:
                rows.append({"id": identity, "path": record["source"], "state": record["state"]})
        return rows

    def preview(self, note: str, account: str) -> dict[str, Any]:
        """Prepare a source diff without modifying the source.

        Args:
            note: Private draft identifier.
            account: Account owning the private draft.

        Returns:
            Proposed diff and its content identity.
        """
        authorize_note(note, account)
        draft = self.notes.read(note)
        link_path = self._record(f"links/{_digest(note)}.json")
        if not link_path.is_file():
            raise ValueError("draft has no source binding")
        link = json.loads(link_path.read_text())
        if link.get("account") != account or link.get("note") != note:
            raise ValueError("source draft belongs to another workspace")
        source = self.browser.read(link["source"])
        if source["sha256"] != link["sha256"]:
            raise ValueError("source changed since the draft was copied")
        head = self._clean_revision(source["path"])
        after = draft["content"]
        if "\r\n" in source["content"] and "\n" not in source["content"].replace("\r\n", ""):
            after = after.replace("\r\n", "\n").replace("\n", "\r\n")
        if source["content"] == after:
            raise ValueError("draft has no source changes")
        if draft["path"].endswith(".py"):
            import ast

            try:
                ast.parse(draft["content"], filename=source["path"])
            except SyntaxError as exc:
                raise ValueError(f"draft syntax error at line {exc.lineno}") from exc
        identity = uuid.uuid4().hex
        record = {
            "account": account,
            "source": source["path"],
            "head": head,
            "note": note,
            "note_sha256": draft["sha256"],
            "before": source["content"],
            "before_sha256": source["sha256"],
            "after": after,
            "after_sha256": _digest(after),
            "expires": time.time() + 600,
            "state": "preview",
        }
        write_json_atomic(
            self._record(f"revisions/{identity}.json"), record, default=None, new_file_mode=0o600
        )
        diff = "".join(
            difflib.unified_diff(
                source["content"].splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=source["path"],
                tofile=source["path"],
            )
        )
        return {"id": identity, "path": source["path"], "head": head, "diff": diff}

    def apply(self, identity: str, account: str) -> dict[str, Any]:
        """Apply a reviewed proposal if source, draft and Git identity still match.

        Args:
            identity: Content identity of the reviewed proposal.
            account: Paper account identifier that owns the requested operation.

        Returns:
            Applied revision and recovery metadata.
        """
        identity = _identifier(identity)
        with exclusive_file_lock(self._record("edit.lock")):
            path = self._record(f"revisions/{identity}.json")
            record = json.loads(path.read_text())
            if (
                record["account"] != account
                or record["state"] != "preview"
                or time.time() > record["expires"]
            ):
                raise ValueError("source proposal expired or belongs to another workspace")
            authorize_note(record["note"], account)
            if self.notes.read(record["note"])["sha256"] != record["note_sha256"]:
                raise ValueError("draft changed since preview")
            source = self.browser.read(record["source"])
            if (
                source["sha256"] != record["before_sha256"]
                or self._clean_revision(record["source"]) != record["head"]
            ):
                raise ValueError("source changed since preview")
            self._set_active(account, [r["id"] for r in self.active(account)] + [identity])
            record["state"] = "applying"
            write_json_atomic(path, record, default=None)
            if (
                self.browser.read(record["source"])["sha256"] != record["before_sha256"]
                or self._clean_revision(record["source"]) != record["head"]
            ):
                raise ValueError("source changed before write")
            write_text_atomic(self.browser._path(record["source"]), record["after"])
            record["state"] = "applied"
            write_json_atomic(path, record, default=None)
            return {"revision": identity, "sha256": record["after_sha256"]}

    def undo(self, identity: str, account: str) -> None:
        """Restore only the source bytes owned by this revision.

        Args:
            identity: Identifier of the applied revision to restore.
            account: Paper account identifier that owns the requested operation.
        """
        identity = _identifier(identity)
        with exclusive_file_lock(self._record("edit.lock")):
            path = self._record(f"revisions/{identity}.json")
            record = json.loads(path.read_text())
            if record["account"] != account or record["state"] not in {
                "applying",
                "applied",
                "undoing",
            }:
                raise ValueError("source revision does not belong to this workspace")
            source = self.browser.read(record["source"])
            if self._clean_revision(record["source"], applied=True) != record["head"]:
                raise ValueError("source revision changed since apply")
            if (
                record["state"] in {"applying", "undoing"}
                and source["sha256"] == record["before_sha256"]
            ):
                record["state"] = "aborted" if record["state"] == "applying" else "undone"
                write_json_atomic(path, record, default=None)
                self._set_active(account, [r["id"] for r in self.active(account)])
                return
            if source["sha256"] != record["after_sha256"]:
                raise ValueError("source changed since apply")
            record["state"] = "undoing"
            write_json_atomic(path, record, default=None)
            if (
                self.browser.read(record["source"])["sha256"] != record["after_sha256"]
                or self._clean_revision(record["source"], applied=True) != record["head"]
            ):
                raise ValueError("source changed before undo")
            write_text_atomic(self.browser._path(record["source"]), record["before"])
            record["state"] = "undone"
            write_json_atomic(path, record, default=None)
            self._set_active(account, [r["id"] for r in self.active(account)])
