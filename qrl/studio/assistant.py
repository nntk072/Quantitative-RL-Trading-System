"""Local, account-scoped assistant threads and typed, non-executing tools."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, cast

from artifacts.atomic import exclusive_file_lock, write_json_atomic

from .disk_browser import _is_private_path
from .source_browser import SourceBrowser
from .study_workspace import StudyWorkspace
from .workspace_tools import NotesEditor, account_notes_prefix, authorize_note

_COMMANDS = {
    "search": "Find local workspace references",
    "open": "Open a selected reference",
    "explain_no_trade": "Inspect recorded decision evidence",
    "explain_trade": "Inspect a recorded paper trade",
    "read_log": "Read a bounded Studio job log snapshot",
    "run_task": "Run an approved, fixed Studio contract test",
    "draft_seed": "Create a study draft with a different seed",
    "draft_strategy": "Create a strategy note draft",
    "create_test": "Create a test note draft",
    "preview_job": "Preview a registered job without launching",
    "compare_config": "Compare two local configuration references",
    "export": "Prepare a reproduction export reference",
}
_READ = frozenset(
    {
        "search",
        "open",
        "explain_no_trade",
        "explain_trade",
        "read_log",
        "compare_config",
        "preview_job",
        "export",
    }
)
_DRAFT = frozenset({"draft_seed", "draft_strategy", "create_test", "run_task"})
_MODES = {"Ask", "Plan", "Edit", "Run"}
_SECRET = re.compile(
    r"""(?ix)(password|passwd|api[_-]?key|token|secret|authorization)["']?\s*[:=]\s*["']?[^\s,"']+"""
)


def _now() -> str:
    """Return the current UTC time for a persisted assistant turn.

    Returns:
        Timezone-aware ISO timestamp.
    """
    return datetime.now(UTC).isoformat()


def _clean(value: str) -> str:
    """Redact credential-like assignments from text before local storage.

    Args:
        value: Text to inspect.

    Returns:
        Text with matched credential values replaced.
    """
    return _SECRET.sub(r"\1=[redacted]", value)


def _sanitize(value: Any) -> Any:
    """Recursively redact credential-like keys and text in model context.

    Args:
        value: Context value containing dictionaries, lists or text.

    Returns:
        Context with credential-like values redacted.
    """
    if isinstance(value, dict):
        return {
            k: "[redacted]"
            if re.search(r"(?i)password|passwd|api.?key|token|secret|authorization", str(k))
            else _sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return _clean(value) if isinstance(value, str) else value


def _id(value: str) -> str:
    """Validate the 32-character hexadecimal thread or request identifier.

    Args:
        value: Candidate identifier.

    Returns:
        Validated identifier.
    """
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("invalid assistant thread ID")
    return value


def _input_digest(command: str, args: dict[str, Any]) -> str:
    """Bind an approval to bounded, canonical command input.

    Args:
        command: Typed command identifier.
        args: JSON-compatible command arguments.

    Returns:
        SHA-256 digest of the command and its arguments.
    """
    raw = json.dumps(
        [command, args], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(raw) > 16384:
        raise ValueError("tool input exceeds limit")
    return hashlib.sha256(raw).hexdigest()


class AssistantWorkspace:
    """Persist local threads without granting model output execution authority."""

    def __init__(
        self, root: Path, *, resolver: Callable[..., Any] | None = None, model: Any = None
    ):
        """Bind local threads and optional integrations to a workspace.

        Args:
            root: Workspace containing the Studio thread storage.
            resolver: Optional handler for typed workspace references and actions.
            model: Optional local streaming model adapter.
        """
        self.root = root.resolve()
        self.directory = self.root / "logs/studio/assistant/threads"
        self.resolver = resolver
        self.model = model
        self.editor = NotesEditor(root)
        self._tasks: dict[str, Event] = {}
        self._lock = Lock()

    def commands(self) -> dict[str, str]:
        """Return the available typed commands.

        Returns:
            Command identifiers mapped to their descriptions.
        """
        return dict(_COMMANDS)

    def _path(self, identity: str) -> Path:
        """Locate a thread document using its validated identifier.

        Args:
            identity: Thread identifier.

        Returns:
            JSON document path in the thread directory.
        """
        return self.directory / f"{_id(identity)}.json"

    def _read(self, identity: str, account: str) -> dict[str, Any]:
        """Read a thread only for its owning workspace account.

        Args:
            identity: Thread identifier.
            account: Workspace account requesting the thread.

        Returns:
            Stored thread document.
        """
        record = cast(dict[str, Any], json.loads(self._path(identity).read_bytes()))
        if record["account"] != account:
            raise ValueError("thread belongs to another workspace")
        return record

    def _save(self, record: dict[str, Any]) -> None:
        """Atomically persist a thread document with private file permissions.

        Args:
            record: Thread document containing its validated identifier.
        """
        write_json_atomic(self._path(record["id"]), record, default=None, new_file_mode=0o600)

    def create_thread(
        self, account: str, mode: str = "Ask", name: str = "New thread"
    ) -> dict[str, Any]:
        """Create an isolated local thread.

        Args:
            account: Workspace account that owns the thread.
            mode: Initial Ask, Plan, Edit or Run mode.
            name: Display name, truncated to 120 characters.

        Returns:
            New thread document with an empty turn history.
        """
        if mode not in _MODES or not account or len(account) > 128:
            raise ValueError("invalid workspace or mode")
        record = {
            "id": uuid.uuid4().hex,
            "account": account,
            "mode": mode,
            "name": _clean(name[:120]),
            "pinned": False,
            "created": _now(),
            "turns": [],
            "parent": None,
        }
        self._save(record)
        return record

    def get_thread(self, identity: str, account: str) -> dict[str, Any]:
        """Read a thread belonging to the active workspace.

        Args:
            identity: Thread identifier.
            account: Workspace account that owns the thread.

        Returns:
            Thread document with abandoned responses marked interrupted.
        """
        record = self._read(identity, account)
        for turn in record["turns"]:
            if turn["status"] == "running" and identity not in self._tasks:
                turn["status"] = "interrupted"
        return record

    def list_threads(self, account: str) -> list[dict[str, Any]]:
        """List local threads for the active workspace.

        Args:
            account: Workspace account whose threads are visible.

        Returns:
            Up to 500 thread summaries, newest first.
        """
        if not self.directory.is_dir():
            return []
        rows = []
        for path in sorted(
            self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )[:500]:
            record = json.loads(path.read_bytes())
            if record["account"] == account:
                rows.append({k: record[k] for k in ("id", "name", "mode", "pinned", "created")})
        return rows

    def update_thread(
        self,
        identity: str,
        account: str,
        *,
        name: str | None = None,
        pinned: bool | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Rename, pin, or change the mode of an existing thread.

        Args:
            identity: Thread identifier.
            account: Workspace account that owns the thread.
            name: Replacement display name, if supplied.
            pinned: Replacement pin state, if supplied.
            mode: Replacement assistant mode, if supplied.

        Returns:
            Updated thread document.
        """
        with exclusive_file_lock(self.directory / "threads.lock"):
            record = self._read(identity, account)
            if mode is not None:
                if mode not in _MODES:
                    raise ValueError("invalid assistant mode")
                record["mode"] = mode
            if name is not None:
                record["name"] = _clean(name[:120])
            if pinned is not None:
                record["pinned"] = bool(pinned)
            self._save(record)
            return record

    def fork_thread(self, identity: str, account: str) -> dict[str, Any]:
        """Copy history without replaying commands.

        Args:
            identity: Thread identifier to fork.
            account: Workspace account that owns the thread.

        Returns:
            New thread document linked to its parent.
        """
        old = self.get_thread(identity, account)
        new = self.create_thread(account, old["mode"], old["name"] + " (fork)")
        new["parent"] = identity
        new["turns"] = old["turns"]
        self._save(new)
        return new

    def search(self, query: str, account: str, as_of: Any = None) -> list[dict[str, Any]]:
        """Search bounded local names without reading datasets or protected files.

        Args:
            query: Name fragment, optionally prefixed by a supported reference kind.
            account: Workspace account used to scope private notes and threads.
            as_of: Optional time bound for a trade search without a text filter.

        Returns:
            Up to 100 matching reference summaries.
        """
        query = query.lower().strip()[:120]
        kind = None
        match = re.match(r"^@(run|chart|file|trade|study)(?:\s+|$)", query)
        if match:
            kind, query = match.group(1), query[match.end() :].strip()
        if as_of is not None:
            if kind != "trade" or query:
                raise ValueError("As of search requires @trade without a text filter.")
            if self.resolver:
                return cast(
                    list[dict[str, Any]],
                    self.resolver(
                        "search", {"query": "", "kind": "trade", "as_of": as_of}, account
                    ),
                )
            return []
        rows = []
        base = self.root / "logs/studio/notes"
        visited = 0
        if kind in {None, "file"} and base.is_dir() and not base.is_symlink():
            for parent, dirs, files in os.walk(base, followlinks=False):
                visited += len(dirs) + len(files)
                if visited > 5000:
                    break
                dirs[:] = [
                    d
                    for d in dirs
                    if not (Path(parent) / d).is_symlink()
                    and not _is_private_path(self.root, Path(parent) / d)
                ]
                for name in files:
                    path = Path(parent) / name
                    relative = path.relative_to(self.root).as_posix()
                    if (
                        path.is_symlink()
                        or _is_private_path(self.root, path)
                        or query not in relative.lower()
                    ):
                        continue
                    try:
                        authorize_note(relative, account)
                        note = self.editor.read(relative)
                    except (ValueError, OSError, UnicodeError):
                        continue
                    rows.append(
                        {
                            "kind": "file",
                            "id": relative,
                            "sha256": note["sha256"],
                            "size_bytes": path.stat().st_size,
                            "as_of": _now(),
                        }
                    )
                    if len(rows) >= 100:
                        return rows
                if len(dirs) + len(files) > 5000:
                    break
        if kind is None:
            for thread in self.list_threads(account):
                if query in thread["name"].lower():
                    rows.append({"kind": "thread", "id": thread["id"], "as_of": thread["created"]})
        if kind == "file" or (kind is None and query):
            rows.extend(SourceBrowser(self.root).search(query))
        if self.resolver:
            rows.extend(self.resolver("search", {"query": query, "kind": kind}, account)[:100])
        return [r for r in rows if kind is None or r["kind"] == kind][:100]

    def _execute(self, mode: str, command: str, args: dict[str, Any], account: str) -> Any:
        """Dispatch a typed action within the current mode and account.

        Args:
            mode: Current thread mode.
            command: Registered command identifier.
            args: Command-specific inputs.
            account: Workspace account owning any local draft or reference.

        Returns:
            Local command result or the registered resolver's response.
        """
        if command not in _COMMANDS or not isinstance(args, dict):
            raise ValueError("unknown assistant command")
        if mode in {"Ask", "Plan"} and command not in _READ:
            raise ValueError("mode does not permit drafts")
        if command == "search":
            return self.search(str(args.get("query", "")), account, args.get("as_of"))
        if command == "open" and args.get("kind") == "file":
            path = str(args.get("id", ""))
            authorize_note(path, account)
            note = (
                self.editor.read(path)
                if path.startswith("logs/studio/notes/")
                else SourceBrowser(self.root).read(path)
            )
            if args.get("sha256") != note["sha256"]:
                raise ValueError("source changed")
            return {**note, "content": _clean(note["content"][:8192])}
        if command in {"draft_strategy", "create_test"}:
            name = str(args.get("name", ""))
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
                raise ValueError("invalid draft name")
            content = _clean(str(args.get("content", ""))[:8192])
            identity = uuid.uuid4().hex
            suffix = ".py" if command == "create_test" else ".yaml"
            relative = f"{account_notes_prefix(account)}/{name}-{identity[:8]}{suffix}"
            draft_path = self.editor._path(relative)
            from artifacts.atomic import write_text_atomic

            write_text_atomic(draft_path, content)
            return {
                "path": draft_path.relative_to(self.root).as_posix(),
                "kind": "draft",
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
        if command == "draft_seed":
            source = StudyWorkspace(self.root).read(str(args.get("revision", "")))
            seed = args.get("seed")
            if type(seed) is not int or seed < 0:
                raise ValueError("invalid seed")
            design = {**source["design"], "seeds": [seed]}
            return StudyWorkspace(self.root).save(
                study_id=source["study_id"], design=design, stage="draft"
            )
        if self.resolver:
            return self.resolver(command, args, account)
        raise ValueError("required evidence is unavailable")

    def request_approval(
        self, identity: str, account: str, command: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Record explicit, expiring approval for a bounded draft action.

        Args:
            identity: Thread identifier.
            account: Workspace account approving the action.
            command: Draft command to approve.
            args: Exact inputs bound to the approval digest.

        Returns:
            Approval record with its ID, impact and expiry.
        """
        if command not in _DRAFT or not isinstance(args, dict):
            raise ValueError("tool does not accept approval")
        with exclusive_file_lock(self.directory / "threads.lock"):
            record = self._read(identity, account)
            _input_digest(command, args)
            if record["mode"] not in {"Edit", "Run"}:
                raise ValueError("mode does not permit drafts")
            if command == "run_task" and record["mode"] != "Run":
                raise ValueError("registered tests require Run mode")
            approval = {
                "id": uuid.uuid4().hex,
                "actor": account,
                "command": command,
                "input_sha256": _input_digest(command, args),
                "impact": "run one registered contract test"
                if command == "run_task"
                else "local draft only",
                "expires": time.time() + 300,
                "used": False,
            }
            record.setdefault("approvals", {})[approval["id"]] = approval
            self._save(record)
            return approval

    def command(
        self,
        identity: str,
        account: str,
        command: str,
        args: dict[str, Any],
        *,
        approval_id: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a typed command once and persist its result.

        Args:
            identity: Thread identifier.
            account: Workspace account that owns the thread.
            command: Registered command identifier.
            args: Command-specific inputs.
            approval_id: Matching unexpired approval for a draft action.
            request_id: Optional idempotency identifier for the command.

        Returns:
            Persisted turn, including its command result.
        """
        _input_digest(command, args)
        with exclusive_file_lock(self.directory / "threads.lock"):
            record = self._read(identity, account)
            if request_id is not None:
                _id(request_id)
                previous = next(
                    (t for t in record["turns"] if t.get("request_id") == request_id), None
                )
                if previous:
                    if previous.get("input_sha256") != _input_digest(command, args):
                        raise ValueError("request identity was reused with different inputs")
                    return cast(dict[str, Any], previous)
            if len(record["turns"]) >= 200:
                raise ValueError("thread history limit reached")
            if command in _DRAFT:
                if command == "run_task" and record["mode"] != "Run":
                    raise ValueError("registered tests require Run mode")
                approval = record.get("approvals", {}).get(approval_id)
                if (
                    not approval
                    or approval["used"]
                    or approval["actor"] != account
                    or approval["command"] != command
                    or approval["input_sha256"] != _input_digest(command, args)
                    or approval["expires"] < time.time()
                    or record["mode"] not in {"Edit", "Run"}
                ):
                    raise ValueError("draft requires matching unexpired approval")
                approval["used"] = True
                self._save(record)
            result = self._execute(record["mode"], command, args, account)
            turn = {
                "id": uuid.uuid4().hex,
                "command": command,
                "status": "complete",
                "result": result,
                "at": _now(),
                "mode": record["mode"],
                "request_id": request_id,
                "input_sha256": _input_digest(command, args),
            }
            if record["mode"] == "Plan":
                turn["checklist"] = [
                    "Inspect the cited source",
                    "Review the proposed change",
                    "Use the relevant workspace action after approval",
                ]
            record["turns"].append(turn)
            self._save(record)
            return turn

    def start_model(
        self, identity: str, account: str, question: str, references: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Start an opt-in local answer using explicitly resolved references only.

        Args:
            identity: Thread identifier.
            account: Workspace account that owns the thread.
            question: User question, limited to 2,000 characters.
            references: Up to eight explicit references to resolve into context.

        Returns:
            Running turn record whose text and status are updated by the worker.
        """
        if self.model is None:
            raise ValueError("local model is disabled; use typed commands")
        if not isinstance(references, list) or len(references) > 8:
            raise ValueError("too many references")
        with exclusive_file_lock(self.directory / "threads.lock"):
            record = self._read(identity, account)
            if record["mode"] not in {"Ask", "Plan"} or len(record["turns"]) >= 200:
                raise ValueError("model answers require Ask or Plan mode")
            context = [self._execute(record["mode"], "open", ref, account) for ref in references]
            prompt = json.dumps(
                _sanitize({"question": question[:2000], "sources": context}), default=str
            )
            if len(prompt.encode()) > 8192:
                raise ValueError("explicit context exceeds model budget")
            with self._lock:
                if identity in self._tasks:
                    raise ValueError("thread already has an active response")
                stop = self._tasks[identity] = Event()
            turn = {
                "id": uuid.uuid4().hex,
                "status": "running",
                "text": "",
                "at": _now(),
                "mode": record["mode"],
                "sources": references,
                "question": _clean(question[:2000]),
            }
            record["turns"].append(turn)
            try:
                self._save(record)
            except BaseException:
                with self._lock:
                    self._tasks.pop(identity, None)
                raise

        def run() -> None:
            """Stream the local answer and persist the final model receipt."""

            def emit(fragment: str) -> None:
                """Append a bounded, redacted fragment to the active turn.

                Args:
                    fragment: Text received from the local model stream.
                """
                with exclusive_file_lock(self.directory / "threads.lock"):
                    current = self._read(identity, account)
                    item = next(t for t in current["turns"] if t["id"] == turn["id"])
                    item["text"] = _clean((item["text"] + fragment)[:8192])
                    self._save(current)

            try:
                receipt = self.model.stream(prompt, stop, emit)
            except Exception:
                receipt = {"status": "failed"}
            try:
                with exclusive_file_lock(self.directory / "threads.lock"):
                    current = self._read(identity, account)
                    item = next(t for t in current["turns"] if t["id"] == turn["id"])
                    item["status"] = receipt.get("status", "failed")
                    item["receipt"] = {
                        k: receipt[k] for k in ("model", "digest", "status") if k in receipt
                    }
                    self._save(current)
            except OSError:
                pass
            finally:
                with self._lock:
                    self._tasks.pop(identity, None)

        Thread(target=run, daemon=True).start()
        return turn

    def stop(self, identity: str, account: str) -> None:
        """Cancel only the assistant response, never a job or allocation.

        Args:
            identity: Thread identifier.
            account: Workspace account that owns the thread.
        """
        self._read(identity, account)
        with self._lock:
            event = self._tasks.get(identity)
            if event:
                event.set()

    def resume(self, identity: str, account: str) -> dict[str, Any]:
        """Start a new answer for an interrupted response without replaying tools.

        Args:
            identity: Thread identifier.
            account: Workspace account that owns the thread.

        Returns:
            New running turn using the interrupted question and references.
        """
        record = self.get_thread(identity, account)
        turn = record["turns"][-1] if record["turns"] else {}
        if (
            turn.get("status") not in {"stopped", "interrupted", "timeout", "failed"}
            or "question" not in turn
        ):
            raise ValueError("no interrupted local response")
        return self.start_model(identity, account, turn["question"], turn["sources"])
