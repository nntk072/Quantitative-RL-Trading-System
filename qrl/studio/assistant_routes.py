"""Studio HTTP adapters for local assistant and workspace tools."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from .assistant import AssistantWorkspace, _clean
from .disk_browser import _is_private_path
from .local_assistant_model import ManagedLocalModel
from .notebook import StudioNotebook
from .reference_index import RunReferenceIndex
from .source_browser import SourceBrowser
from .source_edits import SourceEdits
from .study_workspace import StudyWorkspace
from .workspace_tools import NotesEditor, SnapshotExplorer, WorkspaceDrafts, authorize_note


def _digest(raw: bytes) -> str:
    """Hash the exact bytes used for a source reference.

    Args:
        raw: Unparsed input bytes or timestamp values.

    Returns:
        Hexadecimal SHA-256 of the source bytes.
    """
    return hashlib.sha256(raw).hexdigest()


def _timestamp(value: Any) -> float:
    """Parse a finite timestamp for point-in-time reference filtering.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        Finite timestamp in seconds.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError("invalid timestamp") from exc
    elif isinstance(value, str):
        try:
            result = float(value)
        except ValueError:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("timestamp requires timezone") from None
            result = parsed.timestamp()
    else:
        raise ValueError("timestamp unavailable")
    if not math.isfinite(result):
        raise ValueError("invalid timestamp")
    return result


def _run_ref(root: Path, relative: str) -> dict[str, Any]:
    """Resolve a run reference inside the public outputs tree.

    Args:
        root: Repository root containing the registered artifacts.
        relative: Path relative to the permitted workspace root.

    Returns:
        Validated run reference and its content identity.
    """
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.is_relative_to("outputs"):
        raise ValueError("invalid run reference")
    target = root
    for part in path.parts:
        target /= part
        if target.is_symlink() or _is_private_path(root, target):
            raise ValueError("aliased run reference")
    manifest = target / "run_manifest.json"
    if (
        manifest.is_symlink()
        or not manifest.is_file()
        or manifest.stat().st_nlink != 1
        or manifest.stat().st_size > 2 * 1024**2
    ):
        raise ValueError("run manifest unavailable")
    raw = manifest.read_bytes()
    return {
        "kind": "run",
        "id": relative,
        "sha256": _digest(raw),
        "size_bytes": len(raw),
        "as_of": datetime.fromtimestamp(manifest.stat().st_mtime, UTC).isoformat(),
        "scope": "manifest metadata only",
    }


def _registered_config(root: Path, run: str) -> tuple[str, str]:
    """Read a saved config only from an independently registered run.

    Args:
        root: Repository root containing the registered artifacts.
        run: Registered run identity.

    Returns:
        Saved configuration and its registered digest.
    """
    import yaml

    from .admission import _registry
    from .governance import _redact_mapping

    ref = _run_ref(root, run)
    records = [r for r in _registry(root).get("result_runs", []) if r.get("run") == run]
    if len(records) != 1 or records[0].get("run_manifest_sha256") != ref["sha256"]:
        raise ValueError("run configuration is not independently registered")
    directory = root / run
    manifest_raw = (directory / "run_manifest.json").read_bytes()
    if _digest(manifest_raw) != ref["sha256"]:
        raise ValueError("run manifest changed")
    manifest = json.loads(manifest_raw)
    config = directory / "config.yaml"
    if (
        config.is_symlink()
        or not config.is_file()
        or config.stat().st_nlink != 1
        or config.stat().st_size > 256 * 1024
    ):
        raise ValueError("saved configuration unavailable")
    raw = config.read_bytes()
    if _digest(raw) != manifest.get("config", {}).get("sha256"):
        raise ValueError("saved configuration identity differs")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("invalid saved configuration")
    return _digest(raw), json.dumps(_redact_mapping(value), indent=2, sort_keys=True)


class AssistantSources:
    """Resolve references from the current workspace without exposing raw data."""

    def __init__(self, state: Any):
        """Bind reference resolution to the current Studio state.

        Args:
            state: Resolved state used by the caller.
        """
        self.state = state
        self.root = state.repo_root

    def _trade(self, account: str, as_of: Any = None) -> list[dict[str, Any]]:
        """Resolve the account’s paper events up to the requested cutoff.

        Args:
            account: Paper account identifier that owns the requested operation.
            as_of: Latest event timestamp included in the reference.

        Returns:
            Account-scoped paper events visible at the cutoff.
        """
        from dataclasses import asdict, is_dataclass

        cutoff = _timestamp(as_of) if as_of is not None else None
        session = self.state.account_registry.session(account)
        rows = []
        events = [(event, "paper rejection") for event in session.order_rejections[-100:]]
        events.extend(
            (
                asdict(trade) if is_dataclass(trade) and not isinstance(trade, type) else trade,
                "closed paper trade",
            )
            for trade in getattr(session, "trades", [])[-100:]
        )
        for event, scope in events:
            if cutoff is not None:
                try:
                    if _timestamp(event.get("exit_time", event.get("time"))) > cutoff:
                        continue
                except (ValueError, TypeError, OverflowError):
                    continue
            raw = json.dumps(event, sort_keys=True, default=str).encode()
            rows.append(
                {
                    "kind": "trade",
                    "id": _digest(raw),
                    "sha256": _digest(raw),
                    "as_of": str(event.get("exit_time", event.get("time", "unknown"))),
                    "scope": scope,
                    "size_bytes": len(raw),
                    "event": event,
                }
            )
        return rows

    def _chart(self) -> dict[str, Any]:
        """Describe the active chart without exposing its underlying files.

        Returns:
            Reference containing active chart metadata and its digest.
        """
        chart = self.state.active_symbol + ":" + self.state.active_timeframe
        identity = {"chart": chart, "feed": self.state.active_feed_identity}
        return {
            "kind": "chart",
            "id": chart,
            "sha256": _digest(json.dumps(identity, sort_keys=True).encode()),
            "scope": "chart metadata only",
        }

    def __call__(self, command: str, args: dict[str, Any], account: str) -> Any:
        """Resolve a typed command against the active account workspace.

        Args:
            command: Typed command requested by the interface.
            args: Arguments supplied to the registered command.
            account: Paper account identifier that owns the requested operation.

        Returns:
            Result of the requested typed command.
        """
        if command == "search":
            query = str(args.get("query", "")).lower()
            kind = args.get("kind")
            rows = []
            for study in StudyWorkspace(self.root).list() if kind in {None, "study"} else []:
                if query in study["study_id"].lower():
                    rows.append(
                        {
                            "kind": "study",
                            "id": study["revision"],
                            "name": study["study_id"],
                            "sha256": study["revision"],
                            "scope": "workspace draft",
                        }
                    )
            base = self.root / "outputs"
            visited = 0
            index = RunReferenceIndex(self.root)
            if kind not in {None, "run"}:
                pass
            elif index.path.is_file():
                rows.extend(index.search(query))
            elif base.is_dir() and not base.is_symlink():
                for parent, dirs, files in os.walk(base, followlinks=False):
                    visited += len(dirs) + len(files)
                    if visited > 5000:
                        break
                    depth = len(Path(parent).relative_to(base).parts)
                    dirs[:] = (
                        [d for d in dirs if not (Path(parent) / d).is_symlink()]
                        if depth < 3
                        else []
                    )
                    if "run_manifest.json" in files:
                        rel = Path(parent).relative_to(self.root).as_posix()
                        if query in rel.lower():
                            with suppress(ValueError):
                                rows.append(_run_ref(self.root, rel))
                    if len(rows) >= 100:
                        break
                    if depth == 0:
                        dirs[:] = dirs[:200]
            if kind in {None, "trade"}:
                rows.extend(r for r in self._trade(account, args.get("as_of")) if query in r["id"])
            chart = self._chart()
            if kind in {None, "chart"} and query in chart["id"].lower():
                rows.append(chart)
            return rows[:100]
        if command == "open":
            kind, identity = args.get("kind"), str(args.get("id", ""))
            if kind == "run":
                ref = _run_ref(self.root, identity)
            elif kind == "study":
                study = StudyWorkspace(self.root).read(identity)
                ref = {"kind": kind, "id": identity, "sha256": identity, "design": study["design"]}
            elif kind == "trade":
                trade_ref = next(
                    (r for r in self._trade(account, args.get("as_of")) if r["id"] == identity),
                    None,
                )
                if trade_ref is None:
                    raise ValueError("paper event unavailable")
                ref = trade_ref
            elif kind == "chart":
                ref = self._chart()
                if identity != ref["id"]:
                    raise ValueError("chart changed")
            else:
                raise ValueError("unsupported source")
            if args.get("sha256") != ref["sha256"]:
                raise ValueError("source changed")
            return ref
        if command == "explain_no_trade":
            event = next(
                (
                    r
                    for r in self._trade(account, args.get("as_of"))
                    if r["id"] == args.get("event_id") and r["scope"] == "paper rejection"
                ),
                None,
            )
            if event is None:
                return {"status": "unknown", "reason": "No matching recorded rejection"}
            return {
                "status": "recorded_rejection",
                "citation": {k: v for k, v in event.items() if k != "event"},
                "reason": event["event"].get("reason"),
            }
        if command == "explain_trade":
            event = next(
                (
                    r
                    for r in self._trade(account, args.get("as_of"))
                    if r["id"] == args.get("event_id") and r["scope"] == "closed paper trade"
                ),
                None,
            )
            if event is None:
                return {"status": "unknown", "reason": "No matching recorded trade"}
            return {
                "status": "recorded_trade",
                "citation": {k: v for k, v in event.items() if k != "event"},
                "trade": event["event"],
            }
        if command == "read_log":
            if args.get("as_of") is not None:
                raise ValueError("Job log snapshots do not support historical cutoffs.")
            job_id = str(args.get("job_id", ""))
            if not job_id or len(job_id) > 80 or not job_id.replace("-", "").isalnum():
                raise ValueError("invalid job identifier")
            job = self.state.job_manager.get_job(job_id)
            if job is None:
                return {"status": "unknown", "reason": "Job unavailable"}
            lines = [
                _clean(str(line).replace(str(self.root), "<workspace>"))[:1000]
                for line in job.get("log_lines", [])[-100:]
            ]
            if not lines:
                return {"status": "unknown", "reason": "No captured log lines", "job_id": job_id}
            raw = json.dumps(lines, sort_keys=True).encode()
            return {
                "status": "snapshot",
                "job_id": job_id,
                "sha256": _digest(raw),
                "lines": lines,
                "job_status": job["status"],
            }
        if command == "run_task":
            from .workspace_tasks import run_workspace_task

            if set(args) != {"task"}:
                raise ValueError("Registered tests do not accept arguments.")
            return run_workspace_task(self.root, str(args.get("task", "")))
        if command == "preview_job":
            from .governance import build_action_preview

            return build_action_preview(self.root, args)
        if command == "compare_config":
            import difflib

            left, right = (
                _registered_config(self.root, str(args.get(k, ""))) for k in ("left", "right")
            )
            return {
                "left": left[0],
                "right": right[0],
                "diff": "".join(
                    difflib.unified_diff(left[1].splitlines(True), right[1].splitlines(True))
                )[:8192],
            }
        if command == "export":
            ref = _run_ref(self.root, str(args.get("run", "")))
            return {"status": "preview_only", "source": ref, "action": "/api/results/export"}
        raise ValueError("required evidence is unavailable")


def make_assistant(state: Any) -> AssistantWorkspace:
    """Enable a local model only when explicitly configured by the operator.

    Args:
        state: Resolved state used by the caller.

    Returns:
        Local assistant workspace configured for this Studio state.
    """
    name = os.environ.get("QRL_STUDIO_LOCAL_MODEL")
    executable = os.environ.get("QRL_STUDIO_LOCAL_MODEL_EXECUTABLE")
    directory = os.environ.get("QRL_STUDIO_LOCAL_MODEL_DIRECTORY")
    model = None
    if name and executable and directory:
        import yaml

        try:
            program, models = Path(executable), Path(directory)
            if not (
                sys.platform == "linux"
                and program.is_absolute()
                and program.is_file()
                and os.access(program, os.X_OK)
                and models.is_absolute()
                and models.is_dir()
            ):
                raise ValueError("invalid local model paths")
            config = yaml.safe_load((state.repo_root / "config/base/default.yaml").read_text())
            budget = config["studio"]["local_assistant"]["memory_bytes"]
            model = ManagedLocalModel(
                name, executable=program, models_directory=models, memory_bytes=int(budget)
            )
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            logging.getLogger(__name__).warning("Local model configuration is unavailable")
    return AssistantWorkspace(state.repo_root, resolver=AssistantSources(state), model=model)


def assistant_get(state: Any, query: dict[str, list[str]]) -> dict[str, Any]:
    """Read local thread, command, or notebook metadata.

    Args:
        state: Resolved state used by the caller.
        query: Search or request parameters supplied by the interface.

    Returns:
        Requested local thread, command, or notebook metadata.
    """
    app = state.assistant
    account = state.account_registry.active_account_id
    identity = query.get("id", [None])[0]
    if query.get("draft"):
        return WorkspaceDrafts(state.repo_root).read(account, query["draft"][0])
    if query.get("notebook"):
        return StudioNotebook(state.repo_root).read(account, query["notebook"][0])
    if identity:
        return cast(dict[str, Any], app.get_thread(identity, account))
    return {
        "threads": app.list_threads(account),
        "commands": app.commands(),
        "model_enabled": app.model is not None,
        "model_budget": {
            "context_bytes": 8192,
            "timeout_seconds": 60,
            "gpu": False,
            "memory_bytes": app.model.memory_bytes,
        }
        if app.model is not None
        else None,
    }


def assistant_post(state: Any, payload: dict[str, Any]) -> Any:
    """Dispatch only explicit typed actions in the active account workspace.

    Args:
        state: Resolved state used by the caller.
        payload: Validated request or serialized state to process.

    Returns:
        Result of the validated action.
    """
    app = state.assistant
    account = state.account_registry.active_account_id
    action = payload.get("action")
    identity = str(payload.get("id", ""))
    if action == "draft_save":
        return WorkspaceDrafts(state.repo_root).save(
            account, str(payload.get("kind", "")), payload.get("value"), payload.get("revision")
        )
    if action == "create":
        return app.create_thread(
            account, str(payload.get("mode", "Ask")), str(payload.get("name", "New thread"))
        )
    if action == "update":
        return app.update_thread(
            identity,
            account,
            name=payload.get("name"),
            pinned=payload.get("pinned"),
            mode=payload.get("mode"),
        )
    if action == "fork":
        return app.fork_thread(identity, account)
    if action == "approval":
        return app.request_approval(
            identity, account, str(payload.get("command", "")), payload.get("args", {})
        )
    if action == "command":
        return app.command(
            identity,
            account,
            str(payload.get("command", "")),
            payload.get("args", {}),
            approval_id=payload.get("approval_id"),
            request_id=payload.get("request_id"),
        )
    if action == "model":
        return app.start_model(
            identity, account, str(payload.get("question", "")), payload.get("references", [])
        )
    if action == "stop":
        app.stop(identity, account)
        return {"status": "stop_requested"}
    if action == "resume":
        return app.resume(identity, account)
    if action == "rebuild_index":
        return RunReferenceIndex(state.repo_root).rebuild()
    if action == "query":
        return SnapshotExplorer(state.repo_root).query(
            str(payload.get("path", "")),
            payload.get("columns", []),
            limit=payload.get("limit", 100),
            filters=payload.get("filters"),
        )
    if action == "stale":
        return {"stale": SnapshotExplorer(state.repo_root).is_stale(payload.get("view", {}))}
    if action == "notebook_save":
        return StudioNotebook(state.repo_root).save(
            account, str(payload.get("name", "")), payload.get("cells", []), payload.get("revision")
        )
    if action == "notebook_run":
        return StudioNotebook(state.repo_root).run(
            account,
            str(payload.get("name", "")),
            str(payload.get("revision", "")),
            str(payload.get("cell_id", "")),
        )
    editor = NotesEditor(state.repo_root)
    if action == "editor_tree":
        if "directory" in payload:
            return SourceBrowser(state.repo_root).directory(str(payload["directory"]))
        return {
            "sources": SourceBrowser(state.repo_root).search(str(payload.get("query", ""))),
            "notes": [
                r
                for r in app.search("@file " + str(payload.get("query", "")), account)
                if r["id"].startswith("logs/studio/notes/")
            ][:100],
        }
    if action == "editor_copy":
        return SourceBrowser(state.repo_root).draft(
            str(payload.get("path", "")), str(payload.get("sha256", "")), account
        )
    if action == "editor_check":
        import ast

        note = editor.read(str(payload.get("path", "")))
        authorize_note(note["path"], account)
        if not note["path"].endswith(".py"):
            return {"output": "Only Python syntax checks are supported.", "passed": False}
        try:
            ast.parse(note["content"])
        except SyntaxError as exc:
            return {"output": f"Syntax error at line {exc.lineno}: {exc.msg}", "passed": False}
        return {"output": "Python syntax check passed.", "passed": True}
    if action == "editor_read":
        path = str(payload.get("path", ""))
        authorize_note(path, account)
        if not path.startswith("logs/studio/notes/"):
            return SourceBrowser(state.repo_root).read(path)
        note = editor.read(path)
        source = SourceEdits(state.repo_root).binding(path, account)
        if source:
            note["source_path"] = source
        if note["path"].endswith(".py"):
            import ast

            try:
                tree = ast.parse(note["content"])
                note["symbols"] = [
                    {"name": n.name, "line": n.lineno}
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]
                note["diagnostics"] = []
            except SyntaxError as exc:
                note["symbols"] = []
                note["diagnostics"] = [{"line": exc.lineno, "message": exc.msg}]
        return note
    if action == "editor_preview":
        authorize_note(str(payload.get("path", "")), account)
        return editor.preview(
            str(payload.get("path", "")),
            str(payload.get("sha256", "")),
            str(payload.get("content", "")),
            actor=account,
        )
    if action == "editor_apply":
        return editor.apply(
            str(payload.get("proposal", "")), actor=account, hunks=payload.get("hunks")
        )
    if action == "editor_undo":
        editor.undo(str(payload.get("revision", "")), actor=account)
        return {"status": "restored"}
    if action == "source_preview":
        return SourceEdits(state.repo_root).preview(str(payload.get("path", "")), account)
    if action == "source_revisions":
        return {"revisions": SourceEdits(state.repo_root).active(account)}
    if action == "source_apply":
        return SourceEdits(state.repo_root).apply(str(payload.get("proposal", "")), account)
    if action == "source_undo":
        SourceEdits(state.repo_root).undo(str(payload.get("revision", "")), account)
        return {"status": "restored"}
    raise ValueError("unknown workspace action")
