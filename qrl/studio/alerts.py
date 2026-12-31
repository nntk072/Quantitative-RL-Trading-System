"""Scoped price alerts and persistent notification history for Studio."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from artifacts.invariants import require

_CONDITIONS = frozenset({"crosses_above", "crosses_below", "greater_than", "less_than"})
_SCOPES = frozenset({"replay", "demo", "live"})
_OBSERVATIONS = frozenset({"tick", "close"})


def _matches(condition: str, previous: float, current: float, target: float) -> bool:
    """Evaluate a threshold using consecutive observed prices.

    Args:
        condition: Validated crossing or level comparison.
        previous: Price from the preceding observation.
        current: Price from the current observation.
        target: Rule threshold in the same price units.

    Returns:
        Whether the current observation satisfies the rule.
    """
    if condition == "crosses_above":
        return previous < target <= current
    if condition == "crosses_below":
        return previous > target >= current
    return current >= target if condition == "greater_than" else current <= target


class StudioAlertEngine:
    """Store rules and deduplicated notifications in one transactional database."""

    def __init__(self, path: Path | None = None) -> None:
        """Open the alert database and initialize its tables.

        Args:
            path: Persistent SQLite file, or ``None`` for an in-memory database.
        """
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._lock = threading.RLock()
        with self._db:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS rules (id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS news_watches (id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS notifications (
                    id TEXT PRIMARY KEY, rule_id TEXT NOT NULL, event_id TEXT NOT NULL,
                    body TEXT NOT NULL, hidden INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(rule_id, event_id)
                );
            """)

    def create_rule(
        self,
        *,
        symbol: str,
        condition: str,
        target_price: float,
        message: str = "",
        once: bool = True,
        source: str = "demo",
        scope: str = "replay",
        observation: str = "close",
        timeframe: str = "M15",
        max_age_seconds: float = 60,
        stream_id: str = "",
    ) -> dict[str, Any]:
        """Register a rule for a specific source and observation stream.

        Args:
            symbol: Instrument identifier for the rule.
            condition: Crossing or level comparison from the supported conditions.
            target_price: Threshold in the source's price units.
            message: Optional text displayed when the rule triggers.
            once: Deactivate the rule after its first notification.
            source: Feed provider identifier.
            scope: Demo, replay or live observation scope.
            observation: Tick or closed-bar observation type.
            timeframe: Chart timeframe identifier.
            max_age_seconds: Maximum accepted age of an observation in seconds.
            stream_id: Optional source location identifying the chart stream.

        Returns:
            Persisted rule with its generated alert ID and initial state.
        """
        symbol, condition, source = (
            symbol.strip().upper(),
            condition.strip().lower(),
            source.strip().lower(),
        )
        require(bool(symbol and source and timeframe.strip()), "alert identity is required")
        require(
            condition in _CONDITIONS and scope in _SCOPES and observation in _OBSERVATIONS,
            "invalid alert condition or scope",
        )
        target, age = float(target_price), float(max_age_seconds)
        require(
            math.isfinite(target) and math.isfinite(age) and age > 0, "invalid alert price or age"
        )
        rule = dict(
            alert_id=uuid.uuid4().hex,
            symbol=symbol,
            condition=condition,
            target_price=target,
            message=message.strip() or f"{symbol} {condition} {target}",
            once=bool(once),
            active=True,
            muted=False,
            source=source,
            scope=scope,
            observation=observation,
            timeframe=timeframe.upper(),
            max_age_seconds=age,
            stream_id=stream_id,
            created_at_utc=datetime.now(UTC).isoformat(),
            triggered_at_utc=None,
            trigger_count=0,
        )
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO rules VALUES (?, ?)", (rule["alert_id"], json.dumps(rule))
            )
        return rule

    def delete_rule(self, alert_id: str) -> bool:
        """Delete a rule without removing its notification history.

        Args:
            alert_id: Identifier of the rule to delete.

        Returns:
            Whether a rule was removed.
        """
        with self._lock, self._db:
            return (
                self._db.execute("DELETE FROM rules WHERE id = ?", (alert_id.strip(),)).rowcount > 0
            )

    def list_rules(self) -> list[dict[str, Any]]:
        """Return stored rules in insertion order.

        Returns:
            Rule documents including their active and muted states.
        """
        with self._lock:
            return [
                json.loads(row[0])
                for row in self._db.execute("SELECT body FROM rules ORDER BY rowid")
            ]

    def mute_rule(self, alert_id: str, muted: bool) -> bool:
        """Change notification muting for an existing rule.

        Args:
            alert_id: Identifier of the rule to update.
            muted: Whether new notifications should be marked muted.

        Returns:
            Whether the rule exists.
        """
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT body FROM rules WHERE id = ?", (alert_id,)).fetchone()
            if not row:
                return False
            rule = json.loads(row[0])
            rule["muted"] = bool(muted)
            self._db.execute("UPDATE rules SET body = ? WHERE id = ?", (json.dumps(rule), alert_id))
            return True

    def notifications(self) -> list[dict[str, Any]]:
        """Read the most recent visible notifications.

        Returns:
            Up to 200 notifications in reverse insertion order.
        """
        with self._lock:
            return [
                json.loads(row[0])
                for row in self._db.execute(
                    "SELECT body FROM notifications WHERE hidden = 0 ORDER BY rowid DESC LIMIT 200"
                )
            ]

    def hide_notification(self, notification_id: str) -> bool:
        """Hide a notification from the visible list while retaining its record.

        Args:
            notification_id: Identifier of the notification to hide.

        Returns:
            Whether the notification exists.
        """
        with self._lock, self._db:
            return (
                self._db.execute(
                    "UPDATE notifications SET hidden = 1 WHERE id = ?", (notification_id,)
                ).rowcount
                > 0
            )

    def notification(self, notification_id: str) -> dict[str, Any] | None:
        """Return a recorded notification for a read-only event view.

        Args:
            notification_id: Identifier of the recorded notification.

        Returns:
            Notification document, or ``None`` when it is absent.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT body FROM notifications WHERE id = ?", (notification_id,)
            ).fetchone()
            return json.loads(row[0]) if row else None

    def watch_news(
        self,
        event: dict[str, Any],
        *,
        symbol: str,
        source: str,
        scope: str,
        timeframe: str,
        stream_id: str = "",
    ) -> dict[str, Any]:
        """Watch a server-provided calendar event in one chart scope.

        Args:
            event: Calendar event containing UTC time and summary.
            symbol: Instrument identifier for the watch.
            source: Feed provider identifier.
            scope: Demo, replay or live observation scope.
            timeframe: Chart timeframe identifier.
            stream_id: Source location identifying the chart stream.

        Returns:
            Watch document keyed by the event and chart identity.
        """
        require(scope in _SCOPES and bool(symbol and source and timeframe), "invalid news scope")
        require(
            bool(event.get("utc_time") and event.get("summary")), "calendar event is incomplete"
        )
        event_hash = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
        key = hashlib.sha256(
            json.dumps([event_hash, symbol.upper(), source, scope, timeframe, stream_id]).encode()
        ).hexdigest()
        watch = dict(
            id=key,
            event_hash=event_hash,
            symbol=symbol.upper(),
            source=source,
            scope=scope,
            timeframe=timeframe.upper(),
            stream_id=stream_id,
            event=event,
        )
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO news_watches VALUES (?, ?)", (key, json.dumps(watch))
            )
        return watch

    def evaluate_news(
        self,
        events: list[dict[str, Any]],
        *,
        symbol: str,
        source: str,
        scope: str,
        timeframe: str,
        as_of: str,
        stream_id: str = "",
        feed_identity: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Publish watched calendar events only within their matching chart clock.

        Args:
            events: Server-provided calendar events available at this observation.
            symbol: Instrument identifier for the chart.
            source: Feed provider identifier.
            scope: Demo, replay or live observation scope.
            timeframe: Chart timeframe identifier.
            as_of: ISO timestamp of the chart clock for demo or replay.
            stream_id: Source location identifying the chart stream.
            feed_identity: Optional source identity retained with the notification.

        Returns:
            Newly inserted notifications for matching watched events.
        """
        reference = (
            datetime.now(UTC)
            if scope == "live"
            else datetime.fromisoformat(as_of.replace("Z", "+00:00"))
        )
        hashes = {
            hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest() for e in events
        }
        notices = []
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            for key, body in self._db.execute("SELECT id, body FROM news_watches").fetchall():
                watch = json.loads(body)
                if (
                    watch["event_hash"] not in hashes
                    or watch["symbol"] != symbol.upper()
                    or watch["source"] != source
                    or watch["scope"] != scope
                    or watch["timeframe"] != timeframe.upper()
                    or watch["stream_id"] != stream_id
                ):
                    continue
                try:
                    event_time = datetime.fromisoformat(
                        watch["event"]["utc_time"].replace("Z", "+00:00")
                    )
                    age = (reference - event_time).total_seconds()
                except (ValueError, TypeError):
                    continue
                if age < 0 or age > (60 if scope == "live" else 86400):
                    continue
                nid = uuid.uuid4().hex
                notice = dict(
                    id=nid,
                    alert_id=key,
                    event_id=watch["event_hash"],
                    symbol=symbol.upper(),
                    source=source,
                    scope=scope,
                    timeframe=timeframe,
                    stream_id=stream_id,
                    event_time=event_time.isoformat(),
                    message=watch["event"]["summary"],
                    kind="news",
                    muted=False,
                    feed_identity=feed_identity,
                    created_at_utc=datetime.now(UTC).isoformat(),
                )
                inserted = self._db.execute(
                    "INSERT OR IGNORE INTO notifications(id, rule_id, event_id, body) VALUES (?, ?, ?, ?)",
                    (nid, key, watch["event_hash"], json.dumps(notice)),
                ).rowcount
                if inserted:
                    notices.append(notice)
        return notices

    def evaluate_price(
        self,
        *,
        symbol: str,
        prev_price: float,
        current_price: float,
        source: str = "demo",
        scope: str = "replay",
        observation: str = "close",
        timeframe: str = "M15",
        event_id: str = "",
        event_time: str | None = None,
        as_of: str | None = None,
        stream_id: str = "",
        feed_identity: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate one observation. Scoped callers supply a stable source event ID and time.

        Args:
            symbol: Instrument identifier for the observation.
            prev_price: Previous price in source units.
            current_price: Observed price in the same units.
            source: Feed provider identifier.
            scope: Demo, replay or live observation scope.
            observation: Tick or closed-bar observation type.
            timeframe: Chart timeframe identifier.
            event_id: Stable source event identifier for notification deduplication.
            event_time: ISO timestamp of the source observation.
            as_of: ISO chart-clock timestamp for demo or replay.
            stream_id: Source location identifying the chart stream.
            feed_identity: Optional source identity retained with the notification.

        Returns:
            Rules that triggered, each with its newly recorded notification.
        """
        previous, current = float(prev_price), float(current_price)
        if not math.isfinite(previous) or not math.isfinite(current):
            return []
        now = datetime.now(UTC)
        observed: datetime | None = None
        if event_time:
            try:
                observed = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
                reference = (
                    datetime.fromisoformat(as_of.replace("Z", "+00:00"))
                    if as_of and scope != "live"
                    else now
                )
                if observed.tzinfo is None or reference.tzinfo is None:
                    return []
                age = (reference - observed).total_seconds()
            except ValueError:
                return []
        else:
            age = None
        triggered = []
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            rows = self._db.execute("SELECT id, body FROM rules").fetchall()
            for rule_id, body in rows:
                rule = json.loads(body)
                if (
                    not rule["active"]
                    or rule["symbol"] != symbol.strip().upper()
                    or rule["source"] != source.strip().lower()
                    or rule["scope"] != scope
                    or rule["observation"] != observation
                    or rule["timeframe"] != timeframe.upper()
                    or rule.get("stream_id", "") != stream_id
                ):
                    continue
                if age is not None and (age < 0 or age > rule["max_age_seconds"]):
                    continue
                if scope == "live" and observed is not None:
                    created = datetime.fromisoformat(rule["created_at_utc"])
                    if observed < created:
                        continue
                if not _matches(rule["condition"], previous, current, rule["target_price"]):
                    continue
                eid = event_id or uuid.uuid4().hex
                nid = uuid.uuid4().hex
                notice = dict(
                    id=nid,
                    alert_id=rule_id,
                    event_id=eid,
                    symbol=rule["symbol"],
                    source=rule["source"],
                    scope=scope,
                    timeframe=rule["timeframe"],
                    observation=observation,
                    event_time=event_time,
                    price=current,
                    stream_id=stream_id,
                    feed_identity=feed_identity,
                    message=rule["message"],
                    muted=rule["muted"],
                    created_at_utc=now.isoformat(),
                )
                inserted = self._db.execute(
                    "INSERT OR IGNORE INTO notifications(id, rule_id, event_id, body) VALUES (?, ?, ?, ?)",
                    (nid, rule_id, eid, json.dumps(notice)),
                ).rowcount
                if not inserted:
                    continue
                rule["trigger_count"] += 1
                rule["triggered_at_utc"] = now.isoformat()
                if rule["once"]:
                    rule["active"] = False
                self._db.execute(
                    "UPDATE rules SET body = ? WHERE id = ?", (json.dumps(rule), rule_id)
                )
                triggered.append({**rule, "notification": notice})
        return triggered
