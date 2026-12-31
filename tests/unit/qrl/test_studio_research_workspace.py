"""Contracts for Studio research views, local drafts and verified evidence."""

import io
import json
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from qrl.studio.alerts import StudioAlertEngine
from qrl.studio.bundle import BUNDLE_VERSION, verify_bundle
from qrl.studio.coverage import inspect_coverage
from qrl.studio.development_hpo import run_development_hpo
from qrl.studio.feature_evidence import evaluate_registered_feature, verify_feature_promotion
from qrl.studio.feature_lab import _expression_sha256
from qrl.studio.governance import _load_study_catalog_cached
from qrl.studio.ledger_results import compare_seed_pairs, ledger_results
from qrl.studio.reproduction import build_reproduction, verify_reproduction
from qrl.studio.script_engine import run_qrl_script
from qrl.studio.strategy_builder import NoCodeStrategySpec, RuleCondition, evaluate_custom_strategy
from qrl.studio.study_workspace import StudyWorkspace

from artifacts.identity import file_sha256
from artifacts.invariants import InvariantViolationError
from evaluation.ledger.schema import EpisodeLedgerSpec
from evaluation.ledger.writer import write_episode_ledger
from experiments.hpo.walkforward_hpo import SearchParamSpec, run_purged_walkforward_trials


class ResearchWorkspaceTests(TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_scoped_alerts_persist_deduplicate_and_hide(self):
        path = self.root / "alerts.sqlite3"
        engine = StudioAlertEngine(path)
        rule = engine.create_rule(
            symbol="NQ",
            source="local_csv",
            scope="replay",
            observation="tick",
            condition="crosses_above",
            target_price=10,
            once=False,
        )
        observation: dict[str, Any] = dict(
            symbol="NQ",
            source="local_csv",
            scope="replay",
            observation="tick",
            timeframe="M15",
            prev_price=9,
            current_price=11,
            event_id="tick:1",
            event_time="2025-01-01T00:00:00Z",
            as_of="2025-01-01T00:00:01Z",
        )
        self.assertEqual(engine.evaluate_price(**{**observation, "scope": "demo"}), [])
        self.assertEqual(engine.evaluate_price(**{**observation, "source": "demo"}), [])
        self.assertEqual(engine.evaluate_price(**{**observation, "observation": "close"}), [])
        self.assertEqual(
            engine.evaluate_price(**{**observation, "as_of": "2025-01-01T00:02:00Z"}), []
        )
        self.assertTrue(engine.mute_rule(rule["alert_id"], True))
        hit = engine.evaluate_price(**observation)[0]
        self.assertTrue(hit["muted"])
        restarted = StudioAlertEngine(path)
        self.assertEqual(restarted.evaluate_price(**observation), [])
        self.assertTrue(restarted.hide_notification(hit["notification"]["id"]))
        self.assertEqual(restarted.notifications(), [])
        self.assertEqual(len(restarted.list_rules()), 1)

    def test_bundle_integrity_and_version(self):
        folder = self.root / "dist"
        folder.mkdir()
        (folder / "index.html").write_text("hello")
        manifest = {
            "schema": 1,
            "version": BUNDLE_VERSION,
            "files": {"index.html": file_sha256(folder / "index.html")},
        }
        (folder / "bundle-manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(verify_bundle(folder)["version"], BUNDLE_VERSION)
        (folder / "index.html").write_text("modified")
        with self.assertRaises(ValueError):
            verify_bundle(folder)

    def test_draft_registration_freeze_and_tamper(self):
        workspace = StudyWorkspace(self.root)
        design = dict(
            question="Does the rule help?",
            prerequisites=[],
            scope="development",
            factors=[],
            cost="bounded",
            seeds=[42],
            metric="pnl",
            stop_rule="budget",
            data_permissions="development",
        )
        draft = workspace.save(study_id="test", design=design, stage="draft")
        registered = workspace.save(
            study_id="test", design=design, stage="registered", parent=draft["revision"]
        )
        frozen = workspace.save(
            study_id="test", design=design, stage="frozen", parent=registered["revision"]
        )
        self.assertFalse(frozen["admission_granted"])
        with self.assertRaises(InvariantViolationError):
            workspace.save(
                study_id="test",
                design={**design, "seeds": [43]},
                stage="frozen",
                parent=registered["revision"],
            )
        (workspace.directory / (frozen["revision"] + ".json")).write_text("{}")
        with self.assertRaises(InvariantViolationError):
            workspace.read(frozen["revision"])

    def test_coverage_hash_and_calendar_gaps(self):
        data = self.root / "data"
        data.mkdir()
        (data / "bars.csv").write_text(
            "time,open,high,low,close,volume\n"
            "1735689600,1,2,1,2,4\n1735689660,2,3,2,3,0\n1735689840,3,4,3,4,1\n"
        )
        result = inspect_coverage(
            self.root,
            "data/bars.csv",
            timeframe="M1",
            data={"tz": "UTC", "split": {"train_start": "2025-01-01", "train_end": "2025-01-02"}},
        )
        self.assertEqual(result["raw_interval_gaps"], 1)
        self.assertEqual(result["zero_volume"], 1)
        self.assertEqual(result["sha256"], file_sha256(data / "bars.csv"))
        with self.assertRaises(InvariantViolationError):
            inspect_coverage(self.root, "../outside.csv", timeframe="M1", data={})

    def test_fold_trials_retain_failures_and_never_select_report(self):
        def objective(params, fold):
            if params["x"] == 0:
                raise ValueError("fixture failure")
            return float(params["x"] + fold.fold)

        args: dict[str, Any] = dict(
            n_rows=200,
            n_splits=3,
            purge_bars=5,
            embargo_bars=3,
            label_horizon=2,
            n_trials=12,
            seed=42,
            period_role="development_validation",
        )
        result = run_purged_walkforward_trials(
            [SearchParamSpec("x", "int", 0, 3)], objective, **args
        )
        self.assertTrue(any(t["status"] == "failed" for t in result["trials"]))
        self.assertTrue(any(t["status"] == "complete" for t in result["trials"]))
        for a, b in zip(result["folds"], result["folds"][1:], strict=False):
            self.assertLess(a["test_end"], b["test_start"])
            self.assertGreater(a["test_start"] - a["train_end"], 7)
        with self.assertRaises(ValueError):
            run_purged_walkforward_trials(
                [SearchParamSpec("x", "int", 0, 3)],
                objective,
                **{**args, "period_role": "final_report_only"},
            )

    def test_form_and_script_share_execution(self):
        bars = [
            {
                "time": 1735689600 + 60 * i,
                "open": 100 + i / 10,
                "high": 101 + i / 10,
                "low": 99 + i / 10,
                "close": 100.5 + i / 10,
                "volume": 10,
            }
            for i in range(50)
        ]
        script = run_qrl_script(bars, "buy_when = close > 101\nsell_when = close < 0")
        risk = script["risk_config"]
        spec = NoCodeStrategySpec(
            name="form",
            long_rules=(RuleCondition("close", ">", 101),),
            short_rules=(RuleCondition("close", "<", 0),),
            initial_equity=100000,
            risk_per_trade_pct=risk["pct"] / 100,
            stop_atr_mult=risk["stop_atr"],
            rr_ratio=risk["rr"],
        )
        form = evaluate_custom_strategy(bars, spec)
        self.assertEqual(script["trades"], form["trades"])
        self.assertEqual([e["kind"] for e in script["events"]], [e["kind"] for e in form["events"]])
        self.assertTrue(any(e["kind"] == "fill" for e in form["events"]))

    def test_ledger_bundle_integrity_and_missing_metrics(self):
        run = self.root / "outputs/run"
        spec = EpisodeLedgerSpec(100, 252, 1, None, 0, True, False)
        write_episode_ledger(run, spec, equity=[100, 95, 105], trades=[], breach_events=None)
        result = ledger_results(self.root, "outputs/run")
        self.assertEqual(result["metrics"]["activity"], "no_trade")
        self.assertIsNone(result["metrics"]["breach_events"])
        self.assertAlmostEqual(result["metrics"]["max_drawdown_pct"], 5)
        archive = build_reproduction(self.root, "outputs/run")
        self.assertEqual(verify_reproduction(archive)["ledger_sha256"], result["ledger_sha256"])
        bad = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(archive)) as original, zipfile.ZipFile(bad, "w") as changed:
            for name in original.namelist():
                changed.writestr(
                    name, b"tampered" if name == "results.json" else original.read(name)
                )
        with self.assertRaises(InvariantViolationError):
            verify_reproduction(bad.getvalue())
        chunk = next(run.glob("*.parquet"), None)
        if chunk:
            chunk.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                ledger_results(self.root, "outputs/run")

    def test_seed_pairs_keep_unmatched_and_reject_protocol_changes(self):
        protocol: dict[str, Any] = {
            key: {"fixture": True} for key in ("split", "execution_protocol", "metrics_protocol")
        }
        protocol.update(
            manifest_version=7,
            source={"available": True, "head": "a" * 40, "dirty_files": []},
            datasets={
                k: {"sha256": "a" * 64}
                for k in ("train_bars", "train_features", "test_bars", "test_features")
            },
        )
        records = []
        for name, seed, final in (("a", 1, 105), ("b", 1, 110), ("c", 2, 95)):
            run = self.root / "outputs" / name
            write_episode_ledger(
                run, EpisodeLedgerSpec(100, 252, 1, None, 0, True, False), equity=[100, final]
            )
            (run / "run_manifest.json").write_text(json.dumps({**protocol, "seed": seed}))
            records.append(
                {
                    "run": f"outputs/{name}",
                    "ledger_sha256": ledger_results(self.root, f"outputs/{name}")["ledger_sha256"],
                    "run_manifest_sha256": file_sha256(run / "run_manifest.json"),
                    "seed": seed,
                    "comparison_contract": {
                        k: "fixture"
                        for k in (
                            "study_revision",
                            "risk",
                            "cost",
                            "seed_protocol",
                            "allowed_differences",
                        )
                    },
                }
            )
        registry = self.root / "logs/studio/admissions.json"
        registry.parent.mkdir(parents=True)
        registry.write_text(
            json.dumps({"schema_version": "studio-admissions-v1", "result_runs": records})
        )
        result = compare_seed_pairs(self.root, ["outputs/a", "outputs/c"], ["outputs/b"])
        self.assertEqual(result["paired_count"], 1)
        self.assertEqual(result["pairs"][0]["difference"], 5)
        self.assertIsNone(result["pairs"][1]["difference"])
        manifest = self.root / "outputs/b/run_manifest.json"
        manifest.write_text(json.dumps({**protocol, "source": {"fixture": False}, "seed": 1}))
        with self.assertRaises(InvariantViolationError):
            compare_seed_pairs(self.root, ["outputs/a"], ["outputs/b"])

    def test_registered_feature_and_hpo_bind_source_and_windows(self):
        import yaml

        for directory in ("config/base", "config/studies/profiles", "data", "logs/studio"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        config = {
            "data": {
                "tz": "UTC",
                "split": {
                    "train_start": "2025-01-01",
                    "train_end": "2025-01-02",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                },
            },
            "evaluation": {
                "period_role": "development_validation",
                "development_start": "2025-01-03",
                "development_end": "2025-01-04",
            },
        }
        cfg = self.root / "config/base/fixture.yaml"
        cfg.write_text(yaml.safe_dump(config))
        (self.root / "config/studies/default.yaml").write_text(
            "profile_dir: profiles\nmodules: {fixture: {enabled: true}}\n"
        )
        (self.root / "config/studies/profiles/fixture.yaml").write_text(
            "module_id: fixture\nstudies: [{id: fixture.study, type: empirical, question: fixture}]\n"
        )
        revision = _load_study_catalog_cached(self.root)["studies"][0]["revision"]
        times = pd.date_range("2025-01-01", periods=4 * 120, freq="12min", tz="UTC")
        rows = [
            {
                "time": int(t.timestamp()),
                "open": 100 + i / 10,
                "high": 101 + i / 10,
                "low": 99 + i / 10,
                "close": 100.5 + i / 10,
                "volume": 10,
            }
            for i, t in enumerate(times)
        ]
        rows += [{**rows[-1], "time": 1767225600, "close": 999999}]
        data = self.root / "data/bars.csv"
        pd.DataFrame(rows).to_csv(data, index=False)
        base = dict(
            study_id="fixture.study",
            revision=revision,
            source_commit="fixture-commit",
            config_path="config/base/fixture.yaml",
            config_sha256=file_sha256(cfg),
            data_path="data/bars.csv",
            data_sha256=file_sha256(data),
        )
        feature = {
            **base,
            "name": "price",
            "expression_sha256": _expression_sha256("close"),
            "seed": 42,
        }
        hpo = {
            **base,
            "objective": "net_pnl_usd",
            "param_space": [{"name": "rr_ratio", "kind": "float", "low": 1, "high": 2}],
            "n_trials": 2,
            "n_splits": 2,
            "purge_bars": 2,
            "embargo_bars": 2,
            "label_horizon": 2,
            "seed": 42,
            "strategy": {
                "name": "rule",
                "long_rules": [{"left": "close", "op": ">", "right": 100}],
            },
        }
        registry = self.root / "logs/studio/admissions.json"
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "feature_studies": [feature],
                    "hpo_studies": [hpo],
                }
            )
        )
        with patch("qrl.studio.feature_evidence._source_commit", return_value="fixture-commit"):
            with self.assertRaises(InvariantViolationError):
                evaluate_registered_feature(
                    self.root, "fixture.study", name="price", expression="close"
                )
            with self.assertRaises(InvariantViolationError):
                verify_feature_promotion(
                    self.root, study_id="fixture.study", name="price", expression="close"
                )
        with patch("qrl.studio.development_hpo._source_commit", return_value="fixture-commit"):
            result = run_development_hpo(self.root, "fixture.study")
            self.assertEqual(len(result["trials"]), 2)
            self.assertIsNotNone(result["best_trial"])
            self.assertFalse(result["selection_allowed"])
            self.assertEqual(result, run_development_hpo(self.root, "fixture.study"))
            from qrl.studio.server import StudioState, serve_studio

            with serve_studio(StudioState(self.root), port=0) as server:
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                try:
                    request = urllib.request.Request(
                        f"http://127.0.0.1:{server.server_port}/api/hpo/development",
                        data=json.dumps({"study_id": "fixture.study"}).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(request, timeout=10) as response:
                        self.assertEqual(json.load(response), result)
                finally:
                    server.shutdown()
                    worker.join(timeout=3)
            hpo["objective"] = "max_drawdown_pct"
            registry.write_text(
                json.dumps(
                    {
                        "schema_version": "studio-admissions-v1",
                        "feature_studies": [feature],
                        "hpo_studies": [hpo],
                    }
                )
            )
            drawdown = run_development_hpo(self.root, "fixture.study")
            self.assertEqual(drawdown["objective"], "max_drawdown_pct")
            self.assertEqual(
                [t["params"] for t in result["trials"]], [t["params"] for t in drawdown["trials"]]
            )
            self.assertNotEqual(
                [t["score"] for t in result["trials"]], [t["score"] for t in drawdown["trials"]]
            )
        data.write_text(data.read_text() + "\n")
        with (
            patch("qrl.studio.feature_evidence._source_commit", return_value="fixture-commit"),
            self.assertRaises(InvariantViolationError),
        ):
            evaluate_registered_feature(
                self.root, "fixture.study", name="price", expression="close"
            )

    def test_calendar_watch_is_scoped_and_deduplicated(self):
        engine = StudioAlertEngine(self.root / "news.sqlite3")
        event = {"utc_time": "2025-01-03T13:30:00Z", "summary": "GDP", "source": "calendar"}
        engine.watch_news(event, symbol="NQ", source="demo", scope="replay", timeframe="M15")
        args: dict[str, Any] = dict(
            symbol="NQ",
            source="demo",
            scope="replay",
            timeframe="M15",
            as_of="2025-01-03T13:31:00Z",
        )
        self.assertEqual(engine.evaluate_news([event], **{**args, "scope": "demo"}), [])
        self.assertEqual(len(engine.evaluate_news([event], **args)), 1)
        self.assertEqual(engine.evaluate_news([event], **args), [])
        self.assertEqual(engine.evaluate_news([{**event, "summary": "changed"}], **args), [])

    def test_historical_replay_uses_pinned_feed_and_closed_bars(self):
        import threading
        import urllib.request

        from qrl.studio.market_feed import load_studio_candles
        from qrl.studio.server import StudioState, serve_studio

        state = StudioState(self.root)
        feed = load_studio_candles(self.root, source="demo", symbol="NQ", timeframe="M15", limit=60)
        identity = {k: str(feed[k]) for k in ("actual_source", "symbol", "timeframe", "sha256")}
        identity["location"] = ""
        session = state.paper_session
        session.bind_feed(identity)
        session.feed_bar_count = len(feed["candles"])
        session.bind_instrument("NQ")
        stamp = feed["candles"][30]["time"]
        state.active_feed_identity = identity
        state.active_candles = feed["candles"]
        session.cursor_idx = 30
        state.alert_engine.create_rule(
            symbol="NQ",
            source="demo",
            scope="demo",
            observation="close",
            timeframe="M15",
            condition="crosses_above",
            target_price=10,
        )
        notice = state.alert_engine.evaluate_price(
            symbol="NQ",
            source="demo",
            scope="demo",
            observation="close",
            timeframe="M15",
            prev_price=9,
            current_price=11,
            event_id="fixture",
            event_time=pd.Timestamp(stamp, unit="s", tz="UTC").isoformat(),
            as_of=pd.Timestamp(stamp, unit="s", tz="UTC").isoformat(),
            feed_identity={**identity, "bar_count": len(feed["candles"])},
        )[0]["notification"]
        session.place_manual_order(
            side="long",
            bar_idx=30,
            entry_time=stamp,
            entry_price=100,
            stop_price=90,
            target_price=110,
            qty=1,
        )
        session._record_close(price=101, timestamp=stamp + 900, bar_idx=31, reason="fixture")
        trade = session.trades[0]
        with serve_studio(state, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                payload = json.dumps(
                    {"trade_id": trade.trade_id, "decision_id": trade.decision_id}
                ).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/api/trade/replay-view",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as response:
                    view = json.load(response)
                self.assertEqual(view["identity"], identity)
                self.assertTrue(all(b["time"] + 900 <= stamp for b in view["candles"]))
                self.assertEqual(view["resolution"], "closed bars")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/api/alerts/event-view",
                    data=json.dumps({"id": notice["id"]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as response:
                    alert = json.load(response)
                self.assertEqual(alert["notification"]["event_id"], "fixture")
                self.assertTrue(all(b["time"] + 900 <= stamp for b in alert["candles"]))
            finally:
                server.shutdown()
                thread.join()
