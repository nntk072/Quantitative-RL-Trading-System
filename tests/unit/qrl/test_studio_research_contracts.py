"""Focused production-caller fixtures for Studio research and alert evidence."""

import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from qrl.studio.alert_stream import BinanceAlertStream, DemoAlertStream
from qrl.studio.alerts import StudioAlertEngine
from qrl.studio.historical_results import (
    TradeReviews,
    historical_calendar,
    historical_decision,
    save_trade_review,
    trade_review_identity,
)
from qrl.studio.ledger_results import ledger_results
from qrl.studio.market_feed import load_studio_candles
from qrl.studio.strategy_builder import NoCodeStrategySpec, RuleCondition, evaluate_custom_strategy
from qrl.studio.training_plan import _matched_baseline

from artifacts.identity import file_sha256
from artifacts.invariants import InvariantViolationError, require_present
from configuration.hashing import config_sha256, resolved_config_mapping
from evaluation.ledger.schema import EpisodeLedgerSpec
from evaluation.ledger.writer import write_episode_ledger
from evaluation.reporting.evaluation_manifest import write_evaluation_manifest
from simulation.backtest import run_backtest
from trading.execution import CostModel


class StudioResearchContractTests(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_historical_bars_verify_full_split_columns_for_csv_and_parquet(self):
        from qrl.studio.historical_results import _historical_bar_window

        from evaluation.reporting.run_manifest import dataset_record

        data = self.root / "data"
        data.mkdir()
        frame = pd.DataFrame(
            {
                "open": [1, 2, 3],
                "high": [2, 3, 4],
                "low": [1, 2, 3],
                "close": [2, 3, 4],
                "volume": [3, 4, 5],
                "spread": [0.1, 0.2, 0.3],
            },
            index=pd.date_range("2025-01-02", periods=3, freq="min", tz="UTC"),
        )
        expected = dataset_record(frame.iloc[1:])
        for extension in ("csv", "parquet"):
            path = data / f"bars.{extension}"
            if extension == "csv":
                frame.to_csv(path, index_label="time")
            else:
                frame.to_parquet(path)
            record = {
                "bars_path": f"data/{path.name}",
                "bars_sha256": file_sha256(path),
                "dataset_record": expected,
                "bar_seconds": 60,
            }
            stamp = frame.index[-1] + pd.Timedelta(minutes=1)
            result = _historical_bar_window(self.root, record, stamp, None)
            self.assertEqual(list(result), ["open", "high", "low", "close", "volume"])
            self.assertEqual(len(result), 2)
            with self.assertRaisesRegex(InvariantViolationError, "recorded dataset"):
                _historical_bar_window(
                    self.root,
                    {**record, "dataset_record": {**expected, "sha256": "0" * 64}},
                    stamp,
                    None,
                )

    def test_historical_bar_window_verifies_large_split_in_batches(self):
        from qrl.studio.historical_results import (
            _historical_bar_window,
            _read_historical_bar_window,
        )

        from evaluation.reporting.run_manifest import dataset_record

        data = self.root / "data"
        data.mkdir()
        count = 100_020
        values = np.arange(count, dtype=np.float64)
        frame = pd.DataFrame(
            {
                "open": values,
                "high": values + 1,
                "low": values,
                "close": values + 1,
                "volume": values + 2,
            },
            index=pd.date_range("2020-01-01", periods=count, freq="min", tz="UTC"),
        )
        path = data / "bars.parquet"
        frame.to_parquet(path, row_group_size=3000)
        split = frame.iloc[20:-20]
        record = {
            "bars_path": "data/bars.parquet",
            "bars_sha256": file_sha256(path),
            "dataset_record": dataset_record(split),
            "bar_seconds": 60,
        }
        stamp = frame.index[50_000]
        exit_time = stamp + pd.Timedelta(minutes=1200)
        window = _historical_bar_window(self.root, record, stamp, exit_time)
        pd.testing.assert_frame_equal(
            window,
            pd.concat([frame.iloc[49_900:50_000], frame.iloc[50_000:51_000]]),
            check_freq=False,
        )
        with self.assertRaisesRegex(InvariantViolationError, "recorded dataset"):
            _historical_bar_window(
                self.root,
                {
                    **record,
                    "dataset_record": {
                        **cast(dict[str, Any], record["dataset_record"]),
                        "sha256": "0" * 64,
                    },
                },
                stamp,
                exit_time,
            )
        with self.assertRaisesRegex(InvariantViolationError, "artifact identity"):
            _historical_bar_window(self.root, {**record, "bars_sha256": "0" * 64}, stamp, exit_time)
        _read_historical_bar_window.cache_clear()
        with patch("qrl.studio.historical_results.file_sha256", wraps=file_sha256) as hash_file:
            first = _historical_bar_window(self.root, record, stamp, None)
            first.iloc[0, 0] = -1
            second = _historical_bar_window(self.root, record, stamp, None)
            self.assertNotEqual(second.iloc[0, 0], -1)
            self.assertEqual(len(second), 100)
            self.assertEqual(hash_file.call_count, 1)
            with path.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(InvariantViolationError, "artifact identity"):
                _historical_bar_window(self.root, record, stamp, None)

    def test_historical_csv_and_mt5_windows_match_recorded_splits(self):
        from qrl.studio.historical_results import _historical_bar_window

        from evaluation.reporting.run_manifest import dataset_record
        from market_data.loading.bars import iter_bar_file_chunks, load_bars

        data = self.root / "data"
        data.mkdir()
        count = 10_000
        frame = pd.DataFrame(
            {
                key: np.arange(count, dtype=float) + 1
                for key in ("open", "high", "low", "close", "volume")
            },
            index=pd.date_range("2025-01-01", periods=count, freq="min", tz="UTC"),
        )
        csv = data / "bars.csv"
        frame.to_csv(csv, index_label="time")
        mt5 = data / "mt5.tsv"
        mt5.write_text(
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
            "2025.01.01\t00:00:00\t1\t2\t1\t2\t3\t0\t1\n"
            "2025.01.01\t00:01:00\t2\t3\t2\t3\t4\t0\t1\n"
            "2025.01.01\t00:02:00\t3\t4\t3\t4\t5\t0\t1\n"
        )
        mt5_frame = load_bars(mt5).rename(columns={"tickvol": "volume"})
        mt5_frame.index = pd.DatetimeIndex(mt5_frame.index).tz_localize("UTC")
        self.assertEqual(len(list(iter_bar_file_chunks(mt5, chunksize=1))), 3)
        for path, expected, stamp in (
            (csv, frame, frame.index[8500]),
            (mt5, mt5_frame, mt5_frame.index[1]),
        ):
            record = {
                "bars_path": f"data/{path.name}",
                "bars_sha256": file_sha256(path),
                "dataset_record": dataset_record(expected),
                "bar_seconds": 60,
            }
            result = _historical_bar_window(
                self.root, record, stamp, stamp + pd.Timedelta(minutes=2)
            )
            closed = expected.index + pd.Timedelta(minutes=1)
            visible = expected.loc[(closed <= stamp + pd.Timedelta(minutes=2))].tail(102)
            visible = visible[["open", "high", "low", "close", "volume"]]
            pd.testing.assert_frame_equal(result, visible, check_freq=False, check_names=False)

    def test_historical_ticks_stream_large_files_without_future_quotes(self):
        from qrl.studio.historical_results import _historical_ticks

        data = self.root / "data"
        data.mkdir()
        path = data / "ticks.csv"
        count = 100_020
        seconds = np.arange(count, dtype=np.int64) + 1_735_689_600
        pd.DataFrame({"time": seconds, "bid": np.ones(count), "ask": np.ones(count) + 0.1}).to_csv(
            path, index=False
        )
        record = {"ticks_path": "data/ticks.csv", "ticks_sha256": file_sha256(path)}
        cutoff = pd.to_datetime(seconds[9000], unit="s", utc=True)
        ticks = _historical_ticks(self.root, record, cutoff)
        self.assertEqual(len(ticks), 100)
        self.assertEqual(pd.Timestamp(ticks[-1]["time"]), cutoff)
        self.assertTrue(all(pd.Timestamp(row["time"]) <= cutoff for row in ticks))
        with path.open("a") as stream:
            stream.write(f"{seconds[0]},1,1.1\n")
        with self.assertRaisesRegex(InvariantViolationError, "tick identity"):
            _historical_ticks(self.root, record, cutoff)
        with self.assertRaisesRegex(InvariantViolationError, "not chronological"):
            _historical_ticks(self.root, {**record, "ticks_sha256": file_sha256(path)}, cutoff)

    def test_historical_csv_promotes_numeric_types_across_batches(self):
        from qrl.studio.historical_results import _historical_bar_window

        from evaluation.reporting.run_manifest import dataset_record

        data = self.root / "data"
        data.mkdir()
        path = data / "bars.csv"
        times = pd.date_range("2025-01-01", periods=9000, freq="min", tz="UTC")
        with path.open("w") as stream:
            stream.write("time,open,high,low,close,volume\n")
            for i, stamp in enumerate(times):
                value = "1" if i < 8500 else "1.5"
                stream.write(f"{stamp.isoformat()},{value},{value},{value},{value},{value}\n")
        expected = pd.read_csv(path)
        expected.index = pd.DatetimeIndex(pd.to_datetime(expected.pop("time")))
        record = {
            "bars_path": "data/bars.csv",
            "bars_sha256": file_sha256(path),
            "dataset_record": dataset_record(expected),
            "bar_seconds": 60,
        }
        window = _historical_bar_window(self.root, record, times[8500], None)
        pd.testing.assert_frame_equal(window, expected.iloc[8400:8500], check_freq=False)

    def test_demo_and_market_alerts_use_server_observations(self):
        from types import SimpleNamespace

        feed = load_studio_candles(self.root, source="demo", symbol="NQ", timeframe="S1", limit=20)
        identity = {k: str(feed[k]) for k in ("actual_source", "symbol", "timeframe", "sha256")}
        identity["location"] = ""
        engine = StudioAlertEngine(self.root / "alerts.sqlite3")
        state = SimpleNamespace(
            active_feed_identity=identity, active_candles=feed["candles"], alert_engine=engine
        )
        engine.create_rule(
            symbol="NQ",
            source="demo",
            scope="demo",
            timeframe="S1",
            observation="tick",
            condition="greater_than",
            target_price=1,
            once=False,
        )
        engine.create_rule(
            symbol="NQ",
            source="demo",
            scope="demo",
            timeframe="S1",
            observation="close",
            condition="greater_than",
            target_price=1,
            once=False,
        )
        stream = DemoAlertStream()
        with patch("qrl.studio.alert_stream.time.monotonic", side_effect=[10, 11.1]):
            first, second = stream.step(state), stream.step(state)
        self.assertEqual(first["triggered"][0]["notification"]["observation"], "tick")
        self.assertEqual(
            {a["notification"]["observation"] for a in second["triggered"]}, {"tick", "close"}
        )
        self.assertIn("simulation_sha256", first["triggered"][0]["notification"]["feed_identity"])
        state.active_feed_identity = {
            **identity,
            "actual_source": "binance",
            "symbol": "BTCUSDT",
            "timeframe": "M1",
        }
        engine.create_rule(
            symbol="BTCUSDT",
            source="binance",
            scope="live",
            timeframe="M1",
            observation="tick",
            condition="crosses_above",
            target_price=101,
            once=False,
        )
        time.sleep(0.02)
        now = int(time.time() * 1000)
        opened = now // 60000 * 60
        state.active_candles = [
            {"time": opened, "open": 100, "high": 100, "low": 100, "close": 100, "volume": 1}
        ]
        rows = [
            {"a": 100, "T": now - 1, "p": "100", "q": "1"},
            {"a": 101, "T": now, "p": "102", "q": "1"},
        ]
        state.active_feed_identity = {
            "actual_source": "binance",
            "symbol": "BTCUSDT",
            "timeframe": "M1",
            "sha256": "fixture",
            "location": "",
        }
        market = BinanceAlertStream()
        with patch("qrl.studio.alert_stream._binance_trades", return_value=rows):
            self.assertEqual(len(market.poll(state)["triggered"]), 1)
            self.assertEqual(market.poll(state)["triggered"], [])
        with (
            patch(
                "qrl.studio.alert_stream._binance_trades",
                return_value=[{"a": 104, "T": now, "p": "103", "q": "1"}],
            ),
            self.assertRaisesRegex(InvariantViolationError, "gap"),
        ):
            market.poll(state)

    def test_http_rejects_client_prices_and_opens_pinned_demo_tick(self):
        from qrl.studio.server import StudioState, serve_studio

        state = StudioState(self.root)
        with serve_studio(state, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def post(path: Any, body: Any) -> Any:
                req = urllib.request.Request(
                    base + path,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as response:
                    return json.load(response)

            try:
                post(
                    "/api/chart/load",
                    {"source": "demo", "symbol": "NQ", "timeframe": "M1", "limit": 20},
                )
                with self.assertRaises(urllib.error.HTTPError):
                    post(
                        "/api/alerts/evaluate",
                        {"event_id": "bar:1", "current_price": 123, "source": "demo"},
                    )
                with self.assertRaises(urllib.error.HTTPError):
                    post("/api/chart/demo-step", {"price": 123})
                post(
                    "/api/alerts/rules",
                    {
                        "symbol": "NQ",
                        "source": "demo",
                        "scope": "demo",
                        "timeframe": "M1",
                        "observation": "tick",
                        "condition": "greater_than",
                        "target_price": 1,
                    },
                )
                tick = post("/api/chart/demo-step", {})
                notice = tick["triggered"][0]["notification"]
                view = post("/api/alerts/event-view", {"id": notice["id"]})
                self.assertEqual(view["notification"]["id"], notice["id"])
                self.assertTrue(view["candles"])
            finally:
                server.shutdown()
                thread.join(timeout=3)

    def test_demo_news_uses_simulated_clock_and_deduplicates(self):
        from qrl.studio.server import StudioState, serve_studio

        feed = load_studio_candles(self.root, source="demo", symbol="NQ", timeframe="M1", limit=20)
        opened = datetime.fromtimestamp(feed["candles"][-1]["time"], UTC)
        calendar = self.root / "data/news/usd_high_impact_calendar.csv"
        calendar.parent.mkdir(parents=True)
        calendar.write_text(
            "utc_time,summary\n"
            f"{opened.isoformat()},Current event\n"
            f"{(opened + timedelta(seconds=30)).isoformat()},Future event\n"
        )
        state = StudioState(self.root)
        with serve_studio(state, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def post(path: Any, body: Any) -> Any:
                req = urllib.request.Request(
                    base + path,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as response:
                    return json.load(response)

            try:
                post(
                    "/api/chart/load",
                    {"source": "demo", "symbol": "NQ", "timeframe": "M1", "limit": 20},
                )
                with urllib.request.urlopen(base + "/api/news/calendar", timeout=5) as response:
                    events = json.load(response)["events"]
                for event in events:
                    post(
                        "/api/alerts/news/watch",
                        {
                            "event_hash": event["event_hash"],
                            "symbol": "NQ",
                            "source": "demo",
                            "scope": "demo",
                            "timeframe": "M1",
                        },
                    )
                check = {"event_id": f"bar:{int(opened.timestamp())}"}
                first = post("/api/alerts/news/evaluate", check)["notifications"]
                self.assertEqual([n["message"] for n in first], ["Current event"])
                self.assertEqual(post("/api/alerts/news/evaluate", check)["notifications"], [])
                view = post("/api/alerts/event-view", {"id": first[0]["id"]})
                self.assertEqual(view["notification"]["scope"], "demo")
                self.assertTrue(all(b["time"] < opened.timestamp() for b in view["candles"]))
                post("/api/chart/demo-step", {})
                self.assertEqual(post("/api/alerts/news/evaluate", check)["notifications"], [])
                with state.demo_alert_stream.lock:
                    state.demo_alert_stream.elapsed_ms = 31_000
                later = post("/api/alerts/news/evaluate", check)["notifications"]
                self.assertEqual([n["message"] for n in later], ["Future event"])
                self.assertEqual(post("/api/alerts/news/evaluate", check)["notifications"], [])
            finally:
                server.shutdown()
                thread.join(timeout=3)

    def test_demo_month_rollover_uses_calendar_close(self):
        from types import SimpleNamespace

        feed = load_studio_candles(self.root, source="demo", symbol="NQ", timeframe="MN1", limit=20)
        identity = {k: str(feed[k]) for k in ("actual_source", "symbol", "timeframe", "sha256")}
        identity["location"] = ""
        state = SimpleNamespace(
            active_feed_identity=identity,
            active_candles=feed["candles"],
            alert_engine=StudioAlertEngine(self.root / "alerts.sqlite3"),
        )
        stream = DemoAlertStream()
        with patch("qrl.studio.alert_stream.time.monotonic", side_effect=[10, 10.1]):
            first = stream.step(state)
            opened = first["bar"]["time"]
            closed = first["bar"]["close_time"]
            stream.elapsed_ms = (closed - opened) * 1000 - 10
            second = stream.step(state)
        self.assertEqual(second["bar"]["time"], closed)
        next_close = datetime.fromtimestamp(second["bar"]["close_time"], UTC)
        self.assertEqual(next_close.day, 1)
        self.assertEqual(next_close.hour, 0)

    def test_recorded_backtest_snapshot_is_previous_observed_row(self):
        idx = pd.date_range("2025-01-02 14:30", periods=12, freq="min", tz="UTC")
        x = 100 + np.arange(len(idx)) / 10
        bars = pd.DataFrame(
            dict(open=x, high=x + 0.25, low=x - 0.25, close=x, spread=0.0, session_id=1), index=idx
        )
        features = pd.DataFrame(
            {"atr_5": 1.0, "last_swing_low": x - 1, "last_swing_high": x + 1, "probe_value": x},
            index=idx,
        )
        result = run_backtest(
            bars,
            features,
            lambda _: 0,
            obs_window=1,
            cost_model=CostModel(spread_points=0.0, point_size=0.01),
            initial_balance=10000.0,
            block_overnight=False,
            record_decision_snapshots=True,
            observation_feature_allowlist=["probe_value"],
        )
        decisions = result["policy_decisions"]
        self.assertGreater(len(decisions), 0)
        for row in decisions.to_dict("records"):
            index = int(row["decision_index"])
            snapshot = json.loads(row["features_json"])
            self.assertEqual(snapshot["probe_value"], features.iloc[index - 1]["probe_value"])
            self.assertNotIn("atr_5", snapshot)
            self.assertIn("reachable_r", snapshot)
            self.assertLessEqual(
                pd.Timestamp(row["feature_as_of"]), pd.Timestamp(row["decision_time"])
            )
        plain = run_backtest(
            bars,
            features,
            lambda _: 0,
            obs_window=1,
            cost_model=CostModel(spread_points=0.0, point_size=0.01),
            initial_balance=10000.0,
            block_overnight=False,
        )
        self.assertNotIn("features_json", plain["policy_decisions"].columns)

    def test_historical_view_requires_ledger_and_manifest_lineage(self):
        from evaluation.reporting.run_manifest import dataset_record
        from market_data.loading.bars import load_research_bars

        run = self.root / "outputs/run"
        data = self.root / "data"
        data.mkdir()
        (data / "bars.csv").write_text(
            "time,open,high,low,close,volume\n"
            "2025-01-02T00:00:00Z,1,2,1,2,3\n2025-01-02T00:01:00Z,2,3,2,3,4\n"
            "2025-01-02T00:02:00Z,3,4,3,4,5\n"
        )
        (data / "ticks.csv").write_text(
            "time,bid,ask\n2025-01-02T00:01:59Z,2,3\n2025-01-02T00:02:01Z,3,4\n"
        )
        bars_identity = dataset_record(load_research_bars(data / "bars.csv", tz="UTC"))
        write_episode_ledger(
            run,
            EpisodeLedgerSpec(100, 252, 1, None, 0, True, False),
            equity=[100, 101],
            trades=[
                {
                    "position_id": "p1",
                    "type": "close",
                    "position_complete": True,
                    "position_net_pnl": 1,
                    "pnl": 1,
                    "net_pnl": 1,
                }
            ],
        )
        (run / "run_manifest.json").write_text(
            json.dumps({"datasets": {"test_bars": bars_identity}})
        )
        split = run / "testing"
        split.mkdir()
        (split / "positions.csv").write_text(
            "position_id,decision_id,entry_time,exit_time,direction,entry_price,sl_price,tp_price,"
            "exit_price,exit_reason,position_net_pnl\n"
            "p1,d1,2025-01-02T00:02:30Z,2025-01-02T00:03:00Z,1,2,1,3,3,take_profit,1\n"
        )
        pd.DataFrame(
            [
                {
                    "decision_id": "d1",
                    "decision_time": "2025-01-02T00:02:00Z",
                    "feature_as_of": "2025-01-02T00:01:00Z",
                    "action": 1,
                    "features_json": '{"x":2}',
                    "mask_json": '{"seq_mask":[1]}',
                    "rejection_reason": "",
                    "selected_risk_frac": 0.01,
                }
            ]
        ).to_csv(split / "policy_decisions.csv", index=False)
        write_evaluation_manifest(run)
        result = ledger_results(self.root, "outputs/run")
        json.dumps(result, allow_nan=False)
        self.assertEqual(
            result["nonfinite_values"]["standard_metrics.profit_factor"], "positive_infinity"
        )
        record = {
            "run": "outputs/run",
            "ledger_sha256": result["ledger_sha256"],
            "run_manifest_sha256": file_sha256(run / "run_manifest.json"),
            "evaluation_manifest_sha256": file_sha256(run / "evaluation_manifest.json"),
            "partition": "testing",
            "bars_dataset_key": "test_bars",
            "bars_dataset_sha256": bars_identity["sha256"],
            "bars_path": "data/bars.csv",
            "bars_sha256": file_sha256(data / "bars.csv"),
            "bar_seconds": 60,
            "symbol": "NQ",
            "timeframe": "M1",
            "ticks_path": "data/ticks.csv",
            "ticks_sha256": file_sha256(data / "ticks.csv"),
        }
        registry = self.root / "logs/studio/admissions.json"
        registry.parent.mkdir(parents=True)
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "history_sources": [record],
                    "result_runs": [record],
                }
            )
        )
        view = historical_decision(self.root, "outputs/run", "p1")
        load_research_bars(data / "bars.csv", tz="UTC").to_parquet(data / "bars.parquet")
        parquet_record = {
            **record,
            "bars_path": "data/bars.parquet",
            "bars_sha256": file_sha256(data / "bars.parquet"),
        }
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "history_sources": [parquet_record],
                    "result_runs": [record],
                }
            )
        )
        self.assertEqual(historical_decision(self.root, "outputs/run", "p1"), view)
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "history_sources": [record],
                    "result_runs": [record],
                }
            )
        )
        self.assertEqual(len(view["candles"]), 2)
        self.assertEqual(len(view["ticks"]), 1)
        self.assertEqual(view["features"], {"x": 2})
        self.assertIsNone(view["position"]["entry_price"])
        self.assertIsNone(view["position"]["exit_price"])
        self.assertEqual(view["decision_context"]["selected_risk_frac"], 0.01)
        self.assertTrue(view["can_step"])
        advanced = historical_decision(self.root, "outputs/run", "p1", replay_step=1)
        self.assertEqual(len(advanced["candles"]), 3)
        self.assertEqual(advanced["replay_as_of"], "2025-01-02T00:03:00+00:00")
        self.assertEqual(advanced["position"]["entry_price"], 2)
        self.assertEqual(advanced["position"]["sl_price"], 1)
        self.assertEqual(advanced["position"]["tp_price"], 3)
        self.assertEqual(advanced["position"]["exit_price"], 3)
        self.assertFalse(advanced["can_step"])
        with self.assertRaisesRegex(InvariantViolationError, "exceeds recorded position"):
            historical_decision(self.root, "outputs/run", "p1", replay_step=2)
        alternate = data / "alternate.csv"
        alternate.write_text((data / "bars.csv").read_text().replace(",1,2,1,2,3", ",1,3,1,2,3"))
        record.update(bars_path="data/alternate.csv", bars_sha256=file_sha256(alternate))
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "history_sources": [record],
                    "result_runs": [record],
                }
            )
        )
        with self.assertRaisesRegex(InvariantViolationError, "recorded dataset"):
            historical_decision(self.root, "outputs/run", "p1")
        record.update(bars_path="data/bars.csv", bars_sha256=file_sha256(data / "bars.csv"))
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "history_sources": [record],
                    "result_runs": [record],
                }
            )
        )
        calendar = historical_calendar(self.root, "outputs/run", "2025-01-02")
        self.assertEqual(calendar["days"], {"2025-01-02": 1})
        self.assertEqual(
            calendar["positions"], [{"position_id": "p1", "decision_id": "d1", "day": "2025-01-02"}]
        )
        self.assertEqual(historical_calendar(self.root, "outputs/run", "2025-01-03")["total"], 0)
        reviews = TradeReviews(self.root)
        identity = trade_review_identity("account-a", view)
        self.assertIsNone(reviews.read(identity))
        saved = reviews.save(
            identity,
            note="Reviewed",
            tags=["session", "session"],
            playbook="Opening range",
            expected=None,
        )
        self.assertEqual(
            require_present(reviews.read(identity), "fixture value is required")["tags"],
            ["session"],
        )
        self.assertIsNone(reviews.read(trade_review_identity("account-b", view)))
        with self.assertRaisesRegex(InvariantViolationError, "changed"):
            reviews.save(identity, note="Stale", tags=[], playbook="", expected=None)
        updated = reviews.save(
            identity, note="Updated", tags=[], playbook="", expected=saved["revision"]
        )
        self.assertEqual(updated["parent"], saved["revision"])
        payload = {
            "run": "outputs/run",
            "position_id": "p1",
            "decision_id": "d1",
            "note": "Review",
            "tags": ["test"],
            "playbook": "Example",
        }
        self.assertEqual(save_trade_review(self.root, "account-b", payload)["note"], "Review")
        with self.assertRaisesRegex(InvariantViolationError, "decision identity"):
            save_trade_review(self.root, "account-b", {**payload, "decision_id": "d2"})
        self.assertEqual(historical_decision(self.root, "outputs/run", "p1")["features"], {"x": 2})
        (data / "ticks.tsv").write_text(
            "<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\t<FLAGS>\n"
            "2025.01.02\t00:01:59.000\t2\t3\t2\t1\t1\n"
            "2025.01.02\t00:02:01.000\t3\t4\t3\t1\t1\n"
        )
        record.update(ticks_path="data/ticks.tsv", ticks_sha256=file_sha256(data / "ticks.tsv"))
        registry.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "history_sources": [record],
                    "result_runs": [record],
                }
            )
        )
        self.assertEqual(len(historical_decision(self.root, "outputs/run", "p1")["ticks"]), 1)
        with self.assertRaisesRegex(InvariantViolationError, "absent"):
            historical_decision(self.root, "outputs/run", "p2")
        (split / "policy_decisions.csv").write_text("tampered")
        with self.assertRaisesRegex(InvariantViolationError, "identity"):
            historical_decision(self.root, "outputs/run", "p1")

    def test_random_baseline_seed_and_matched_conditions(self):
        feed = load_studio_candles(self.root, source="demo", symbol="NQ", timeframe="M1", limit=80)
        spec = NoCodeStrategySpec(
            name="rule",
            long_rules=(RuleCondition("close", ">", 1),),
            short_rules=(),
            commission_per_unit=0.1,
            slippage_points=0.25,
            session_filter="all",
        )
        a = evaluate_custom_strategy(feed["candles"], spec, signal_mode="random_sanity", seed=42)
        b = evaluate_custom_strategy(feed["candles"], spec, signal_mode="random_sanity", seed=42)
        c = evaluate_custom_strategy(feed["candles"], spec, signal_mode="random_sanity", seed=43)
        self.assertEqual(a["events"], b["events"])
        self.assertNotEqual(a["strategy_sha256"], c["strategy_sha256"])
        cfg = OmegaConf.load("config/base/default.yaml")
        folder = self.root / "config"
        folder.mkdir()
        candidate, baseline = folder / "candidate.yaml", folder / "baseline.yaml"
        candidate.write_text("candidate")
        baseline.write_text("baseline")
        reg = self.root / "logs/studio/admissions.json"
        reg.parent.mkdir(parents=True)
        split_contract = {
            "n_splits": 1,
            "purge_bars": 60,
            "embargo_bars": 20,
            "label_horizon_bars": 0,
            "fold_steps": int(cfg.ppo.total_timesteps),
        }
        reg.write_text(
            json.dumps(
                {
                    "schema_version": "studio-admissions-v1",
                    "training_baselines": [
                        {
                            "study_id": "study",
                            "study_revision": "r1",
                            "algorithm": "ppo",
                            "candidate_resolved_config_sha256": config_sha256(
                                resolved_config_mapping(OmegaConf.to_container(cfg, resolve=True))
                            ),
                            "baseline_resolved_config_sha256": config_sha256(
                                resolved_config_mapping(OmegaConf.to_container(cfg, resolve=True))
                            ),
                            "candidate_config_sha256": file_sha256(candidate),
                            "baseline_config_path": "config/baseline.yaml",
                            "baseline_config_sha256": file_sha256(baseline),
                            "seeds": [42],
                            "folds": [0],
                            "split_contract": split_contract,
                        }
                    ],
                }
            )
        )
        with patch("qrl.studio.training_plan.load_merged_config", return_value=cfg):
            self.assertEqual(
                _matched_baseline(
                    self.root,
                    "study",
                    candidate,
                    cfg,
                    "ppo",
                    [42],
                    [0],
                    split_contract,
                    study_revision="r1",
                )["status"],
                "matched_draft",
            )
        altered = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        altered.costs.use_tick_execution = not cfg.costs.use_tick_execution
        with (
            patch("qrl.studio.training_plan.load_merged_config", return_value=altered),
            self.assertRaisesRegex(InvariantViolationError, "costs"),
        ):
            _matched_baseline(
                self.root,
                "study",
                candidate,
                cfg,
                "ppo",
                [42],
                [0],
                split_contract,
                study_revision="r1",
            )
        altered = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        altered.training.total_timesteps = 999999
        cfg.training.total_timesteps = 1000
        with (
            patch("qrl.studio.training_plan.load_merged_config", return_value=altered),
            self.assertRaisesRegex(InvariantViolationError, "training"),
        ):
            _matched_baseline(
                self.root,
                "study",
                candidate,
                cfg,
                "ppo",
                [42],
                [0],
                split_contract,
                study_revision="r1",
            )
        altered = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        altered.env.n_envs = int(cfg.env.n_envs) + 1
        with (
            patch("qrl.studio.training_plan.load_merged_config", return_value=altered),
            self.assertRaisesRegex(InvariantViolationError, "env"),
        ):
            _matched_baseline(
                self.root,
                "study",
                candidate,
                cfg,
                "ppo",
                [42],
                [0],
                split_contract,
                study_revision="r1",
            )

    def test_close_adjustments_apply_on_next_bar_and_warmup_has_no_positions(self):
        candles = [
            dict(time=1735826400 + i * 60, open=o, high=h, low=low, close=c, volume=10)
            for i, (o, h, low, c) in enumerate(
                [
                    (100, 101, 99, 100),
                    (100, 103, 99, 102),
                    (102, 103, 101, 102),
                    (102, 103, 99, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100),
                ]
            )
        ]
        spec = NoCodeStrategySpec(
            name="stop",
            long_rules=(RuleCondition("close", ">", 0),),
            short_rules=(),
            breakeven_r=1,
            rr_ratio=10,
        )
        indicators = {"close": [b["close"] for b in candles], "atr14": [1.0] * len(candles)}
        with patch("qrl.studio.strategy_builder.compute_indicator_bundle", return_value=indicators):
            result = evaluate_custom_strategy(candles, spec)
            warm = evaluate_custom_strategy(candles, spec, entry_start_idx=2)
        self.assertEqual(result["trades"][0]["exit_idx"], 3)
        self.assertTrue(all(t["entry_idx"] >= 2 for t in warm["trades"]))
