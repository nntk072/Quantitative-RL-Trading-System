"""Fixture checks for Studio candle calendar and source identity."""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import pandas as pd
from qrl.studio.market_feed import (
    _compute_atr,
    _compute_bollinger,
    _compute_ema,
    _detect_causal_fvgs,
    _detect_causal_swings,
    _frame_to_candles,
    _next_demo_bar_open,
    _normalize_yahoo_futures_ticks,
    _resample_candles,
    load_studio_candles,
)

from artifacts.invariants import InvariantViolationError


class StudioMarketCalendarTests(unittest.TestCase):
    """Exercise source clocks using only synthetic and local fixture data."""

    def test_yahoo_futures_float32_noise_is_normalized_without_rounding_real_off_tick(self) -> None:
        candles = [{"open": 2400.10009766, "high": 2400.2, "low": 2400.13, "close": 2400.3}]
        _normalize_yahoo_futures_ticks(candles, "GC=F")
        self.assertEqual(candles[0]["open"], 2400.1)
        self.assertEqual(candles[0]["low"], 2400.13)
        self.assertEqual(candles[0]["close"], 2400.3)
        _normalize_yahoo_futures_ticks(candles, "AAPL")
        self.assertEqual(candles[0]["low"], 2400.13)

    def test_second_buckets_require_every_source_second_for_binance(self) -> None:
        candles = [
            {"time": t, "open": 100, "high": 102, "low": 99, "close": 101}
            for t in (0, 1, 2, 3, 4, 5, 6, 8, 9)
        ]
        bars = _resample_candles(candles, 5, complete_seconds_only=True)
        self.assertEqual([(bar["time"], bar["close_time"]) for bar in bars], [(0, 5)])
        self.assertEqual(
            _resample_candles(candles[:4] + [candles[3]], 5, complete_seconds_only=True), []
        )

    def test_binance_three_minute_interval_preserves_small_prices(self) -> None:
        rows = [[0, "0.00000012", "0.00000015", "0.00000011", "0.00000014", "2", 179999]]
        response = BytesIO(json.dumps(rows).encode())
        with (
            TemporaryDirectory() as directory,
            patch("urllib.request.urlopen", return_value=response) as request,
        ):
            result = load_studio_candles(
                Path(directory), source="binance", symbol="TESTUSDT", timeframe="M3"
            )
        self.assertIn("interval=3m", request.call_args.args[0])
        self.assertEqual(result["candles"][0]["close"], 0.00000014)

    def test_resampling_preserves_sub_micro_price_precision(self) -> None:
        candles = [
            {
                "time": t,
                "open": 0.00000012,
                "high": 0.00000015,
                "low": 0.00000011,
                "close": 0.00000014,
                "volume": 2,
            }
            for t in range(5)
        ]
        bar = _resample_candles(candles, 5, complete_seconds_only=True)[0]
        self.assertEqual(bar["open"], 0.00000012)
        self.assertEqual(bar["high"], 0.00000015)
        self.assertEqual(bar["low"], 0.00000011)
        self.assertEqual(bar["close"], 0.00000014)

    def test_incomplete_binance_seconds_are_reported_as_unavailable(self) -> None:
        rows = [[0, "1", "2", "1", "2", "0.00000012", 999]]
        response = BytesIO(json.dumps(rows).encode())
        with (
            TemporaryDirectory() as directory,
            patch("urllib.request.urlopen", return_value=response),
            self.assertRaisesRegex(InvariantViolationError, "no complete"),
        ):
            load_studio_candles(
                Path(directory), source="binance", symbol="TESTUSDT", timeframe="S5"
            )

    def test_closed_binance_bars_use_provider_close_time(self) -> None:
        now = int(datetime.now(UTC).timestamp())
        bars = [
            {
                "time": now - 120,
                "close_time": now - 60,
                "label": "closed",
                "open": 1,
                "high": 2,
                "low": 1,
                "close": 2,
                "volume": 1,
            },
            {
                "time": now - 60,
                "close_time": now + 60,
                "label": "open",
                "open": 2,
                "high": 3,
                "low": 2,
                "close": 3,
                "volume": 1,
            },
        ]
        with (
            TemporaryDirectory() as directory,
            patch("qrl.studio.market_feed._load_binance_klines", return_value=bars),
        ):
            result = load_studio_candles(
                Path(directory),
                source="binance",
                symbol="TESTUSDT",
                timeframe="M1",
                closed_only=True,
            )
        self.assertEqual([bar["label"] for bar in result["candles"]], ["closed"])
        with (
            TemporaryDirectory() as directory,
            patch("qrl.studio.market_feed._load_binance_klines", return_value=bars[:1]),
        ):
            result = load_studio_candles(
                Path(directory),
                source="binance",
                symbol="TESTUSDT",
                timeframe="M1",
                closed_only=True,
            )
        self.assertEqual([bar["label"] for bar in result["candles"]], ["closed"])

    def test_open_binance_bar_cannot_bind_a_closed_paper_feed(self) -> None:
        now = int(datetime.now(UTC).timestamp())
        bars = [
            {
                "time": now,
                "close_time": now + 60,
                "label": "open",
                "open": 1,
                "high": 2,
                "low": 1,
                "close": 2,
                "volume": 1,
            }
        ]
        with (
            TemporaryDirectory() as directory,
            patch("qrl.studio.market_feed._load_binance_klines", return_value=bars),
            self.assertRaisesRegex(InvariantViolationError, "no complete"),
        ):
            load_studio_candles(
                Path(directory),
                source="binance",
                symbol="TESTUSDT",
                timeframe="M1",
                closed_only=True,
            )

    def test_indicators_preserve_small_source_prices(self) -> None:
        closes = [1.2e-7, 1.4e-7, 1.6e-7]
        bars = [{"high": p + 1e-8, "low": p - 1e-8, "close": p} for p in closes]
        ema = _compute_ema(closes, 3)
        atr = _compute_atr(bars)
        upper, lower = _compute_bollinger(closes, 3)
        assert ema[0] is not None and ema[-1] is not None
        assert atr[-1] is not None and upper[-1] is not None and lower[-1] is not None
        self.assertAlmostEqual(ema[0], closes[0], delta=1e-20)
        self.assertGreater(ema[-1], 0)
        self.assertGreater(atr[-1], 0)
        self.assertGreater(upper[-1], lower[-1])

    def test_structure_preserves_small_source_prices(self) -> None:
        highs = [2e-8, 3e-8, 5e-8, 4e-8, 6e-8]
        lows = [1e-8, 2e-8, 4e-8, 3e-8, 5e-8]
        bars = [{"high": high, "low": low} for high, low in zip(highs, lows, strict=True)]
        swings = _detect_causal_swings(bars, 1)
        gaps = _detect_causal_fvgs(bars)
        self.assertTrue(any(p["price"] == 5e-8 for p in swings))
        self.assertTrue(any(g["low"] > 0 and g["high"] > g["low"] for g in gaps))

    def test_calendar_month_and_year_boundaries(self) -> None:
        february = datetime(2028, 2, 1, tzinfo=UTC)
        march = _next_demo_bar_open(february, "MN1")
        self.assertEqual(march, datetime(2028, 3, 1, tzinfo=UTC))
        self.assertEqual((march - february).days, 29)
        december = datetime(2027, 12, 1, tzinfo=UTC)
        self.assertEqual(_next_demo_bar_open(december, "MN1"), datetime(2028, 1, 1, tzinfo=UTC))
        self.assertEqual(
            _next_demo_bar_open(datetime(2028, 1, 1, tzinfo=UTC), "Y1"),
            datetime(2029, 1, 1, tzinfo=UTC),
        )

    def test_demo_candles_follow_calendar_and_keep_stable_ids(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for timeframe in ("W1", "MN1", "Y1"):
                with self.subTest(timeframe=timeframe):
                    result = load_studio_candles(root, timeframe=timeframe, limit=20)
                    longer = load_studio_candles(root, timeframe=timeframe, limit=30)
                    candles = result["candles"]
                    self.assertEqual(candles[0]["candle_id"], longer["candles"][0]["candle_id"])
                    for current, following in zip(candles, candles[1:], strict=False):
                        self.assertEqual(current["close_time"], following["time"])
                    self.assertEqual(result["timestamp_unit"], "epoch_seconds_utc")
                    self.assertEqual(result["actual_source"], "demo")

    def test_local_wall_clock_and_missing_bars_are_not_filled(self) -> None:
        frame = pd.DataFrame(
            {
                "open": [100.0, 101.0],
                "high": [102.0, 103.0],
                "low": [99.0, 100.0],
                "close": [101.0, 102.0],
            },
            index=pd.to_datetime(["2025-01-02 09:30", "2025-01-02 10:15"]),
        )
        candles = _frame_to_candles(frame, 20, timezone="America/New_York")
        self.assertEqual(
            candles[0]["time"], int(datetime(2025, 1, 2, 14, 30, tzinfo=UTC).timestamp())
        )
        self.assertEqual(candles[1]["time"] - candles[0]["time"], 2700)
        self.assertEqual(len(_resample_candles(candles, 900)), 2)

    def test_source_supplied_close_is_preserved(self) -> None:
        supplied = [
            {
                "time": 1000,
                "close_time": 1120,
                "label": "fixture",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
                "volume": 2.0,
            }
        ]
        with (
            TemporaryDirectory() as directory,
            patch("qrl.studio.market_feed._load_binance_klines", return_value=supplied),
        ):
            result = load_studio_candles(
                Path(directory), source="binance", symbol="TEST", timeframe="M15"
            )
        self.assertEqual(result["requested_source"], "binance")
        self.assertEqual(result["actual_source"], "binance")
        self.assertEqual(result["candles"][0]["close_time"], 1120)
        self.assertEqual(result["candles"][0]["candle_id"], "binance:TEST:M15:1000")

    def test_unsupported_source_timeframes_do_not_substitute_other_intervals(self) -> None:
        with TemporaryDirectory() as directory:
            for source, timeframe in (("binance", "Y1"), ("yfinance", "H2"), ("yfinance", "S5")):
                with (
                    self.subTest(source=source, timeframe=timeframe),
                    self.assertRaisesRegex(InvariantViolationError, "not supported"),
                ):
                    load_studio_candles(
                        Path(directory), source=source, symbol="TEST", timeframe=timeframe
                    )

    def test_price_units_require_matching_source_and_symbol(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            known = load_studio_candles(root, source="demo", symbol="US100.cash", limit=20)
            unknown = load_studio_candles(root, source="demo", symbol="UNKNOWN", limit=20)
            self.assertEqual(known["price_unit"], "index points")
            self.assertIsNone(unknown["price_unit"])


class TestChartDateNavigation(unittest.TestCase):
    def test_local_history_ends_at_selected_utc_day(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data" / "bars.csv"
            path.parent.mkdir()
            path.write_text(
                "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
                "2023.12.29\t14:30:00\t100\t102\t99\t101\t10\t0\t1\n"
                "2024.01.02\t14:30:00\t101\t104\t100\t103\t12\t0\t1\n",
                encoding="utf-8",
            )
            result = load_studio_candles(
                root,
                source="local_csv",
                file_path="data/bars.csv",
                symbol="TEST",
                end_date="2023-12-29",
            )
            self.assertEqual(len(result["candles"]), 1)
            self.assertTrue(result["candles"][0]["label"].startswith("2023-12-29"))


class TestPaperSizing(unittest.TestCase):
    def test_cash_and_percent_risk_round_down_to_supported_quantity(self) -> None:
        from qrl.studio.replay import compute_paper_position_size

        common = dict(
            equity=100000.0,
            entry_price=100.0,
            stop_price=97.0,
            point_value=20.0,
            quantity_step=1.0,
            max_quantity=100.0,
        )
        cash = compute_paper_position_size(mode="cash_risk", amount=250.0, **common)
        percent = compute_paper_position_size(mode="percent_risk", amount=0.25, **common)
        notional = compute_paper_position_size(mode="notional", amount=10000.0, **common)
        self.assertEqual(cash["qty"], 4)
        self.assertEqual(cash["risk_usd"], 240)
        self.assertEqual(percent["qty"], cash["qty"])
        self.assertEqual(notional["qty"], 5)

    def test_size_below_one_step_is_not_rounded_up(self) -> None:
        from qrl.studio.replay import compute_paper_position_size

        result = compute_paper_position_size(
            mode="cash_risk",
            amount=10,
            equity=100000,
            entry_price=100,
            stop_price=90,
            point_value=20,
            quantity_step=1,
            max_quantity=0,
        )
        self.assertEqual(result["qty"], 0)


class TestMarketWatchlist(unittest.TestCase):
    def test_aliases_resolve_to_market_sources(self) -> None:
        from qrl.studio.market_feed import search_studio_symbols

        for query, ticker, source in (
            ("US100", "^NDX", "yfinance"),
            ("NQ", "NQ=F", "yfinance"),
            ("ES", "ES=F", "yfinance"),
            ("GC", "GC=F", "yfinance"),
            ("BTC", "BTCUSDT", "binance"),
            ("Euro", "EURUSD=X", "yfinance"),
            ("Nvidia", "NVDA", "yfinance"),
            ("Apple", "AAPL", "yfinance"),
        ):
            with self.subTest(query=query):
                result = search_studio_symbols(Path.cwd(), query)
                self.assertEqual((result[0]["ticker"], result[0]["source"]), (ticker, source))

    def test_remote_quotes_use_provider_bars_and_previous_close(self) -> None:
        from qrl.studio.market_feed import get_watchlist_quotes

        bars = [
            {"time": 1, "open": 100, "high": 105, "low": 99, "close": 104, "volume": 5},
            {"time": 2, "open": 104, "high": 109, "low": 103, "close": 108, "volume": 6},
        ]
        targets = [{"ticker": "NVDA", "source": "yfinance", "market": "stocks"}]
        with patch("qrl.studio.market_feed._yahoo_watchlist_bars", return_value={"NVDA": bars}):
            quote = get_watchlist_quotes(Path.cwd(), targets, refresh_remote=True)[0]
        self.assertEqual(quote["last"], 108)
        self.assertEqual(quote["prev_close"], 104)
        self.assertEqual(quote["actual_source"], "yfinance")
        self.assertFalse(quote["is_synthetic_demo"])

    def test_missing_remote_data_is_never_replaced_by_demo(self) -> None:
        from qrl.studio.market_feed import get_watchlist_quotes

        with patch("qrl.studio.market_feed._yahoo_watchlist_bars", return_value={}):
            quotes = get_watchlist_quotes(Path.cwd(), refresh_remote=True)
        self.assertTrue(quotes)
        self.assertTrue(all(q["source"] != "demo" for q in quotes))
        self.assertIsNone(next(q for q in quotes if q["ticker"] == "^NDX")["last"])


class TestPaperInstrumentTerms(unittest.TestCase):
    def test_futures_use_contract_multipliers_and_whole_contracts(self) -> None:
        from qrl.studio.instruments import paper_instrument_terms

        for symbol, value in (("NQ=F", 20), ("ES=F", 50), ("GC=F", 100)):
            with self.subTest(symbol=symbol):
                terms = paper_instrument_terms("yfinance", symbol, 0.01)
                self.assertEqual((terms.point_value, terms.quantity_step), (value, 1))
        self.assertEqual(paper_instrument_terms("binance", "BTCUSDT", 0.01).point_value, 1)
        for symbol, tick in (("NQ=F", 0.25), ("ES=F", 0.25), ("GC=F", 0.10)):
            self.assertEqual(paper_instrument_terms("yfinance", symbol, 0.01).tick_size, tick)
        self.assertIsNone(paper_instrument_terms("binance", "BTCUSDT", 0.01).tick_size)

    def test_binance_tick_size_uses_matching_public_price_filter(self) -> None:
        from io import BytesIO

        from qrl.studio.market_feed import _binance_tick_size, get_binance_tick_size

        payload = b'{"symbols":[{"symbol":"BTCUSDT","filters":[{"filterType":"PRICE_FILTER","tickSize":"0.01"}]}]}'
        _binance_tick_size.cache_clear()
        with patch(
            "qrl.studio.market_feed.urllib.request.urlopen", return_value=BytesIO(payload)
        ) as fetch:
            self.assertEqual(get_binance_tick_size("BTCUSDT"), 0.01)
            self.assertIsNone(get_binance_tick_size("../BTC"))
            fetch.assert_called_once()
        _binance_tick_size.cache_clear()
        with patch("qrl.studio.market_feed.urllib.request.urlopen", side_effect=OSError("offline")):
            self.assertIsNone(get_binance_tick_size("BTCUSDT"))
        _binance_tick_size.cache_clear()

    def test_pending_fill_preserves_paper_point_value(self) -> None:
        from qrl.studio.replay import StudioPaperSession

        session = StudioPaperSession()
        session.place_pending_order(
            side="long",
            order_type="limit",
            trigger_price=100,
            stop_price=95,
            target_price=110,
            qty=1,
            point_value=20,
        )
        session._fill_pending(opening=101, high=102, low=99, timestamp=1000, idx=1)
        self.assertIsNotNone(session.open_position)
        assert session.open_position is not None
        self.assertEqual(session.open_position.point_value, 20)
        snap = session.close_open_position(bar_idx=2, exit_time=1100, exit_price=105)
        self.assertEqual(snap["trades"][-1]["pnl_usd"], 100)


class TestVerifiedPaperFeed(unittest.TestCase):
    def test_refresh_consumes_new_bars_and_preserves_exposure(self) -> None:
        from qrl.studio.replay import StudioPaperSession

        bars = [
            {
                "time": 1000 + i * 60,
                "open": 100 + i,
                "high": 102 + i,
                "low": 99 + i,
                "close": 101 + i,
            }
            for i in range(3)
        ]
        identity = {
            "actual_source": "yfinance",
            "symbol": "NQ=F",
            "timeframe": "M1",
            "location": "yfinance:NQ=F",
            "revision": "1",
        }
        session = StudioPaperSession()
        session.bind_feed(identity)
        session.anchor_replay(bars[:1], 0)
        session.place_manual_order(
            side="long",
            bar_idx=0,
            entry_time=1000,
            entry_price=100,
            stop_price=90,
            target_price=110,
            qty=1,
            point_value=20,
        )
        with self.assertRaises(InvariantViolationError):
            session.advance_verified_feed(bars, {**identity, "symbol": "ES=F"})
        self.assertEqual(session.last_price, 100)
        seen = []
        session.advance_verified_feed(
            bars, {**identity, "revision": "2"}, lambda previous, idx: seen.append((previous, idx))
        )
        self.assertEqual([idx for _, idx in seen], [1, 2])
        assert session.open_position is not None
        self.assertEqual(session.open_position.point_value, 20)
        self.assertEqual(session.snapshot()["account"]["unrealized_pnl_usd"], 60)


class TestLiveAlertTiming(unittest.TestCase):
    def test_live_rule_does_not_trigger_on_earlier_observation(self) -> None:
        from datetime import timedelta

        from qrl.studio.alerts import StudioAlertEngine

        engine = StudioAlertEngine()
        engine.create_rule(
            symbol="NVDA",
            condition="crosses_above",
            target_price=100,
            source="yfinance",
            scope="live",
            timeframe="M1",
            max_age_seconds=7200,
        )
        now = datetime.now(UTC)
        args: dict[str, Any] = dict(
            symbol="NVDA",
            prev_price=99,
            current_price=101,
            source="yfinance",
            scope="live",
            timeframe="M1",
        )
        self.assertEqual(
            engine.evaluate_price(**args, event_time=(now - timedelta(minutes=1)).isoformat()), []
        )
        self.assertEqual(len(engine.evaluate_price(**args, event_time=now.isoformat())), 1)


class TestYahooDownloadSerialization(unittest.TestCase):
    def test_chart_and_watchlist_downloads_do_not_overlap(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Lock
        from time import sleep

        from qrl.studio.market_feed import _download_yahoo

        lock = Lock()
        active = 0
        peak = 0

        def download(*args: object, **kwargs: object) -> pd.DataFrame:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            sleep(0.02)
            with lock:
                active -= 1
            return pd.DataFrame({"Close": [1.0]})

        with patch("yfinance.download", side_effect=download), ThreadPoolExecutor(4) as pool:
            list(pool.map(_download_yahoo, ["^NDX", ["NVDA", "AAPL"], "NQ=F", "ES=F"]))
        self.assertEqual(peak, 1)


class TestMarketPrecisionAndAdmission(unittest.TestCase):
    def test_yahoo_forex_preserves_source_precision(self) -> None:
        frame = pd.DataFrame(
            {"Open": [1.08451], "High": [1.08479], "Low": [1.08431], "Close": [1.08467]},
            index=pd.DatetimeIndex(["2026-01-02T12:00:00Z"]),
        )
        bar = _frame_to_candles(frame, 20, price_decimals=8)[0]
        self.assertEqual(bar["close"], 1.08467)
        self.assertEqual(bar["low"], 1.08431)

    def test_only_supported_market_terms_allow_paper_orders(self) -> None:
        from qrl.studio.instruments import supports_paper_instrument

        self.assertTrue(supports_paper_instrument("yfinance", "EURUSD=X"))
        self.assertTrue(supports_paper_instrument("binance", "BTCUSDT"))
        self.assertFalse(supports_paper_instrument("yfinance", "EURJPY=X"))
        self.assertFalse(supports_paper_instrument("binance", "UNKNOWNUSDT"))


class TestPaperChartAdmission(unittest.TestCase):
    def test_open_binance_bar_does_not_replace_bound_chart(self) -> None:
        from threading import Thread
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        from qrl.studio.server import StudioState, serve_studio

        with TemporaryDirectory() as directory:
            state = StudioState(Path(directory))
            now = int(datetime.now(UTC).timestamp())
            open_bar = [
                {
                    "time": now,
                    "close_time": now + 60,
                    "label": "open",
                    "open": 1,
                    "high": 2,
                    "low": 1,
                    "close": 2,
                    "volume": 1,
                }
            ]
            with (
                patch("qrl.studio.market_feed._load_binance_klines", return_value=open_bar),
                serve_studio(state, port=0) as server,
            ):
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/api/chart/load"

                    def post(payload: dict[str, object]) -> int:
                        request = Request(
                            url,
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        try:
                            with urlopen(request, timeout=10) as response:
                                return int(response.status)
                        except HTTPError as exc:
                            return exc.code

                    self.assertEqual(post({"source": "demo", "symbol": "US100.cash"}), 200)
                    assert state.active_feed_identity is not None
                    identity = state.active_feed_identity.copy()
                    candles = list(state.active_candles)
                    self.assertEqual(
                        post({"source": "binance", "symbol": "BTCUSDT", "timeframe": "M1"}), 400
                    )
                    self.assertEqual(state.active_feed_identity, identity)
                    self.assertEqual(state.active_candles, candles)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

    def test_market_paper_load_requires_closed_bars_and_cannot_reset(self) -> None:
        import json
        from threading import Thread
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        from qrl.studio.server import StudioState, serve_studio

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = load_studio_candles(root, source="demo", symbol="^NDX", limit=20)
            fixture.update(source="yfinance", actual_source="yfinance")

            def post(
                url: str, payload: dict[str, object], route: str = "/api/chart/load"
            ) -> tuple[int, dict[str, Any]]:
                request = Request(
                    url + route,
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urlopen(request, timeout=10) as response:
                        return response.status, json.load(response)
                except HTTPError as exc:
                    return exc.code, json.load(exc)

            state = StudioState(root)
            with (
                patch("qrl.studio.server.load_studio_candles", return_value=fixture) as provider,
                serve_studio(state, port=0) as server,
            ):
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}"
                    status, _ = post(
                        url, {"source": "yfinance", "symbol": "^NDX", "closed_only": False}
                    )
                    self.assertEqual(status, 200)
                    self.assertIs(provider.call_args.kwargs["closed_only"], True)
                    assert state.paper_session.feed_identity is not None
                    before = state.paper_session.feed_identity.copy()
                    status, _ = post(
                        url, {"source": "yfinance", "symbol": "^NDX", "reset_session": True}
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(state.paper_session.feed_identity, before)
                    self.assertEqual(provider.call_count, 1)
                    status, _ = post(
                        url,
                        {
                            "mode": "percent_risk",
                            "amount": 1,
                            "entry_price": 100,
                            "stop_price": 95,
                            "source": "binance",
                            "symbol": "BTCUSDT",
                        },
                        "/api/trade/size-calc",
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(state.paper_session.feed_identity, before)
                    status, _ = post(
                        url,
                        {"source": "yfinance", "symbol": "NQ=F", "timeframe": "M15"},
                        "/api/chart/refresh",
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(state.paper_session.feed_identity, before)
                    self.assertEqual(provider.call_count, 1)
                finally:
                    server.shutdown()
                    thread.join()


class TestVerifiedFeedGaps(unittest.TestCase):
    def test_binance_gap_rejects_entire_continuation_without_mutation(self) -> None:
        from qrl.studio.replay import StudioPaperSession

        bars = [
            {"time": t, "close_time": t + 60, "open": 100, "high": 102, "low": 99, "close": 101}
            for t in (1000, 1060, 1180)
        ]
        identity = {
            "actual_source": "binance",
            "symbol": "BTCUSDT",
            "timeframe": "M1",
            "location": "",
        }
        session = StudioPaperSession()
        session.bind_feed(identity)
        session.anchor_replay(bars, 0)
        with self.assertRaisesRegex(InvariantViolationError, "gap"):
            session.advance_verified_feed(bars, identity)
        self.assertEqual(session._last_replay_idx, 0)
        assert session._last_replay_bar is not None
        self.assertEqual(session._last_replay_bar[0], 1000)
