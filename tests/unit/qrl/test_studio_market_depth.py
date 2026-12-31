"""Verify public depth parsing without contacting a market provider."""

import json
import unittest
from unittest.mock import MagicMock, patch

from qrl.studio.market_feed import (
    _binance_depth_snapshot,
    _load_binance_klines,
    binance_depth_snapshot,
)

from artifacts.invariants import InvariantViolationError


class StudioMarketDepthTests(unittest.TestCase):
    def tearDown(self) -> None:
        _binance_depth_snapshot.cache_clear()

    @patch("qrl.studio.market_feed.urllib.request.urlopen")
    def test_depth_is_sorted_and_uses_only_valid_levels(self, urlopen: MagicMock) -> None:
        response = urlopen.return_value.__enter__.return_value
        response.read.return_value = json.dumps(
            {
                "asks": [["102", "1"], ["101", "2"], ["NaN", "4"]],
                "bids": [["99", "2"], ["100", "3"], ["bad"]],
            }
        ).encode()
        depth = binance_depth_snapshot("btcusdt")
        self.assertEqual(depth["symbol"], "BTCUSDT")
        self.assertEqual([x["price"] for x in depth["asks"]], [102, 101])
        self.assertEqual([x["price"] for x in depth["bids"]], [100, 99])
        self.assertEqual(depth["mid_price"], 100.5)
        binance_depth_snapshot("BTCUSDT")
        self.assertEqual(urlopen.call_count, 1)

    @patch("qrl.studio.market_feed.urllib.request.urlopen")
    def test_unsupported_symbol_never_calls_provider(self, urlopen: MagicMock) -> None:
        with self.assertRaises(InvariantViolationError):
            binance_depth_snapshot("UNSUPPORTED")
        urlopen.assert_not_called()

    @patch("qrl.studio.market_feed.urllib.request.urlopen")
    def test_history_pages_are_ordered_and_do_not_overlap(self, urlopen: MagicMock) -> None:
        def page(times: range) -> MagicMock:
            response = MagicMock()
            rows = [[t * 1000, "1", "2", "1", "2", "3", t * 1000 + 999] for t in times]
            response.__enter__.return_value.read.return_value = json.dumps(rows).encode()
            return response

        urlopen.side_effect = [page(range(1001, 2001)), page(range(1000, 1001))]
        candles = _load_binance_klines("BTCUSDT", "M1", 1001)
        self.assertEqual(len(candles), 1001)
        self.assertEqual([candles[0]["time"], candles[-1]["time"]], [1000, 2000])
        self.assertIn("endTime=1000999", urlopen.call_args_list[1].args[0])


if __name__ == "__main__":
    unittest.main()
