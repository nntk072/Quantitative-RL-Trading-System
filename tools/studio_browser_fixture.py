"""Temporary offline Studio server for browser contract checks."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

if TYPE_CHECKING:
    from qrl.studio import StudioState


@contextmanager
def studio_browser_fixture(
    configure: Callable[[Path, StudioState], None] | None = None,
    bundle: Path | None = None,
) -> Iterator[str]:
    """Serve the built Studio against disposable state and synthetic resources."""
    from qrl.studio import StudioState, market_feed, serve_studio, server

    load_candles = market_feed.load_studio_candles

    def fixture_candles(repo_root: Path, **options: Any) -> dict[str, Any]:
        """Return deterministic candles while preserving the requested source identity."""
        source = options.get("source", "demo")
        if source not in {"yfinance", "binance"}:
            return load_candles(repo_root, **options)
        result = load_candles(repo_root, **{**options, "source": "demo"})
        if source == "binance":
            # Match the fixture's published 0.05 price increment.
            for bar in result["candles"]:
                for key in ("open", "high", "low", "close"):
                    bar[key] = round(round(bar[key] / 0.05) * 0.05, 2)
        result.update(
            source=source,
            actual_source=source,
            price_unit=market_feed._PRICE_UNITS.get(
                (str(source), str(options.get("symbol", "")).strip())
            ),
        )
        return result

    def fixture_quotes(tickers: list[str], _bucket: int) -> dict[str, Any]:
        """Return synthetic quotes for each requested fixture ticker."""
        return {
            ticker: load_candles(
                Path.cwd(), source="demo", symbol=ticker, timeframe="D1", limit=20
            )["candles"]
            for ticker in tickers
        }

    def fixture_crypto(ticker: str, _bucket: int) -> list[dict[str, Any]]:
        """Return synthetic candles for the requested crypto ticker."""
        return cast(list[dict[str, Any]], fixture_quotes([ticker], 0)[ticker])

    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="qrl-studio-browser-") as directory:
        workspace = Path(directory)
        (workspace / "config/base").mkdir(parents=True)
        shutil.copyfile(root / "config/base/default.yaml", workspace / "config/base/default.yaml")
        state = StudioState(repo_root=workspace)
        if configure is not None:
            configure(workspace, state)
        resources = {
            "hostname": "fixture-host",
            "cpu_count": 2,
            "ram_available_gb": 4,
            "ram_total_gb": 8,
            "ram_used_gb": 4,
            "disk_total_gb": 100,
            "disk_used_gb": 50,
            "disk_free_gb": 50,
            "qrl_native_available": False,
            "gpu": {"cuda_available": False},
            "slurm_available": False,
            "slurm_jobs": [],
            "recommendations": {
                "recommended_device": "cpu",
                "recommended_n_envs": 1,
                "recommended_batch_size": 64,
            },
        }
        with (
            patch.object(server, "_STATIC_DIST_DIR", bundle.resolve()) if bundle else nullcontext(),
            patch.object(server, "detect_compute_resources", return_value=resources),
            patch.object(server, "load_studio_candles", side_effect=fixture_candles),
            patch.object(
                market_feed,
                "binance_depth_snapshot",
                side_effect=lambda symbol: {
                    "source": "binance",
                    "symbol": symbol,
                    "as_of": 0,
                    "mid_price": 100.0,
                    "asks": [{"price": 101.0, "size": 2.0}],
                    "bids": [{"price": 99.0, "size": 3.0}],
                },
            ),
            patch.object(server, "get_binance_tick_size", return_value=0.05),
            patch("qrl.studio.tickets.get_binance_tick_size", return_value=0.05),
            patch.object(market_feed, "_yahoo_watchlist_bars", side_effect=fixture_quotes),
            patch.object(market_feed, "_binance_watchlist_bars", side_effect=fixture_crypto),
            patch(
                "qrl.studio.governance.inspect_slurm_inventory",
                return_value={"available": False, "partitions": []},
            ),
            patch.object(
                server,
                "inspect_slurm_inventory",
                return_value={"available": False, "partitions": []},
            ),
            patch.object(
                server, "inspect_slurm_jobs", return_value={"available": False, "jobs": []}
            ),
            serve_studio(state, port=0) as http,
        ):
            # Wait for request handlers before tearing down native data libraries.
            http.daemon_threads = False
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{http.server_port}"
            finally:
                http.shutdown()
                thread.join()
