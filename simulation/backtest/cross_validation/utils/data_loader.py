import datetime as dt
import os

import backtrader as bt
import pandas as pd
import yfinance as yf


def load_data_from_csv(file_path, date_format="%Y-%m-%d"):
    """Load a CSV file into a Backtrader pandas data feed.

    If the parsed index is not already datetime, the ``date`` column (or else ``datetime``)
    is parsed with ``date_format`` and used as the index. The feed reads the datetime from
    the index and takes open, high, low, close and volume from columns 0 to 4; it has no
    open-interest column.

    Args:
        file_path: Path to the CSV file.
        date_format: ``strptime`` format used to parse the date column.

    Returns:
        Backtrader ``PandasData`` feed over the loaded frame.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found")

    df = pd.read_csv(file_path, parse_dates=True)

    # A non-datetime index is replaced by the parsed 'date' or 'datetime' column when present.
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], format=date_format)
            df.set_index("date", inplace=True)
        elif "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"], format=date_format)
            df.set_index("datetime", inplace=True)

    data_feed = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open=0,
        high=1,
        low=2,
        close=3,
        volume=4,
        openinterest=-1,
    )

    return data_feed


def download_data_from_yahoo(symbol, start_date, end_date, timeframe="1d"):
    """Download bars from Yahoo Finance into a Backtrader pandas data feed.

    String dates are parsed as ``YYYY-MM-DD``. The downloaded frame's ticker column level
    is dropped before wrapping it in the feed.

    Args:
        symbol: Ticker symbol to download.
        start_date: Inclusive start, a ``YYYY-MM-DD`` string or datetime.
        end_date: End date, a ``YYYY-MM-DD`` string or datetime.
        timeframe: Yahoo interval string, for example ``1d``.

    Returns:
        Backtrader ``PandasData`` feed over the downloaded frame.
    """
    if isinstance(start_date, str):
        start_date = dt.datetime.strptime(start_date, "%Y-%m-%d")
    if isinstance(end_date, str):
        end_date = dt.datetime.strptime(end_date, "%Y-%m-%d")

    data = yf.download(symbol, start=start_date, end=end_date, interval=timeframe)
    data_single_level = data.copy()
    data_single_level.columns = data_single_level.columns.droplevel(1)

    data_feed = bt.feeds.PandasData(dataname=data_single_level)

    return data_feed
