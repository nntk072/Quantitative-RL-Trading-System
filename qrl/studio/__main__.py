"""Entrypoint for ``python -m qrl.studio``."""

from __future__ import annotations

from .server import main as _server_main


def main() -> int:
    """Invoke the QRL Studio CLI server entrypoint.

    Returns:
        Exit status returned by :func:`qrl.studio.server.main`.
    """
    return _server_main()


if __name__ == "__main__":
    raise SystemExit(main())
