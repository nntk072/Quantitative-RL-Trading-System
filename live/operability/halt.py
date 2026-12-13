"""Emergency halt: an operator file that blocks new risk.

The halt is a file, so an operator can raise it from a shell with no running process, and it survives
a restart. While the file exists the runtime keeps reconciling but sends nothing. Clearing the file
does not clear a broker-driven halt; the runtime's own reconciliation decides that.
"""

from __future__ import annotations

from pathlib import Path


class EmergencyHalt:
    """Checks and raises the operator halt file."""

    def __init__(self, path: Path) -> None:
        """Create the switch.

        Args:
            path: The halt file; its presence means halted.
        """
        self.path = path

    def active(self) -> bool:
        """Return True when the halt file exists.

        Returns:
            True when the halt file exists.
        """
        return self.path.exists()

    def raise_halt(self, reason: str) -> None:
        """Create the halt file, with the reason written in it.

        Args:
            reason: Why the operator halted.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(reason + "\n", encoding="utf-8")

    def clear(self) -> None:
        """Remove the halt file if it exists."""
        if self.path.exists():
            self.path.unlink()
