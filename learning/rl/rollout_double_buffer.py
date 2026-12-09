"""Double-buffered rollout storage: collection fills one slot while the learner reads the other.

Two :class:`TypedRolloutStore` slots cycle through four states::

    FREE --acquire_collection--> FILLING --publish--> READY
      ^                                                 |
      |                                          acquire_learning
      |                                                 v
      +----------------------release---------------- LEARNING

A slot has one owner at a time. The collector writes only a FILLING slot, and
the learner reads only a LEARNING slot. A slot that the learner holds is never
handed to the collector, so the learner's arrays cannot be overwritten while
it reads them. When both slots are busy, the caller waits on a condition
variable, up to an explicit timeout, and nothing is dropped.

The primitive fixes the ownership rules only. It does not change which
collector or learner uses it. The SB3 PPO and SAC paths do not use it, and no
learning behaviour changes because it exists.
"""

from __future__ import annotations

import enum
import threading
from dataclasses import dataclass

from learning.rl.rollout_store import RolloutLayout, TypedRolloutStore


class SlotState(enum.Enum):
    """Ownership state of one rollout slot."""

    FREE = "free"
    FILLING = "filling"
    READY = "ready"
    LEARNING = "learning"


@dataclass(frozen=True, slots=True)
class RolloutLease:
    """A slot handed to one owner, with its store.

    Attributes:
        slot: Index of the slot, 0 or 1.
        store: Store of that slot. Use it only while the lease is held.
    """

    slot: int
    store: TypedRolloutStore


class RolloutDoubleBuffer:
    """Two rollout slots with explicit ownership handed between a collector and a learner.

    The collector calls :meth:`acquire_collection`, fills the store, and calls
    :meth:`publish`. The learner calls :meth:`acquire_learning`, reads the store,
    and calls :meth:`release`. Release resets the store, so the next collection
    starts from zeros.
    """

    def __init__(self, layout: RolloutLayout) -> None:
        """Allocate both slots from one layout.

        Args:
            layout: Shape contract shared by both slots.
        """
        self._stores = (TypedRolloutStore(layout), TypedRolloutStore(layout))
        self._states: list[SlotState] = [SlotState.FREE, SlotState.FREE]
        self._condition = threading.Condition()

    @property
    def states(self) -> tuple[SlotState, SlotState]:
        """Return the current state of both slots.

        Returns:
            The state of slot 0 and slot 1.
        """
        with self._condition:
            return (self._states[0], self._states[1])

    def acquire_collection(self, timeout_s: float | None = None) -> RolloutLease:
        """Wait for a free slot and give it to the collector.

        Args:
            timeout_s: Seconds to wait, or ``None`` to wait without a limit.

        Returns:
            A lease on a slot now in ``FILLING``.

        Raises:
            TimeoutError: If no slot became free within ``timeout_s``.
        """
        with self._condition:
            slot = self._take(SlotState.FREE, timeout_s)
            self._states[slot] = SlotState.FILLING
            return RolloutLease(slot=slot, store=self._stores[slot])

    def publish(self, lease: RolloutLease) -> None:
        """Mark a filled slot ready for the learner.

        Args:
            lease: Lease returned by :meth:`acquire_collection`.

        Raises:
            RuntimeError: If the slot is not being filled under this lease.
            ValueError: If the rollout has fewer rows than its layout requires.
        """
        with self._condition:
            self._require(lease, SlotState.FILLING)
            if not lease.store.full:
                raise ValueError(
                    f"rollout has {lease.store.position} of {lease.store.layout.n_steps} rows; "
                    "publish needs a full rollout"
                )
            self._states[lease.slot] = SlotState.READY
            self._condition.notify_all()

    def acquire_learning(self, timeout_s: float | None = None) -> RolloutLease:
        """Wait for a ready slot and give it to the learner.

        Args:
            timeout_s: Seconds to wait, or ``None`` to wait without a limit.

        Returns:
            A lease on a slot now in ``LEARNING``.

        Raises:
            TimeoutError: If no slot became ready within ``timeout_s``.
        """
        with self._condition:
            slot = self._take(SlotState.READY, timeout_s)
            self._states[slot] = SlotState.LEARNING
            return RolloutLease(slot=slot, store=self._stores[slot])

    def release(self, lease: RolloutLease) -> None:
        """Return a learner's slot to the collector after resetting it.

        Args:
            lease: Lease returned by :meth:`acquire_learning`.

        Raises:
            RuntimeError: If the slot is not being read under this lease.
        """
        with self._condition:
            self._require(lease, SlotState.LEARNING)
            lease.store.reset()
            self._states[lease.slot] = SlotState.FREE
            self._condition.notify_all()

    def _take(self, wanted: SlotState, timeout_s: float | None) -> int:
        """Wait until a slot is in ``wanted`` and return its index.

        Args:
            wanted: State to wait for.
            timeout_s: Seconds to wait, or ``None`` for no limit.

        Returns:
            Index of the first slot in ``wanted``.

        Raises:
            TimeoutError: If no slot reached ``wanted`` in time.
        """
        ready = self._condition.wait_for(lambda: wanted in self._states, timeout=timeout_s)
        if not ready:
            raise TimeoutError(f"no rollout slot became {wanted.value} within {timeout_s} s")
        return self._states.index(wanted)

    def _require(self, lease: RolloutLease, expected: SlotState) -> None:
        """Check that a lease still owns its slot in the expected state.

        Args:
            lease: Lease presented by the caller.
            expected: State the slot must be in.

        Raises:
            RuntimeError: If the slot is in another state.
        """
        if lease.slot not in (0, 1) or self._states[lease.slot] is not expected:
            raise RuntimeError(
                f"slot {lease.slot} is {self._states[lease.slot].value}, expected {expected.value}"
            )
