"""How long tests wait for something that must happen: long, because it costs nothing when all is well.

A wait ends when the event comes, so a generous limit only matters on a busy machine, where a short one fails a test
although nothing is wrong. A time that is itself the subject of a test (a deadline that has to fire) is not a case for
these constants.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

#: The limit for an event, a thread, a request that arrives, a task that ends.
MUST_HAPPEN_S = 30.0
#: How long a stand-in holds something back unless the test lets it go. Longer than any wait: otherwise a wait could
#: end only because the stand-in gave up, and hide what the test looks for.
HOLD_S = 120.0


async def until(state: Callable[[], bool], what: str = "the expected state") -> None:
    """Return as soon as ``state()`` is true."""
    end = time.monotonic() + MUST_HAPPEN_S
    while not state():
        if time.monotonic() > end:
            raise AssertionError(f"{what} did not come within {MUST_HAPPEN_S:g} s")
        await asyncio.sleep(0.001)
