#!/usr/bin/env python3
"""T16 bounded timestamp association and explicit owned-buffer lifetime.

Implements the Chapter 15 (Section 15.7) frame-ownership ledger exercise and
serves as the core ownership primitive imported by ``projects/project_systems.py``
(P03 end-to-end replay).

Note on scope relative to Lab L15 (Section 15.8 / Table 15-3):
  - This module exercises *buffer ownership* (T16): pairing asynchronous image
    buffers and metadata results by capture timestamp, enforcing bounded pending
    stores (default ``capacity=2`` unmatched items per store, distinct from
    Table 15-3's 4-frame pipeline capacity), expiring orphans by TTL (``ttl=5``),
    and guaranteeing every owned ``Buffer`` is released (``close()``) exactly
    once across normal processing, exceptions, overflow drops, timeouts, and
    lifecycle resets.
  - The scripted ``experiment()`` writes ``replay.json`` with ``trace``,
    ``close_counts``, ``peak_pending_images``, and ``mode``. It does *not*
    simulate the three-stage discrete-event pipeline of Table 15-3.

Usage:
  PYTHONPATH=english python3 -m companion.chapter_15.replay --output /tmp/ch15-replay
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable


class Buffer:
    """Explicitly owned single-plane byte buffer with stride-checked copying.

    Enforces single-ownership lifetime invariants (Section 15.1.3 & 15.7):
    - ``copy_plane()`` validates bounds against ``width``, ``height``,
      ``row_stride``, and ``pixel_stride`` before extracting packed bytes.
    - ``close()`` transitions the buffer to closed and increments
      ``close_count``; reading after release or releasing twice raises
      ``ValueError``.
    """

    def __init__(
        self,
        timestamp: int,
        data: bytes,
        width: int,
        height: int,
        row_stride: int,
        pixel_stride: int = 1,
    ) -> None:
        self.timestamp = timestamp
        self.data = data
        self.width = width
        self.height = height
        self.row_stride = row_stride
        self.pixel_stride = pixel_stride
        self.closed = False
        self.close_count = 0

    def copy_plane(self) -> bytes:
        """Copy the strided 2D byte plane into a contiguous packed ``bytes`` object."""
        if self.closed:
            raise ValueError("use after release")
        # Minimum row stride must cover the last pixel of a row; minimum buffer
        # length must cover the last sampled byte at (height - 1, width - 1).
        min_row_bytes = (self.width - 1) * self.pixel_stride + 1
        min_total_bytes = (self.height - 1) * self.row_stride + min_row_bytes
        if (
            min(self.width, self.height, self.pixel_stride) <= 0
            or self.row_stride < min_row_bytes
            or len(self.data) < min_total_bytes
        ):
            raise ValueError("plane bounds")
        return bytes(
            self.data[y * self.row_stride + x * self.pixel_stride]
            for y in range(self.height)
            for x in range(self.width)
        )

    def close(self) -> None:
        """Release the owned buffer; raises ``ValueError`` on double release."""
        if self.closed:
            raise ValueError("double release")
        self.closed = True
        self.close_count += 1


class Ledger:
    """Bounded FIFO timestamp-association store for paired images and results.

    Buffers and result records may arrive in either order (``image()`` first or
    ``result()`` first). Once both arrive for a timestamp, ``_drain()`` invokes
    ``processor(frame, packed_payload)`` and releases the ``Buffer`` inside a
    ``finally`` block so exceptions never leak ownership. Unmatched entries are
    bounded per store by ``capacity`` (oldest-first overflow drop) and expired by
    ``ttl`` via ``expire(now)``. Completed/dropped/expired timestamps are kept in
    a 128-entry deduplication ring (``finished``), and trace events are kept in
    a 256-entry ring (``trace``).
    """

    def __init__(
        self,
        capacity: int = 2,
        ttl: int = 5,
        processor: Callable[[Any, bytes], Any] | None = None,
    ) -> None:
        if capacity < 1 or ttl <= 0:
            raise ValueError("capacity/ttl")
        self.capacity = capacity
        self.ttl = ttl
        self.processor = processor or (lambda frame, payload: len(payload))
        self.results: OrderedDict[int, tuple[Any, float]] = OrderedDict()
        self.images: OrderedDict[int, tuple[Buffer, float]] = OrderedDict()
        self.trace: deque[dict[str, Any]] = deque(maxlen=256)
        self.finished: OrderedDict[int, bool] = OrderedDict()
        self.peak_images = 0

    def _remember(self, ts: int) -> None:
        """Record ``ts`` in the bounded 128-entry deduplication history."""
        self.finished[ts] = True
        if len(self.finished) > 128:
            self.finished.popitem(last=False)

    def result(self, frame: Any, timestamp: int, now: float) -> None:
        """Register metadata/frame result for ``timestamp`` at simulated clock ``now``."""
        if timestamp in self.finished:
            return
        if timestamp in self.results:
            if self.results[timestamp][0] != frame:
                raise ValueError("conflicting result timestamp")
            return
        self.results[timestamp] = (frame, now)
        self._drain(timestamp)
        self._bound()

    def image(self, buffer: Buffer, now: float) -> None:
        """Register an owned ``Buffer`` at simulated clock ``now`` and release duplicates."""
        ts = buffer.timestamp
        if ts in self.images or ts in self.finished:
            buffer.close()
            self.trace.append({"timestamp": ts, "state": "duplicate-image-released"})
            return
        self.images[ts] = (buffer, now)
        self._drain(ts)
        self._bound()
        # Track peak pending images after bounding so overflow drops cap live occupancy
        self.peak_images = max(self.peak_images, len(self.images))

    def _drain(self, ts: int) -> None:
        """If both image and result exist for ``ts``, process payload and always close buffer."""
        if ts not in self.results or ts not in self.images:
            return
        frame, _ = self.results.pop(ts)
        buffer, _ = self.images.pop(ts)
        try:
            value = self.processor(frame, buffer.copy_plane())
            self.trace.append(
                {"frame": frame, "timestamp": ts, "state": "processed", "value": value}
            )
        except Exception as exc:
            self.trace.append(
                {
                    "frame": frame,
                    "timestamp": ts,
                    "state": "processing-error",
                    "error": type(exc).__name__,
                }
            )
        finally:
            buffer.close()
            self._remember(ts)

    def _bound(self) -> None:
        """Enforce ``self.capacity`` per store by dropping and releasing the oldest entry."""
        for store in (self.images, self.results):
            while len(store) > self.capacity:
                ts, item = store.popitem(last=False)
                if store is self.images:
                    item[0].close()
                if ts in self.images:
                    self.images.pop(ts)[0].close()
                self.results.pop(ts, None)
                self._remember(ts)
                self.trace.append({"timestamp": ts, "state": "overflow-drop"})

    def expire(self, now: float) -> None:
        """Expire all pending images/results whose age ``now - arrival >= ttl``."""
        timestamps = {
            ts
            for store in (self.images, self.results)
            for ts, item in store.items()
            if now - item[1] >= self.ttl
        }
        for ts in sorted(timestamps):
            if ts in self.images:
                self.images.pop(ts)[0].close()
            self.results.pop(ts, None)
            self._remember(ts)
            self.trace.append({"timestamp": ts, "state": "timeout"})

    def reset(self) -> None:
        """Release all pending buffers and clear active/dedup state on session reset."""
        for buffer, _ in self.images.values():
            buffer.close()
        self.images.clear()
        self.results.clear()
        self.finished.clear()
        self.trace.append({"state": "lifecycle-reset"})


def experiment(output: Path) -> None:
    """Run the scripted 8-buffer T16 ownership replay and write ``replay.json``.

    Fixture: 8 buffers of a 3x2 byte plane (``row_stride=8``, ``pixel_stride=2``,
    16-byte backing store; ``copy_plane`` reads offsets 0, 2, 4, 8, 10, 12 = 6 bytes).
    Exercises normal pairing (0, 7), result-before-image + processor exception (2),
    FIFO capacity-2 overflow drops (1, 3), TTL=5 timeouts (4, 5), and lifecycle reset (6).
    """
    buffers = [Buffer(i, bytes(range(16)), 3, 2, 8, 2) for i in range(8)]
    ledger = Ledger(
        processor=lambda frame, payload: (
            (_ for _ in ()).throw(RuntimeError()) if frame == 2 else len(payload)
        )
    )
    ledger.image(buffers[0], 0)
    ledger.result(0, 0, 1)
    ledger.result(2, 2, 1)
    ledger.image(buffers[2], 1)
    for i in [1, 3, 4, 5]:
        ledger.image(buffers[i], 2)
    ledger.expire(8)
    ledger.result(7, 7, 9)
    ledger.image(buffers[7], 9)
    ledger.image(buffers[6], 10)
    ledger.reset()

    assert all(b.close_count == 1 for b in buffers)
    assert not ledger.images and not ledger.results

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "trace": list(ledger.trace),
        "close_counts": [b.close_count for b in buffers],
        "peak_pending_images": ledger.peak_images,
        "mode": "offline owned-byte replay; TTL/arrival clock simulated, no device measurements",
    }
    (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    experiment(parser.parse_args().output)
