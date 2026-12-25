"""
Checks that load_index() and save_index() release the GIL, so that other
Python threads keep running during the call.

A recorder thread appends time.monotonic() to a list in a loop while the main
thread runs load_index() or save_index(). If the call holds the GIL, the
recorder cannot run, and the largest gap between two consecutive timestamps is
close to the duration of the call. If the GIL is released, the recorder keeps
running and the largest gap is a small part of the duration.
"""
import os
import tempfile
import threading
import time
import unittest

import numpy as np

import hnswlib


class GILReleaseTestCase(unittest.TestCase):
    """load_index() and save_index() must release the GIL."""

    # The index has to be large enough for load_index() and save_index() to take
    # much longer than normal thread switching, otherwise the gap means nothing.
    # The file is about 300 MB.
    NUM_ELEMENTS = 500_000
    DIM = 128

    # Largest gap / call duration. It is close to 1 if the GIL is held and close
    # to 0 if it is released, 0.5 leaves a margin for scheduling noise on both sides.
    MAX_GAP_RATIO = 0.5

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        data = np.float32(rng.random((cls.NUM_ELEMENTS, cls.DIM)))

        index = hnswlib.Index(space="l2", dim=cls.DIM)
        index.init_index(max_elements=cls.NUM_ELEMENTS, ef_construction=40, M=8)
        index.set_num_threads(8)
        index.add_items(data)

        fd, cls.index_path = tempfile.mkstemp(suffix=".bin")
        os.close(fd)
        index.save_index(cls.index_path)
        cls.built_index = index  # reused by the save_index() test

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.index_path):
            os.remove(cls.index_path)

    def _max_recorder_gap(self, blocking_fn, *, min_call_seconds, warmup=0.05, cooldown=0.15):
        """Runs blocking_fn() on the main thread while a recorder thread
        appends timestamps.

        Returns (max_gap_seconds, call_duration_seconds).
        """
        stop_flag = threading.Event()
        timestamps = []

        def _recorder():
            while not stop_flag.is_set():
                for _ in range(200):
                    pass
                timestamps.append(time.monotonic())

        thread = threading.Thread(target=_recorder)
        thread.start()
        time.sleep(warmup)  # let the recorder start before the timed call

        call_start = time.monotonic()
        blocking_fn()
        call_duration = time.monotonic() - call_start

        time.sleep(cooldown)  # record some timestamps after the call too
        stop_flag.set()
        thread.join(timeout=60)
        self.assertFalse(thread.is_alive(), "recorder thread never stopped")

        self.assertGreaterEqual(
            call_duration,
            min_call_seconds,
            "native call completed too fast to meaningfully exercise the "
            "GIL-release behavior under test -- increase NUM_ELEMENTS",
        )

        ordered = sorted(timestamps)
        self.assertGreaterEqual(
            len(ordered), 2, "recorder thread produced too few samples to measure a gap"
        )
        gaps = [b - a for a, b in zip(ordered, ordered[1:])]
        return max(gaps), call_duration

    def test_load_index_releases_gil_during_native_call(self):
        """The recorder thread must keep running during load_index()."""

        def _do_load():
            fresh_index = hnswlib.Index(space="l2", dim=self.DIM)
            fresh_index.load_index(self.index_path, max_elements=self.NUM_ELEMENTS)

        max_gap, call_duration = self._max_recorder_gap(
            _do_load, min_call_seconds=0.2
        )

        gap_ratio = max_gap / call_duration
        self.assertLess(
            gap_ratio,
            self.MAX_GAP_RATIO,
            f"recorder thread was silent for {gap_ratio:.1%} of load_index()'s "
            f"{call_duration:.3f}s duration (max_gap={max_gap:.3f}s) -- the GIL "
            "was likely held for the whole native call",
        )

    def test_save_index_releases_gil_during_native_call(self):
        """The recorder thread must keep running during save_index()."""
        save_path = tempfile.mktemp(suffix=".bin")
        try:

            def _do_save():
                self.built_index.save_index(save_path)

            max_gap, call_duration = self._max_recorder_gap(
                _do_save, min_call_seconds=0.05
            )

            gap_ratio = max_gap / call_duration
            self.assertLess(
                gap_ratio,
                self.MAX_GAP_RATIO,
                f"recorder thread was silent for {gap_ratio:.1%} of "
                f"save_index()'s {call_duration:.3f}s duration "
                f"(max_gap={max_gap:.3f}s) -- the GIL was likely held for "
                "the whole native call",
            )
        finally:
            if os.path.exists(save_path):
                os.remove(save_path)


if __name__ == "__main__":
    unittest.main()
