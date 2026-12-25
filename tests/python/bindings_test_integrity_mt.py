"""
Checks that check_integrity() and repair_orphans() can be called while other
threads run add_items() on the same index.

Each scenario runs in a child process, because the failures to detect are a
crash or a deadlock of the whole process.
"""
import multiprocessing
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import hnswlib


DIM = 16
NUM_THREADS = 4
BATCHES_PER_THREAD = 40
BATCH_SIZE = 50
NUM_ELEMENTS = NUM_THREADS * BATCHES_PER_THREAD * BATCH_SIZE


def check(index):
    """Calls check_integrity() and checks that the result is consistent."""
    count_before = index.get_current_count()
    result = index.check_integrity()
    count_after = index.get_current_count()

    count = result["element_count"]
    assert count_before <= count <= count_after, (count_before, count, count_after)
    # the scan never sees a part of an add_items() call
    assert count % BATCH_SIZE == 0, count
    # orphans are possible in a valid graph, all other errors are not
    errors = [e for e in result["errors"] if "orphan" not in e]
    assert not errors, errors[:5]
    return result


def repair(index):
    """Calls repair_orphans() and checks that the graph is still consistent."""
    result = index.repair_orphans()
    assert result["orphans_after"] <= result["orphans_before"], result
    check(index)


def run_during_add_items(operation):
    data = np.float32(np.random.default_rng(1).random((NUM_ELEMENTS, DIM)))
    labels = np.arange(NUM_ELEMENTS)
    index = hnswlib.Index(space="l2", dim=DIM)
    index.init_index(max_elements=NUM_ELEMENTS, ef_construction=50, M=8)

    def add(thread_id):
        # half of the threads also insert from several native threads
        num_threads = 1 + thread_id % 2
        for batch in range(thread_id, NUM_THREADS * BATCHES_PER_THREAD, NUM_THREADS):
            rows = slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)
            index.add_items(data[rows], labels[rows], num_threads=num_threads)

    calls = 0
    with ThreadPoolExecutor(NUM_THREADS) as executor:
        futures = [executor.submit(add, i) for i in range(NUM_THREADS)]
        while not all(f.done() for f in futures):
            operation(index)
            calls += 1
        for f in futures:
            f.result()
    assert calls > 1, "the operation did not run at the same time as add_items()"

    # the graph is complete and usable after the inserts
    assert check(index)["element_count"] == NUM_ELEMENTS
    repaired = index.repair_orphans()
    assert repaired["valid"], repaired
    checked = check(index)
    assert checked["valid"], checked["errors"][:5]
    np.testing.assert_array_equal(index.get_items(labels), data)


class IntegrityMultiThreadTestCase(unittest.TestCase):
    TIMEOUT_SECONDS = 60

    def run_in_child_process(self, operation):
        process = multiprocessing.get_context("spawn").Process(
            target=run_during_add_items, args=(operation,))
        process.start()
        process.join(self.TIMEOUT_SECONDS)
        if process.is_alive():
            process.kill()
            process.join()
            self.fail("deadlock: the child process did not finish")
        self.assertEqual(process.exitcode, 0, "the child process failed or crashed")

    def test_check_integrity_during_add_items(self):
        self.run_in_child_process(check)

    def test_repair_orphans_during_add_items(self):
        self.run_in_child_process(repair)


if __name__ == "__main__":
    unittest.main()
