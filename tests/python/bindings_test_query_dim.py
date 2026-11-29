import unittest

import numpy as np

import hnswlib


class QueryDimensionTestCase(unittest.TestCase):
    def _check(self, index_cls):
        dim = 4
        index = index_cls(space='l2', dim=dim)
        index.init_index(max_elements=10)
        index.add_items(np.float32(np.random.random((3, dim))))

        # A query with the right dimensionality still works.
        labels, _ = index.knn_query(np.float32(np.random.random((1, dim))), k=1)
        self.assertEqual(labels.shape, (1, 1))

        # Queries that are too short or too long must raise instead of
        # reading outside the query buffer.
        for bad_dim in (dim - 1, dim + 1):
            with self.assertRaises(RuntimeError):
                index.knn_query(np.float32(np.random.random((1, bad_dim))), k=1)
            with self.assertRaises(RuntimeError):
                index.knn_query(np.float32(np.random.random(bad_dim)), k=1)

    def testIndexQueryDimension(self):
        self._check(hnswlib.Index)

    def testBFIndexQueryDimension(self):
        self._check(hnswlib.BFIndex)


if __name__ == "__main__":
    unittest.main()
