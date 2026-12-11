import unittest

import hnswlib
import numpy as np


class InnerProductOverflowTest(unittest.TestCase):
    def test_finite_input_overflow(self):
        for dim in (1, 4, 6, 8, 16, 17, 33):
            with self.subTest(dim=dim):
                rng = np.random.default_rng(701)
                data = (rng.standard_normal((10, dim)) * 1e20).astype(np.float32)
                query = (rng.standard_normal((1, dim)) * 1e20).astype(np.float32)
                limit = np.finfo(np.float32).max
                for cls in (hnswlib.Index, hnswlib.BFIndex):
                    index = cls(space='ip', dim=dim)
                    index.init_index(max_elements=len(data))
                    index.add_items(data)
                    labels, distances = index.knn_query(query, k=len(data))
                    self.assertTrue(np.isfinite(distances).all())
                    oracle = np.clip(1.0 - query.astype(np.float64) @ data.astype(np.float64).T,
                                     -limit, limit).astype(np.float32)
                    np.testing.assert_array_equal(distances[0], oracle[0, labels[0]])
                    # Saturation produces ties; exact float64 ranking is not representable.
                    self.assertEqual(set(labels[0]), set(range(len(data))))

    def test_overflow_cancellation(self):
        for dim in (4, 6, 16, 17, 33):
            with self.subTest(dim=dim):
                a = np.zeros((1, dim), dtype=np.float32)
                b = np.zeros((1, dim), dtype=np.float32)
                a[0, :2] = 1e20
                b[0, :2] = (1e20, -1e20)
                index = hnswlib.BFIndex(space='ip', dim=dim)
                index.init_index(max_elements=1)
                index.add_items(a)
                _, distance = index.knn_query(b, k=1)
                self.assertEqual(distance[0, 0], 1.0)

    def test_ordinary_inner_product(self):
        data = np.array([[1., 2., 3., 4.], [-1., 0., 2., 1.]], dtype=np.float32)
        index = hnswlib.BFIndex(space='ip', dim=4)
        index.init_index(max_elements=2)
        index.add_items(data)
        labels, distances = index.knn_query(data[:1], k=2)
        np.testing.assert_array_equal(distances[0], (1 - data @ data[0])[labels[0]])
