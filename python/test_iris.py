import unittest

import numpy as np

from iris import load_iris, split_and_scale


class IrisTests(unittest.TestCase):
    def test_stratified_reproducible_split(self):
        data = load_iris()
        (train, train_labels), (test, test_labels) = split_and_scale(*data)
        self.assertEqual(train.shape, (120, 4))
        self.assertEqual(test.shape, (30, 4))
        np.testing.assert_array_equal(np.bincount(train_labels), [40, 40, 40])
        np.testing.assert_array_equal(np.bincount(test_labels), [10, 10, 10])
        np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-5)
        np.testing.assert_allclose(train.std(axis=0), 1, atol=1e-5)
        np.testing.assert_array_equal(split_and_scale(*data)[1][0], test)

    def test_zero_variance_features(self):
        features = np.ones((6, 4))
        (train, _), (test, _) = split_and_scale(features, np.arange(6) % 3)
        np.testing.assert_array_equal(train, 0)
        np.testing.assert_array_equal(test, 0)

    def test_missing_classes_are_reported(self):
        with self.assertRaises(ValueError):
            split_and_scale(np.ones((6, 4)), np.zeros(6))


if __name__ == "__main__":
    unittest.main()
