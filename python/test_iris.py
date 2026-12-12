import unittest

import numpy as np

from iris import confusion_matrix, load_iris, split_and_scale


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

    def test_bad_rows_are_not_silently_discarded(self):
        features = np.ones((7, 4))
        labels = np.arange(7) % 3
        for bad in (np.append(labels[:-1], 3), np.append(labels[:-1], 1.5),
                    labels.reshape(-1, 1), labels[:-1]):
            with self.assertRaises(ValueError):
                split_and_scale(features, bad)
        features[1, 0] = np.nan
        with self.assertRaises(ValueError):
            split_and_scale(features, labels)

    def test_float32_variance_does_not_overflow(self):
        labels = np.arange(30) % 3
        measurements = np.arange(120, dtype=np.float32).reshape(-1, 4)
        for factor in (1e-30, 1e30):
            (train, train_labels), (test, test_labels) = split_and_scale(measurements * factor, labels)
            self.assertEqual(len(train_labels) + len(test_labels), len(labels))
            self.assertTrue(np.isfinite(test).all())
            np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-6)
            np.testing.assert_allclose(train.std(axis=0), 1, atol=1e-6)

    def test_held_out_values_never_change_scaling(self):
        labels = np.arange(12) % 3
        values = np.column_stack((np.arange(12), np.full((12, 3), 2.0)))
        (before, _), _ = split_and_scale(values, labels)
        rng = np.random.default_rng(42)
        held_out = [rng.permutation(np.flatnonzero(labels == i))[0] for i in range(3)]
        values[held_out] = [1e30, 3, 1, 2]
        (after, _), (test, _) = split_and_scale(values, labels)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(test[:, 1:], [[1, -1, 0]] * 3)

    def test_confusion_matrix_counts_repeats_and_rejects_bad_predictions(self):
        probs = np.eye(3)[[1, 1, 0, 2, 1]]
        counts = confusion_matrix([0, 0, 1, 2, 1], probs)
        np.testing.assert_array_equal(counts, [[0, 2, 0], [1, 1, 0], [0, 0, 1]])
        for malformed in ([[0, 0]], [[0, 0, 0]], [[1, np.nan, 0]], [[-1, 1, 1]]):
            with self.assertRaises(ValueError):
                confusion_matrix([1], malformed)


if __name__ == "__main__":
    unittest.main()
