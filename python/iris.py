"""Train a small Keras classifier on the bundled Iris data."""

import argparse
from pathlib import Path

import numpy as np


DATASET = Path(__file__).resolve().parents[1] / "dataset"


def load_iris(folder=DATASET):
    features = np.loadtxt(Path(folder) / "iris-attr.data", delimiter=",", dtype=np.float32)
    labels = np.loadtxt(Path(folder) / "iris-labels.data")
    return validate_samples(features, labels)


def validate_samples(features, labels):
    """Keep the data reader and the programmatic split on the same contract."""
    features, labels = np.asarray(features), np.asarray(labels)
    if features.ndim != 2 or features.shape[1] != 4 or labels.shape != (len(features),):
        raise ValueError("Expected four features and one label per flower")
    if (features.dtype.kind not in "iuf" or labels.dtype.kind not in "iuf"
            or not np.isfinite(features).all() or not np.isin(labels, [0, 1, 2]).all()):
        raise ValueError("Expected finite features and class labels 0, 1 or 2")
    return features, labels.astype(np.int64, copy=False)


def split_and_scale(features, labels, seed=42):
    """Hold out 20% of each species. Fit normalization on training data only."""
    features, labels = validate_samples(features, labels)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for species in range(3):
        indices = rng.permutation(np.flatnonzero(labels == species))
        if len(indices) < 2:
            raise ValueError("Need at least two examples per species")
        count = max(1, len(indices) // 5)
        test.extend(indices[:count])
        train.extend(indices[count:])
    rng.shuffle(train)
    # Divide by a training-only scale before taking the variance. Squaring
    # large float32 measurements directly can turn the standard deviation into
    # infinity and collapse a useful feature to zeros.
    values = features.astype(np.float64, copy=False)
    reference = np.max(np.abs(values[train]), axis=0)
    reference[reference == 0] = 1
    try:
        with np.errstate(over="raise", invalid="raise"):
            relative = values / reference
            mean = relative[train].mean(axis=0)
            std = relative[train].std(axis=0)
            scaled = (relative - mean) / np.where(std == 0, 1, std)
            # A feature constant during training is centered with unit scale.
            scaled[:, std == 0] = values[:, std == 0] - values[train[0], std == 0]
            if features.dtype == np.float32:
                scaled = scaled.astype(np.float32)
    except FloatingPointError as error:
        raise ValueError("Feature range is too large to standardize") from error
    return (scaled[train], labels[train]), (scaled[test], labels[test])


def confusion_matrix(labels, probabilities):
    """Count held-out predictions, with true classes as rows."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if (labels.ndim != 1 or not np.isin(labels, [0, 1, 2]).all()
            or probabilities.shape != (len(labels), 3)
            or not np.isfinite(probabilities).all()
            or not np.all((0 <= probabilities) & (probabilities <= 1))
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Expected one three-class probability vector per test sample")
    predicted = probabilities.argmax(axis=1)
    matrix = np.zeros((3, 3), dtype=np.int64)
    np.add.at(matrix, (labels.astype(np.int64), predicted), 1)
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DATASET)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive epochs and an unsigned 32-bit seed")
    try:
        (x_train, y_train), (x_test, y_test) = split_and_scale(*load_iris(args.data_dir), seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import keras

    keras.utils.set_random_seed(args.seed)
    model = keras.Sequential([
        keras.Input(shape=(x_train.shape[1],)),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(x_train, y_train, epochs=args.epochs, batch_size=16, verbose=0)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    counts = confusion_matrix(y_test, model.predict(x_test, verbose=0))
    print(f"Held-out samples: {len(y_test)} | Loss: {loss:.4f} | Accuracy: {accuracy:.1%}")
    print("Confusion matrix (rows = true class, columns = predicted class, order 0, 1, 2)")
    print(counts)


if __name__ == "__main__":
    main()
