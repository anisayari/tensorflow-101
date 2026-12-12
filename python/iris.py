"""Train a small Keras classifier on the bundled Iris data."""

import argparse
from pathlib import Path

import numpy as np


DATASET = Path(__file__).resolve().parents[1] / "dataset"


def load_iris(folder=DATASET):
    features = np.loadtxt(Path(folder) / "iris-attr.data", delimiter=",", dtype=np.float32)
    labels = np.loadtxt(Path(folder) / "iris-labels.data")
    if features.ndim != 2 or features.shape[1] != 4 or labels.shape != (len(features),):
        raise ValueError("Expected four features and one label per flower")
    if not np.isfinite(features).all() or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Expected finite features and class labels 0, 1 or 2")
    return features, labels.astype(np.int64)


def split_and_scale(features, labels, seed=42):
    """Hold out 20% of each species. Fit normalization on training data only."""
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
    mean = features[train].mean(axis=0)
    std = features[train].std(axis=0)
    scaled = (features - mean) / np.where(std == 0, 1, std)
    return (scaled[train], labels[train]), (scaled[test], labels[test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0:
        parser.error("Use positive epochs and a non-negative seed")

    import keras

    keras.utils.set_random_seed(args.seed)
    (x_train, y_train), (x_test, y_test) = split_and_scale(*load_iris(), seed=args.seed)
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
    print(f"Held-out samples: {len(y_test)} | Loss: {loss:.4f} | Accuracy: {accuracy:.1%}")


if __name__ == "__main__":
    main()
