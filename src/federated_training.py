"""Federated CNN training with FedAvg aggregation (paper Sec. III-B, Eq. 1)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.models import Sequential, clone_model
from tensorflow.keras.optimizers import Adam

from . import config


def build_cnn(num_features: int) -> tf.keras.Model:
    """CNN architecture from paper Sec. III-B."""
    model = Sequential([
        Input(shape=(num_features, 1)),
        Conv1D(128, 3, activation="relu"),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.3),
        Conv1D(64, 3, activation="relu"),
        MaxPooling1D(2),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=config.LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fedavg(client_weights: List[List[np.ndarray]],
           sample_counts: List[int] | None = None) -> List[np.ndarray]:
    """Sample-weighted FedAvg (Eq. 1).

    If ``sample_counts`` is None, falls back to a simple unweighted mean,
    matching the notebook implementation used to produce the paper figures.
    """
    if sample_counts is None:
        return [np.mean(w, axis=0) for w in zip(*client_weights)]
    total = float(sum(sample_counts))
    weighted = []
    for layer_idx in range(len(client_weights[0])):
        layer_stack = np.stack([cw[layer_idx] for cw in client_weights], axis=0)
        weights = np.array(sample_counts, dtype=np.float32) / total
        broadcast_shape = (len(weights),) + (1,) * (layer_stack.ndim - 1)
        weighted.append(np.sum(layer_stack * weights.reshape(broadcast_shape), axis=0))
    return weighted


def train_federated(
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    rounds: int = config.ROUNDS,
    epochs: int = config.LOCAL_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    verbose: int = 0,
):
    """Run federated training with uniform participation (baseline)."""
    num_features = client_data[0][0].shape[1]
    global_model = build_cnn(num_features)
    accuracy_history = []

    for rnd in range(1, rounds + 1):
        client_weights = []
        sample_counts = []
        for cid, (X_local, y_local) in enumerate(client_data):
            local_model = clone_model(global_model)
            local_model.set_weights(global_model.get_weights())
            local_model.compile(
                optimizer=Adam(config.LEARNING_RATE),
                loss="binary_crossentropy",
                metrics=["accuracy"],
            )
            local_model.fit(
                X_local, y_local,
                epochs=epochs, batch_size=batch_size, verbose=verbose,
            )
            client_weights.append(local_model.get_weights())
            sample_counts.append(len(y_local))
            print(f"  Client {cid} trained ({len(y_local)} samples)")

        global_model.set_weights(fedavg(client_weights))
        acc = global_model.evaluate(X_eval, y_eval, verbose=0)[1]
        accuracy_history.append(acc)
        print(f"Round {rnd}: global accuracy = {acc:.4f}")

    return global_model, accuracy_history
