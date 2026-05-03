"""FGSM adversarial example generation and adversarial fine-tuning.

Implements paper Sec. III-E (Eq. 5) — single-step FGSM perturbation on
the federated CNN, followed by joint clean+adversarial fine-tuning.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tensorflow.keras.losses import binary_crossentropy
from tensorflow.keras.models import clone_model
from tensorflow.keras.optimizers import Adam

from . import config


def fgsm_batch(
    model: tf.keras.Model,
    x_batch: tf.Tensor,
    y_batch: tf.Tensor,
    epsilon: float = config.FGSM_EPSILON,
) -> tf.Tensor:
    with tf.GradientTape() as tape:
        tape.watch(x_batch)
        preds = model(x_batch)
        loss = binary_crossentropy(y_batch, preds)
    grad = tape.gradient(loss, x_batch)
    return tf.clip_by_value(x_batch + epsilon * tf.sign(grad), 0.0, 1.0)


def generate_fgsm_dataset(
    model: tf.keras.Model,
    X_cnn: np.ndarray,
    y: np.ndarray,
    epsilon: float = config.FGSM_EPSILON,
    batch_size: int = config.FGSM_BATCH_SIZE,
) -> np.ndarray:
    """Generate FGSM perturbations in mini-batches for memory efficiency."""
    n = len(X_cnn)
    out = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = tf.convert_to_tensor(X_cnn[start:end])
        y_b = tf.convert_to_tensor(
            y[start:end].reshape(-1, 1), dtype=tf.float32
        )
        out.append(fgsm_batch(model, x, y_b, epsilon).numpy())
    return np.vstack(out)


def adversarial_fine_tune(
    global_model: tf.keras.Model,
    X_clean_cnn: np.ndarray,
    y_clean: np.ndarray,
    X_adv_cnn: np.ndarray,
    y_adv: np.ndarray,
    epochs: int = config.ADV_FINE_TUNE_EPOCHS,
    batch_size: int = config.FGSM_BATCH_SIZE,
    lr: float = config.ADV_FINE_TUNE_LR,
) -> tf.keras.Model:
    fine_tuned = clone_model(global_model)
    fine_tuned.set_weights(global_model.get_weights())
    fine_tuned.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    X = np.concatenate([X_clean_cnn, X_adv_cnn])
    y = np.concatenate([y_clean, y_adv])
    fine_tuned.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
    return fine_tuned


def evaluate_robustness(
    model: tf.keras.Model,
    X_clean: np.ndarray,
    y_clean: np.ndarray,
    X_adv: np.ndarray,
    y_adv: np.ndarray,
) -> Tuple[float, float, float]:
    clean_preds = (model.predict(X_clean) > 0.5).astype(int)
    adv_preds = (model.predict(X_adv) > 0.5).astype(int)
    clean_acc = accuracy_score(y_clean, clean_preds)
    adv_acc = accuracy_score(y_adv, adv_preds)
    return clean_acc, adv_acc, clean_acc - adv_acc
