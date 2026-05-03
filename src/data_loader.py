"""UNSW-NB15 loading, encoding, scaling, and client partitioning."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from . import config


def _drop_meta(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in ("id", "attack_cat") if c in df.columns])


def load_training_set() -> Tuple[pd.DataFrame, np.ndarray, MinMaxScaler]:
    df = pd.read_csv(config.TRAIN_PATH)
    df = _drop_meta(df)
    y = df["label"].astype(int).to_numpy()
    X = df.drop(columns=["label"]).copy()

    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    scaler = MinMaxScaler().fit(X)
    X_scaled = scaler.transform(X)
    return pd.DataFrame(X_scaled, columns=X.columns), y, scaler


def load_test_pair():
    """Return clean and adversarial test data with shared encoders/scaler."""
    df_clean = _drop_meta(pd.read_csv(config.TEST_PATH))
    df_adv = _drop_meta(pd.read_csv(config.ADV_TEST_PATH))

    y_clean = df_clean["label"].astype(int).to_numpy()
    y_adv = df_adv["label"].astype(int).to_numpy()
    X_clean = df_clean.drop(columns=["label"]).copy()
    X_adv = df_adv.drop(columns=["label"]).copy()

    for col in X_clean.select_dtypes(include="object").columns:
        encoder = LabelEncoder().fit(
            pd.concat([X_clean[col], X_adv[col]], axis=0).astype(str)
        )
        X_clean[col] = encoder.transform(X_clean[col].astype(str))
        X_adv[col] = encoder.transform(X_adv[col].astype(str))

    scaler = MinMaxScaler().fit(X_clean)
    X_clean_scaled = scaler.transform(X_clean)
    X_adv_scaled = scaler.transform(X_adv)
    feature_names = list(X_clean.columns)
    return (
        X_clean_scaled,
        X_adv_scaled,
        y_clean,
        y_adv,
        feature_names,
    )


def reshape_for_cnn(X: np.ndarray) -> np.ndarray:
    """CNN expects shape (samples, features, 1)."""
    return X[..., np.newaxis]


def split_clients(
    X: np.ndarray, y: np.ndarray, num_clients: int = config.NUM_CLIENTS
) -> List[Tuple[np.ndarray, np.ndarray]]:
    X_split = np.array_split(X, num_clients)
    y_split = np.array_split(y, num_clients)
    return list(zip(X_split, y_split))
