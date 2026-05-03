"""Weighted threat-scoring layer (paper Sec. III-D, Eq. 4).

Aggregates a small set of behavioural / flow-level UNSW-NB15 features
into a scalar score and stratifies traffic into LOW / MEDIUM / HIGH
categories.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import RobustScaler

from . import config


def classify_threat(score: float) -> str:
    if score >= config.THREAT_HIGH_THRESHOLD:
        return "HIGH"
    if score >= config.THREAT_LOW_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def compute_threat_scores(features_df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame containing scaled threat features, score, and level."""
    missing = [f for f in config.THREAT_FEATURES if f not in features_df.columns]
    if missing:
        raise KeyError(f"Missing threat-relevant columns: {missing}")

    scaler = RobustScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(features_df[config.THREAT_FEATURES]),
        columns=config.THREAT_FEATURES,
        index=features_df.index,
    )
    scaled["threat_score"] = sum(
        scaled[f] * config.THREAT_WEIGHTS[f] for f in config.THREAT_FEATURES
    )
    scaled["threat_level"] = scaled["threat_score"].apply(classify_threat)
    return scaled


def threat_distribution(threat_df: pd.DataFrame) -> pd.Series:
    return threat_df["threat_level"].value_counts().reindex(
        ["LOW", "MEDIUM", "HIGH"]
    ).fillna(0).astype(int)
