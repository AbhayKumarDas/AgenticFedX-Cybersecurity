"""SHAP & permutation importance under clean vs adversarial inputs.

Implements paper Sec. III-F:
    - SHAP additive explanation (Eq. 6)
    - Permutation importance degradation (Eq. 7)
    - Top-k overlap, mean absolute attribution shift,
      Spearman rank correlation
A surrogate logistic-regression model is used so attributions are tractable
and faithful to the published methodology.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression


def fit_surrogate(X_clean: np.ndarray, y_clean: np.ndarray, max_iter: int = 200):
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_clean, y_clean)
    return model


def permutation_table(
    model,
    X_clean: np.ndarray,
    y_clean: np.ndarray,
    X_adv: np.ndarray,
    y_adv: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    perm_clean = permutation_importance(
        model, X_clean, y_clean, scoring="accuracy",
        n_repeats=n_repeats, random_state=random_state,
    )
    perm_adv = permutation_importance(
        model, X_adv, y_adv, scoring="accuracy",
        n_repeats=n_repeats, random_state=random_state,
    )
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance_Clean": perm_clean.importances_mean,
        "Importance_Adv": perm_adv.importances_mean,
    })
    df["Delta"] = df["Importance_Clean"] - df["Importance_Adv"]
    return df.sort_values("Importance_Clean", ascending=False).reset_index(drop=True)


def shap_table(
    model,
    X_clean: np.ndarray,
    X_adv: np.ndarray,
    feature_names: List[str],
) -> pd.DataFrame:
    explainer = shap.Explainer(model, X_clean)
    sv_clean = explainer(X_clean)
    sv_adv = explainer(X_adv)
    df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Clean": np.abs(sv_clean.values).mean(axis=0),
        "SHAP_Adv": np.abs(sv_adv.values).mean(axis=0),
    })
    df["SHAP_Delta"] = df["SHAP_Clean"] - df["SHAP_Adv"]
    return df.sort_values("SHAP_Clean", ascending=False).reset_index(drop=True)


def evaluation_metrics(
    perm_df: pd.DataFrame, shap_df: pd.DataFrame, k: int = 10
) -> Dict[str, float]:
    perm_top_clean = set(perm_df.nlargest(k, "Importance_Clean")["Feature"])
    perm_top_adv = set(perm_df.nlargest(k, "Importance_Adv")["Feature"])
    shap_top_clean = set(shap_df.nlargest(k, "SHAP_Clean")["Feature"])
    shap_top_adv = set(shap_df.nlargest(k, "SHAP_Adv")["Feature"])

    perm_rho, _ = spearmanr(perm_df["Importance_Clean"], perm_df["Importance_Adv"])
    shap_rho, _ = spearmanr(shap_df["SHAP_Clean"], shap_df["SHAP_Adv"])

    return {
        "perm_top_k_overlap": len(perm_top_clean & perm_top_adv),
        "shap_top_k_overlap": len(shap_top_clean & shap_top_adv),
        "perm_mean_abs_shift": float(perm_df["Delta"].abs().mean()),
        "shap_mean_abs_shift": float(shap_df["SHAP_Delta"].abs().mean()),
        "perm_spearman": float(perm_rho),
        "shap_spearman": float(shap_rho),
    }
