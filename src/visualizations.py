"""Reproduces the four figures used in the paper."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

COLOR_CLEAN = "#77e0cd"
COLOR_ADV = "#43b575"
COLOR_NEUTRAL = "#4b83b3"


def _ensure_figures_dir() -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return config.FIGURES_DIR


def plot_global_accuracy(history: Iterable[float], save: bool = True):
    history = list(history)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(history) + 1), history, marker="o",
             color=COLOR_NEUTRAL, linewidth=2)
    plt.title("Fig 1: Global Accuracy Over Federated Rounds", fontsize=13)
    plt.xlabel("Federated Round")
    plt.ylabel("Global Model Accuracy")
    plt.xticks(range(1, len(history) + 1))
    plt.ylim(0.7, 1.0)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    if save:
        plt.savefig(_ensure_figures_dir() / "fig1_global_accuracy.png", dpi=150)
    plt.show()


def plot_threat_and_robustness(threat_counts: pd.Series,
                               clean_acc: float, adv_acc: float,
                               save: bool = True):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    order = ["LOW", "MEDIUM", "HIGH"]
    colors = [COLOR_CLEAN, COLOR_NEUTRAL, COLOR_ADV]
    counts = threat_counts.reindex(order).fillna(0).astype(int)
    bars = axs[0].bar(order, counts.values, color=colors)
    axs[0].set_title("Threat Level Distribution")
    axs[0].set_ylabel("Sample Count")
    for bar, count in zip(bars, counts.values):
        axs[0].text(bar.get_x() + bar.get_width() / 2, count + 1000,
                    str(int(count)), ha="center", fontsize=10)

    bars = axs[1].bar(["Clean", "Adversarial"], [clean_acc, adv_acc],
                      color=[COLOR_CLEAN, COLOR_ADV])
    axs[1].set_title("Post-Defense Accuracy")
    axs[1].set_ylabel("Accuracy")
    axs[1].set_ylim(0.0, 1.05)
    for bar in bars:
        y = bar.get_height()
        axs[1].text(bar.get_x() + bar.get_width() / 2, y + 0.02,
                    f"{y:.4f}", ha="center", fontsize=10)
    plt.suptitle("Fig 2: Threat Landscape and Model Robustness", fontsize=14)
    plt.tight_layout()
    if save:
        plt.savefig(_ensure_figures_dir() / "fig2_threat_robustness.png", dpi=150)
    plt.show()


def _plot_top10(df: pd.DataFrame, clean_col: str, adv_col: str, title: str,
                ylabel: str, fname: str, save: bool):
    top10 = df.nlargest(10, clean_col)
    x = np.arange(len(top10))
    width = 0.35
    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, top10[clean_col], width, label="Clean", color=COLOR_CLEAN)
    plt.bar(x + width / 2, top10[adv_col], width, label="Adversarial", color=COLOR_ADV)
    plt.xticks(x, top10["Feature"], rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.title(title, fontsize=13)
    plt.legend()
    plt.tight_layout()
    if save:
        plt.savefig(_ensure_figures_dir() / fname, dpi=150)
    plt.show()


def plot_permutation_top10(perm_df: pd.DataFrame, save: bool = True):
    _plot_top10(
        perm_df, "Importance_Clean", "Importance_Adv",
        "Fig 3: Top-10 Feature Importances (Permutation)",
        "Importance Score", "fig3_permutation_top10.png", save,
    )


def plot_shap_top10(shap_df: pd.DataFrame, save: bool = True):
    _plot_top10(
        shap_df, "SHAP_Clean", "SHAP_Adv",
        "Fig 4: SHAP Feature Attribution (Top-10)",
        "SHAP Value (avg)", "fig4_shap_top10.png", save,
    )
