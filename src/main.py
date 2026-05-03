"""End-to-end AgenticFed-X pipeline runner.

Stages
------
1. Load + preprocess UNSW-NB15 (data_loader)
2. Federated CNN training with FedAvg (federated_training)
3. (Optional) RL-guided client selection (rl_client_selection)
4. Threat scoring + LOW/MEDIUM/HIGH stratification (threat_scoring)
5. FGSM adversarial sample generation + fine-tuning (adversarial_training)
6. SHAP & permutation explainability under clean vs adversarial (explainability)
7. Reproduce Fig 1-4 (visualizations)

Run from repo root:
    python -m src.main --rl
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from . import (
    adversarial_training,
    config,
    data_loader,
    explainability,
    federated_training,
    rl_client_selection,
    threat_scoring,
    visualizations,
)


def _seed_everything(seed: int = config.RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def run(use_rl: bool = False, generate_adv: bool = False) -> None:
    _seed_everything()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading UNSW-NB15 training set ...")
    X_df, y, _ = data_loader.load_training_set()
    feature_names = list(X_df.columns)
    X_cnn = data_loader.reshape_for_cnn(X_df.values)
    client_data = data_loader.split_clients(X_cnn, y)

    print("[2/7] Federated CNN training ...")
    global_model, history = federated_training.train_federated(
        client_data, X_cnn, y,
    )
    global_model.save(config.GLOBAL_MODEL_PATH)
    print(f"   Saved global model -> {config.GLOBAL_MODEL_PATH}")

    if use_rl:
        print("[3/7] RL-guided client selection ...")
        global_model, rl_history, _ = rl_client_selection.train_federated_rl(
            global_model, client_data, X_cnn, y,
        )
        history = history + rl_history

    print("[4/7] Threat scoring ...")
    threat_df = threat_scoring.compute_threat_scores(X_df)
    threat_df.to_csv(config.RESULTS_DIR / "threat_scores.csv", index=False)
    counts = threat_scoring.threat_distribution(threat_df)
    print(counts.to_string())

    print("[5/7] Loading clean + adversarial test sets ...")
    if generate_adv:
        # Generate adversarial CSV from clean test set if missing.
        df_clean = pd.read_csv(config.TEST_PATH)
        for col in ("id", "attack_cat"):
            if col in df_clean.columns:
                df_clean = df_clean.drop(columns=[col])
        from sklearn.preprocessing import LabelEncoder, MinMaxScaler
        X_test = df_clean.drop(columns=["label"]).copy()
        y_test = df_clean["label"].astype(int).values
        for col in X_test.select_dtypes(include="object").columns:
            X_test[col] = LabelEncoder().fit_transform(X_test[col].astype(str))
        scaler = MinMaxScaler().fit(X_test)
        X_test_scaled = scaler.transform(X_test)
        X_test_cnn = data_loader.reshape_for_cnn(X_test_scaled)
        adv_cnn = adversarial_training.generate_fgsm_dataset(
            global_model, X_test_cnn, y_test
        )
        adv_unscaled = scaler.inverse_transform(adv_cnn.reshape(X_test_scaled.shape))
        df_adv_out = pd.DataFrame(adv_unscaled, columns=X_test.columns)
        df_adv_out["label"] = y_test
        df_adv_out.to_csv(config.ADV_TEST_PATH, index=False)
        print(f"   Wrote {config.ADV_TEST_PATH}")

    X_clean, X_adv, y_clean, y_adv, feat_names = data_loader.load_test_pair()
    X_clean_cnn = data_loader.reshape_for_cnn(X_clean)
    X_adv_cnn = data_loader.reshape_for_cnn(X_adv)

    print("[6/7] Adversarial fine-tuning + robustness eval ...")
    fine_tuned = adversarial_training.adversarial_fine_tune(
        global_model, X_clean_cnn, y_clean, X_adv_cnn, y_adv,
    )
    clean_acc, adv_acc, drop = adversarial_training.evaluate_robustness(
        fine_tuned, X_clean, y_clean, X_adv, y_adv,
    )
    print(f"   Clean acc       = {clean_acc:.4f}")
    print(f"   Adversarial acc = {adv_acc:.4f}")
    print(f"   Drop            = {drop:.4f}")

    print("[7/7] Explainability ...")
    surrogate = explainability.fit_surrogate(X_clean, y_clean)
    perm_df = explainability.permutation_table(
        surrogate, X_clean, y_clean, X_adv, y_adv, feat_names,
    )
    shap_df = explainability.shap_table(surrogate, X_clean, X_adv, feat_names)
    perm_df.to_csv(config.RESULTS_DIR / "block5_permutation_results.csv", index=False)
    shap_df.to_csv(config.RESULTS_DIR / "block5_shap_results.csv", index=False)
    metrics = explainability.evaluation_metrics(perm_df, shap_df)
    for k, v in metrics.items():
        print(f"   {k}: {v}")

    visualizations.plot_global_accuracy(history)
    visualizations.plot_threat_and_robustness(counts, clean_acc, adv_acc)
    visualizations.plot_permutation_top10(perm_df)
    visualizations.plot_shap_top10(shap_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AgenticFed-X pipeline.")
    parser.add_argument("--rl", action="store_true",
                        help="Enable RL-guided client selection.")
    parser.add_argument("--generate-adv", action="store_true",
                        help="Generate the FGSM adversarial test CSV from the clean test set.")
    args = parser.parse_args()
    run(use_rl=args.rl, generate_adv=args.generate_adv)


if __name__ == "__main__":
    main()
