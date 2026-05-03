# AgenticFed-X — Architecture

AgenticFed-X is a five-layer modular pipeline. Each layer is a standalone module under `src/` so it can be replaced, ablated, or reused on a different dataset.

```
                     ┌─────────────────────────────────────────────────┐
                     │  UNSW-NB15 (training & testing CSVs, 49 feat.)  │
                     └─────────────────────────────────────────────────┘
                                              │
                                              ▼
   ┌───────────────────────── data_loader.py ─────────────────────────┐
   │  drop {id, attack_cat}  →  LabelEncode  →  MinMaxScale  →        │
   │  split across NUM_CLIENTS partitions                             │
   └──────────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
                ┌────────────── federated_training.py ──────────────┐
                │  Conv1D(128) → BN → MaxPool → Dropout(0.3)        │
                │  Conv1D(64)  → MaxPool → Flatten                  │
                │  Dense(128, relu) → Dropout(0.3) → Dense(1, sig)  │
                │  Adam(lr=7e-4)  ·  bce  ·  ROUNDS × LOCAL_EPOCHS  │
                │  FedAvg  (Eq. 1)                                  │
                └───────────────────────────────────────────────────┘
                                              │
                          ┌───────────────────┴───────────────────┐
                          │                                       │
                          ▼ optional                              ▼
   ┌──────────────── rl_client_selection.py ────────────┐   ┌────────────────────────────┐
   │  state = (Δacc trend, loss level, wait_streak)     │   │   global model checkpoint   │
   │  action ∈ {WAIT, TRAIN, ESCALATE}  (ε-greedy)      │   │   (federated_global_model)  │
   │  reward heuristics (Sec. III-C)                    │   └────────────────────────────┘
   │  Q ← Q + α(r + γ max_a Q′ − Q)        (Eq. 2 & 3)  │              │
   └────────────────────────────────────────────────────┘              ▼
                                                          ┌────────── threat_scoring.py ──────────┐
                                                          │  RobustScaler on 8 threat features    │
                                                          │  θ = Σ wᵢ · xᵢ          (Eq. 4)        │
                                                          │  LOW (<0.35) · MEDIUM · HIGH (≥0.6)   │
                                                          └───────────────────────────────────────┘
                                                                                │
                                                                                ▼
                                                  ┌──────── adversarial_training.py ───────┐
                                                  │  x_adv = x + ε · sign(∇ₓL)  (Eq. 5)     │
                                                  │  fine-tune on (clean ∪ FGSM)            │
                                                  │  evaluate clean acc, adv acc, drop      │
                                                  └─────────────────────────────────────────┘
                                                                                │
                                                                                ▼
                                                       ┌─── explainability.py ───┐
                                                       │  surrogate logistic reg. │
                                                       │  SHAP additive  (Eq. 6)  │
                                                       │  Permutation    (Eq. 7)  │
                                                       │  top-k overlap, Spearman │
                                                       └──────────────────────────┘
                                                                                │
                                                                                ▼
                                                          ┌─── visualizations.py ──┐
                                                          │  Fig 1-4 reproduction   │
                                                          └─────────────────────────┘
```

## Component contracts

| Module | Inputs | Outputs |
| --- | --- | --- |
| `data_loader` | UNSW-NB15 CSV paths | scaled feature matrix, labels, fitted scaler, client partitions |
| `federated_training` | client partitions, eval set | trained global CNN, accuracy history |
| `rl_client_selection` | global model, client partitions | RL-trained model, accuracy history, agents |
| `threat_scoring` | DataFrame with 8 threat features | DataFrame with score + LOW/MEDIUM/HIGH label |
| `adversarial_training` | global model, clean/adv tensors | fine-tuned model, FGSM dataset, robustness tuple |
| `explainability` | surrogate model, X_clean / X_adv, feature names | permutation + SHAP DataFrames, metrics dict |
| `visualizations` | history, threat counts, perm/shap dfs | PNG figures in `results/figures/` |

## Threat model assumptions

1. **Honest-but-curious server** — clients never share raw features; only model weights are transmitted.
2. **White-box adversary at evaluation time** — FGSM uses gradients of the global model with ε = 0.01 to simulate a strong evasion attempt.
3. **Heterogeneous clients** — sample counts may differ; FedAvg in `federated_training.fedavg` supports sample-weighted aggregation.
4. **Surrogate-based explainability** — paper-faithful logistic-regression surrogate is used so SHAP/permutation are tractable; hooks exist to swap in a deep explainer (e.g., `shap.DeepExplainer`) for future work.
