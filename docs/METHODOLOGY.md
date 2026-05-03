# Methodology

This document mirrors Section III of the paper and links every formula to the concrete code path in `src/`.

## 1. Federated Learning & Local Model Training (Sec. III-B)

Each client trains a Convolutional Neural Network on its share of UNSW-NB15. Raw data never leaves the client; only weights are transmitted. The server aggregates weights using sample-weighted Federated Averaging:

$$
w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n} \, w_t^{(k)} \quad\quad (1)
$$

Implementation:
- `src/federated_training.build_cnn` — two Conv1D blocks (128, 64 filters), BatchNorm, MaxPool, Dropout(0.3), Dense(128, ReLU), Dense(1, sigmoid).
- `src/federated_training.fedavg` — supports both unweighted mean (notebook-faithful) and sample-weighted aggregation (Eq. 1).
- Optimiser: Adam (lr = 7e-4); Loss: binary cross-entropy; Rounds = 5; Local epochs = 3; Batch = 256.

## 2. RL-Guided Client Selection (Sec. III-C)

A tabular Q-learning agent gates each client per round:

- **State** $s_t = (\Delta\text{acc},\, \text{loss}_t,\, \text{wait\_streak}_t)$ binned to discrete categories.
- **Action set** $A = \{\text{WAIT}, \text{TRAIN}, \text{ESCALATE}\}$.
- **Policy** ε-greedy:

$$
a_t = \begin{cases} \mathrm{random}(A) & \text{w.p. } \epsilon\\ \arg\max_a Q(s_t, a) & \text{otherwise} \end{cases} \quad (2)
$$

- **Reward heuristics** (paper Sec. III-C):
  - `+60` TRAIN with Δacc > 0.01 and loss < 0.2
  - `+40` TRAIN with Δacc > 0.01
  - `+25` TRAIN with FLAT trend
  - `−10` TRAIN with LOSS trend
  - `+20` ESCALATE on poor-performing clients
  - `−2w` for repeated WAIT (where `w` = wait streak)
- **Update rule** (Eq. 3):

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \big[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \big]
$$

Implementation: `src/rl_client_selection.ClientAgent`, `train_federated_rl`.

## 3. Threat Scoring (Sec. III-D)

Eight UNSW-NB15 features carry strong behavioural signal. They are RobustScaled, then aggregated with manually tuned weights:

$$
\theta = \sum_{i=1}^{k} w_i \cdot x_i \quad\quad (4)
$$

| Feature | Weight |
| --- | ---: |
| `sbytes` | 0.20 |
| `dbytes` | 0.20 |
| `ct_state_ttl` | 0.10 |
| `ct_srv_src` | 0.10 |
| `ct_dst_ltm` | 0.10 |
| `is_sm_ips_ports` | 0.10 |
| `ct_ftp_cmd` | 0.10 |
| `ct_flw_http_mthd` | 0.05 |

Thresholds: `LOW < 0.35 ≤ MEDIUM < 0.6 ≤ HIGH`.

Implementation: `src/threat_scoring.compute_threat_scores`, `classify_threat`, `threat_distribution`. Constants live in `src/config.THREAT_FEATURES`, `THREAT_WEIGHTS`, `THREAT_LOW_THRESHOLD`, `THREAT_HIGH_THRESHOLD`.

## 4. FGSM Adversarial Training (Sec. III-E)

Single-step Fast Gradient Sign Method generates worst-case perturbations:

$$
x_{adv} = x + \epsilon \cdot \mathrm{sign}\big( \nabla_x \mathcal{L}(f(x), y) \big) \quad\quad (5)
$$

with $\epsilon = 0.01$, output clipped to `[0, 1]`. Adversarial samples are concatenated with the clean training set; the global CNN is fine-tuned for 3 epochs at lr = 3e-4, batch size 512.

Implementation:
- `src/adversarial_training.fgsm_batch` — single-batch FGSM.
- `src/adversarial_training.generate_fgsm_dataset` — mini-batch generation across the full test set.
- `src/adversarial_training.adversarial_fine_tune` — joint fine-tuning.
- `src/adversarial_training.evaluate_robustness` — clean/adversarial accuracy + drop.

## 5. Explainability — SHAP & Permutation Importance (Sec. III-F)

A surrogate logistic-regression model is fit on the same scaled clean test data. Two complementary attribution methods are computed on clean and adversarial splits:

- **SHAP additive explanation (Eq. 6)**

$$
f(x) = \phi_0 + \sum_{i=1}^{k} \phi_i(x)
$$

- **Permutation importance (Eq. 7)** — degradation of accuracy after independently shuffling each feature.

Stability diagnostics:
- **Top-k attribution overlap** $O_k = | \text{Top}_k^{clean} \cap \text{Top}_k^{adv} |$
- **Mean absolute attribution shift** $\Delta_{mean} = \frac{1}{k} \sum_{i} |I_i^{clean} - I_i^{adv}|$
- **Spearman rank correlation** between clean and adversarial attribution rankings.

Implementation: `src/explainability.fit_surrogate`, `permutation_table`, `shap_table`, `evaluation_metrics`.
