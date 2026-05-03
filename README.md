<div align="center">

# AgenticFed-X

### A Robust, Explainable and Threat-Aware Federated Machine Learning Framework for Adaptive and Intelligent Cybersecurity Defense

<img src="assets/architecture_diagram.jpeg" alt="AgenticFed-X Architecture" width="820" />

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange.svg)](https://www.tensorflow.org/)
[![Dataset: UNSW-NB15](https://img.shields.io/badge/dataset-UNSW--NB15-lightgrey.svg)](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
[![Status](https://img.shields.io/badge/status-research-success.svg)](#)

</div>

---

## Authors

| Name | Affiliation | Contact |
| --- | --- | --- |
| **Abhay Kumar Das** | Department of Computer Science, Silicon University, Bhubaneswar, India | cen.23bcei06@silicon.ac.in |

---

## Abstract

Machine learning models for cybersecurity are increasingly susceptible to adversarial attacks and lack interpretability, limiting their reliability in distributed, privacy-sensitive environments. **AgenticFed-X** is a robust, explainable, and threat-aware federated machine learning framework that integrates Convolutional Neural Networks (CNNs), FGSM-based adversarial training, behavioural threat scoring, and explainable AI (SHAP + permutation importance). An optional **reinforcement-learning-guided client controller** dynamically prioritises clients that contribute meaningfully to convergence, reducing communication overhead under non-IID conditions.

On the **UNSW-NB15** benchmark, the federated CNN reaches **92.91%** global accuracy, the threat-scoring layer stratifies traffic into LOW (92,501) / MEDIUM (33,697) / HIGH (49,143) tiers, and adversarial fine-tuning lifts robustness to **99.51%** on FGSM-perturbed samples (clean **93.21%**, post-defense Δ = −0.063). Explainability analysis exposes **feature hijacking** of the `state` attribute that permutation importance fails to capture (Spearman ρ = −0.398, top-10 overlap 1/10), while SHAP remains stable (ρ = 0.966, overlap 9/10).

---

## Pipeline at a Glance

| Stage | Module | Paper Section / Equation |
| --- | --- | --- |
| 1. Data preprocessing | `src/data_loader.py` | Sec. III-B |
| 2. Federated CNN training (FedAvg) | `src/federated_training.py` | Sec. III-B · Eq. 1 |
| 3. RL-guided client controller (optional) | `src/rl_client_selection.py` | Sec. III-C · Eq. 2, 3 |
| 4. Behavioural threat scoring | `src/threat_scoring.py` | Sec. III-D · Eq. 4 |
| 5. FGSM adversarial training | `src/adversarial_training.py` | Sec. III-E · Eq. 5 |
| 6. SHAP & permutation explainability | `src/explainability.py` | Sec. III-F · Eq. 6, 7 |
| 7. Reproducible figures | `src/visualizations.py` | Fig. 1–4 |

---

## Repository Structure

```
Agentic FedX Research/
├── README.md                  ← you are here
├── LICENSE                    ← MIT License
├── CITATION.cff               ← machine-readable citation
├── requirements.txt
├── .gitignore
│
├── assets/
│   └── architecture_diagram.jpeg
│
├── src/                       ← modular Python package
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── federated_training.py
│   ├── rl_client_selection.py
│   ├── threat_scoring.py
│   ├── adversarial_training.py
│   ├── explainability.py
│   ├── visualizations.py
│   └── main.py
│
├── notebooks/
│   └── Agentic_FedX_Framework.ipynb
│
├── data/                      ← UNSW-NB15 CSVs
│   ├── UNSW_NB15_training-set.csv
│   ├── UNSW_NB15_testing-set.csv
│   └── UNSW_NB15_adversarial-test.csv
│
├── results/
│   ├── figures/               ← Fig 1-4 PNGs
│   ├── models/                ← trained federated_global_model.h5
│   ├── threat_scores.csv
│   ├── permutation_results.csv
│   └── shap_results.csv
│
├── docs/
│   ├── PAPER.md
│   ├── ARCHITECTURE.md
│   ├── METHODOLOGY.md
│   ├── RESULTS.md
│   ├── AgenticFed-X_Paper.pdf
│   └── Code_Listing.pdf
│
└── references/                ← 11 cited reference PDFs
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/<your-handle>/AgenticFed-X.git
cd AgenticFed-X

# 2. Create environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt
```

### Dataset

UNSW-NB15 CSV files live under `data/`. The full dataset is available from the [UNSW Cyber Security Research Group](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

| File | Required | Notes |
| --- | --- | --- |
| `data/UNSW_NB15_training-set.csv` | ✅ | clean training split |
| `data/UNSW_NB15_testing-set.csv` | ✅ | clean test split |
| `data/UNSW_NB15_adversarial-test.csv` | optional | auto-generated with `--generate-adv` |
| `results/models/federated_global_model.h5` | produced | trained federated CNN |

---

## Usage

### End-to-end pipeline

```bash
# Baseline FedAvg
python -m src.main

# With the RL-guided client controller and FGSM CSV generation
python -m src.main --rl --generate-adv
```

### Programmatic use

```python
from src import data_loader, federated_training, threat_scoring

X_df, y, _ = data_loader.load_training_set()
X_cnn = data_loader.reshape_for_cnn(X_df.values)
clients = data_loader.split_clients(X_cnn, y)

model, history = federated_training.train_federated(clients, X_cnn, y)
threat_df = threat_scoring.compute_threat_scores(X_df)
print(threat_scoring.threat_distribution(threat_df))
```

---

## Key Performance Metrics

| Category | Metric | Value |
| --- | --- | ---: |
| Federated Learning | Global accuracy (final round) | **92.91%** |
| | Rounds to stabilisation | 5 |
| Threat Intelligence | LOW samples | 92,501 |
| | MEDIUM samples | 33,697 |
| | HIGH samples | 49,143 |
| Adversarial Robustness | Clean accuracy (post-defense) | **93.21%** |
| | Adversarial accuracy | **99.51%** |
| | Accuracy drop (post-defense) | **−0.063** |
| Explainability | SHAP top-10 overlap | 9 / 10 |
| | Permutation top-10 overlap | 1 / 10 |
| | SHAP Spearman ρ | **0.9661** |
| | Permutation Spearman ρ | **−0.3982** |
| | Hijacked feature | `state` |

---

## Figures

<div align="center">

| Fig. 1 — Global accuracy across federated rounds | Fig. 2 — Threat tiers + adversarial robustness |
| :---: | :---: |
| <img src="results/figures/fig1_global_accuracy.png" width="380" /> | <img src="results/figures/fig2_threat_robustness.png" width="380" /> |

| Fig. 3 — Top-10 permutation importance | Fig. 4 — Top-10 SHAP attribution (state hijacking) |
| :---: | :---: |
| <img src="results/figures/fig3_permutation_top10.png" width="380" /> | <img src="results/figures/fig4_shap_top10.png" width="380" /> |

</div>

---

## Documentation

- 📄 [`docs/PAPER.md`](docs/PAPER.md) — abstract, sections, citation
- 🧭 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — pipeline diagram + component contracts
- 🧮 [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — equation-to-code mapping
- 📊 [`docs/RESULTS.md`](docs/RESULTS.md) — full results commentary
- 📕 [`docs/AgenticFed-X_Paper.pdf`](docs/AgenticFed-X_Paper.pdf) — full paper PDF
- 📕 [`docs/Code_Listing.pdf`](docs/Code_Listing.pdf) — original code listing PDF

---

## Citation

```bibtex
@inproceedings{das2025agenticfedx,
  title     = {AgenticFed-X: A Robust, Explainable and Threat-Aware Federated Machine Learning Framework for Adaptive and Intelligent Cybersecurity Defense},
  author    = {Das, Abhay Kumar and Padhiary, Muskan},
  year      = {2025},
  organization = {Silicon University, Bhubaneswar, India}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is also provided.

---

## License

This project is released under the **MIT License** — see [LICENSE](LICENSE) for the full text.

> The MIT License grants permission to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software, subject to inclusion of the copyright notice and this permission notice in all copies or substantial portions of the software. The software is provided "as is" without warranty of any kind.

---

## Acknowledgements

- **UNSW Cyber Security Research Group** for the [UNSW-NB15 dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
- **Department of Computer Science, Silicon University**, Bhubaneswar, India for institutional support.
- All 11 reference authors whose work informed this framework — see [`references/`](references/).
