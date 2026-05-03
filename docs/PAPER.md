# AgenticFed-X — Paper

The full paper PDF lives next to this file: [`AgenticFed-X_Paper.pdf`](AgenticFed-X_Paper.pdf).

The companion code listing PDF is at [`Code_Listing.pdf`](Code_Listing.pdf).

## Title

**AgenticFed-X: A Robust, Explainable and Threat-Aware Federated Machine Learning Framework for Adaptive and Intelligent Cybersecurity Defense**

## Authors

- **Abhay Kumar Das** — Department of Computer Science, Silicon University, Bhubaneswar, India · `cen.23bcei06@silicon.ac.in`
- **Muskan Padhiary** — Department of Computer Science, Silicon University, Bhubaneswar, India · `cst.23bctc47@silicon.ac.in`

## Keywords

Federated Learning (FL) · Adversarial Machine Learning (AML) · Explainable Artificial Intelligence (XAI) · Reinforcement Learning (RL) · Cybersecurity Threat Intelligence

## Section index

| Section | Topic | Repo doc |
| --- | --- | --- |
| I | Introduction | this file |
| II | Literature review | this file |
| III-A | Architectural overview | [ARCHITECTURE.md](ARCHITECTURE.md) |
| III-B | Federated learning + local CNN | [METHODOLOGY.md §1](METHODOLOGY.md#1-federated-learning--local-model-training-sec-iii-b) |
| III-C | RL-guided client selection | [METHODOLOGY.md §2](METHODOLOGY.md#2-rl-guided-client-selection-sec-iii-c) |
| III-D | Threat scoring | [METHODOLOGY.md §3](METHODOLOGY.md#3-threat-scoring-sec-iii-d) |
| III-E | FGSM adversarial training | [METHODOLOGY.md §4](METHODOLOGY.md#4-fgsm-adversarial-training-sec-iii-e) |
| III-F | SHAP & permutation XAI | [METHODOLOGY.md §5](METHODOLOGY.md#5-explainability--shap--permutation-importance-sec-iii-f) |
| IV | Results & analysis | [RESULTS.md](RESULTS.md) |
| V | Conclusion + future work | this file |

## Abstract

Machine learning models for cybersecurity are increasingly susceptible to adversarial attacks and lack interpretability, limiting their reliability in distributed, privacy-sensitive environments. To address these limitations, we introduce **AgenticFed-X**, a robust, explainable, and threat-aware federated machine learning framework that leverages CNNs, adversarial training, threat intelligence, and explainable AI techniques. Federated learning ensures decentralised model training across multiple clients without sharing raw data; an optional reinforcement-learning-guided client selection mechanism is integrated to optimise participation efficiency.

Using the UNSW-NB15 dataset, the federated CNN achieved a global model accuracy of **92.91%**. A threat-scoring layer categorised traffic into LOW (92,501), MEDIUM (33,697), and HIGH (49,143) levels. Robustness was further enhanced through FGSM-based adversarial training: the global model achieved **93.21%** on the clean test set and **99.51%** on the adversarial test set (Δ = −0.063). For explainability, SHAP analyses revealed high attribution stability (Spearman ρ = 0.9661, top-10 overlap 9/10), while permutation importance exhibited inversion (ρ = −0.3982, overlap 1/10), exposing feature hijacking on the `state` attribute.

## I. Introduction (summary)

Traditional centralised pipelines violate data-privacy constraints and degrade under adversarial inputs. Federated learning addresses privacy but introduces new gaps — adversarial vulnerability, lack of contextual threat interpretation, insufficient transparency, and inefficient uniform participation under non-IID conditions. AgenticFed-X is a unified, modular pipeline that targets these four gaps simultaneously.

## II. Literature Review (summary)

| Theme | Gap | AgenticFed-X contribution |
| --- | --- | --- |
| FL in cybersecurity | uniform participation wastes communication and harms convergence | RL-driven client controller with adaptive ε-greedy policy |
| Adversarial vulnerabilities | most FL pipelines lack adversarial defences | FGSM perturbation + clean-and-adversarial fine-tuning |
| Threat-aware intelligence | binary outputs lack actionable triage | weighted behavioural threat scoring → LOW / MEDIUM / HIGH |
| Interpretability instability | SHAP/permutation drift under attack is rarely audited | dual-method audit + attribution shift, top-k overlap, Spearman ρ |

## V. Conclusion & Future Work (summary)

Future directions: (i) Random Forest federated learners alongside CNNs for richer ensembles; (ii) stronger adversaries (PGD, AutoAttack); (iii) coupling SHAP with causal / temporal XAI; (iv) deployment in IoT / cloud cross-domain settings.

## References

The 11 cited references are tracked under [`references/`](../references/). Each PDF is named with its citation number.
