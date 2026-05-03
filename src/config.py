"""Centralised configuration for AgenticFed-X.

All hyperparameters, file paths, and feature definitions used by the
federated CNN, RL client controller, threat-scoring layer, FGSM
adversarial training, and explainability modules are declared here so
that experiments remain reproducible and comparable to the published
paper results.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_PATH = DATA_DIR / "UNSW_NB15_testing-set.csv"
ADV_TEST_PATH = DATA_DIR / "UNSW_NB15_adversarial-test.csv"
GLOBAL_MODEL_PATH = MODELS_DIR / "federated_global_model.h5"

# Federated learning
NUM_CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 7e-4

# Adversarial training (FGSM)
FGSM_EPSILON = 0.01
FGSM_BATCH_SIZE = 512
ADV_FINE_TUNE_EPOCHS = 3
ADV_FINE_TUNE_LR = 3e-4

# Threat scoring weights (paper Eq. 4)
THREAT_FEATURES = [
    "sbytes", "dbytes", "ct_state_ttl", "ct_srv_src",
    "ct_dst_ltm", "is_sm_ips_ports", "ct_ftp_cmd", "ct_flw_http_mthd",
]
THREAT_WEIGHTS = {
    "sbytes": 0.20,
    "dbytes": 0.20,
    "ct_state_ttl": 0.10,
    "ct_srv_src": 0.10,
    "ct_dst_ltm": 0.10,
    "is_sm_ips_ports": 0.10,
    "ct_ftp_cmd": 0.10,
    "ct_flw_http_mthd": 0.05,
}
THREAT_LOW_THRESHOLD = 0.35
THREAT_HIGH_THRESHOLD = 0.60

# Reinforcement learning (Q-learning) — Eq. 2 / 3
RL_ALPHA = 0.6
RL_GAMMA = 0.9
RL_EPSILON_INIT = 1.0
RL_EPSILON_DECAY = 0.05
RL_EPSILON_MIN = 0.1
RL_ACTIONS = ("WAIT", "TRAIN", "ESCALATE")

RANDOM_SEED = 42
