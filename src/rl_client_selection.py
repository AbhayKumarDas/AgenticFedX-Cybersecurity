"""Q-learning client controller (paper Sec. III-C, Eq. 2 & 3)."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import clone_model
from tensorflow.keras.optimizers import Adam

from . import config


class ClientAgent:
    """Per-client tabular Q-learning agent with epsilon-greedy policy."""

    def __init__(
        self,
        alpha: float = config.RL_ALPHA,
        gamma: float = config.RL_GAMMA,
        epsilon: float = config.RL_EPSILON_INIT,
        decay: float = config.RL_EPSILON_DECAY,
    ):
        self.q: Dict[Tuple, float] = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.decay = decay
        self.wait_streak = 0
        self.actions = list(config.RL_ACTIONS)

    def get_state(self, acc_diff: float, loss: float) -> Tuple[str, str, int]:
        if acc_diff > 0.01:
            trend = "GAIN"
        elif acc_diff > -0.005:
            trend = "FLAT"
        else:
            trend = "LOSS"
        loss_level = "LOW" if loss < 0.2 else "HIGH"
        return (trend, loss_level, self.wait_streak)

    def choose_action(self, state) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        q_vals = [self.q.get((state, a), 0.0) for a in self.actions]
        return self.actions[int(np.argmax(q_vals))]

    def compute_reward(self, state, action) -> float:
        trend, loss_level, w = state
        if action == "TRAIN":
            if trend == "GAIN" and loss_level == "LOW":
                return 60
            if trend == "GAIN":
                return 40
            if trend == "FLAT":
                return 25
            if trend == "LOSS":
                return -10
        if action == "ESCALATE":
            return 20 if trend == "LOSS" and loss_level == "HIGH" else -10
        if action == "WAIT":
            return -1 if w == 0 else -2 * w
        return 0

    def update(self, state, action, reward, next_state) -> None:
        old_q = self.q.get((state, action), 0.0)
        next_max = max(self.q.get((next_state, a), 0.0) for a in self.actions)
        new_q = old_q + self.alpha * (reward + self.gamma * next_max - old_q)
        self.q[(state, action)] = new_q

    def step(self, current_acc: float, previous_acc: float, loss: float) -> str:
        acc_diff = current_acc - previous_acc
        state = self.get_state(acc_diff, loss)
        action = self.choose_action(state)
        next_state = self.get_state(
            np.random.uniform(-0.01, 0.02),
            np.random.uniform(0.1, 0.3),
        )
        reward = self.compute_reward(state, action)
        self.update(state, action, reward, next_state)
        self.wait_streak = self.wait_streak + 1 if action == "WAIT" else 0
        self.epsilon = max(config.RL_EPSILON_MIN, self.epsilon - self.decay)
        return action


def train_federated_rl(
    global_model: tf.keras.Model,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    rounds: int = config.ROUNDS,
    epochs: int = config.LOCAL_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
):
    """Federated training where an RL agent gates each client per round."""
    agents = {i: ClientAgent() for i in range(len(client_data))}
    last_accuracy = {i: 0.92 for i in range(len(client_data))}
    accuracy_history: List[float] = []

    for rnd in range(1, rounds + 1):
        client_weights = []
        trained = 0
        for cid, (X_local, y_local) in enumerate(client_data):
            acc = global_model.evaluate(X_local, y_local, verbose=0)[1]
            loss = 1 - acc
            action = agents[cid].step(acc, last_accuracy[cid], loss)
            last_accuracy[cid] = acc

            if action == "TRAIN":
                local_model = clone_model(global_model)
                local_model.set_weights(global_model.get_weights())
                local_model.compile(
                    optimizer=Adam(config.LEARNING_RATE),
                    loss="binary_crossentropy",
                    metrics=["accuracy"],
                )
                local_model.fit(
                    X_local, y_local,
                    epochs=epochs, batch_size=batch_size, verbose=0,
                )
                client_weights.append(local_model.get_weights())
                trained += 1
                print(f"  Client {cid} trained")
            else:
                print(f"  Client {cid} skipped ({action})")

        if trained:
            new_weights = [np.mean(w, axis=0) for w in zip(*client_weights)]
            global_model.set_weights(new_weights)
            acc = global_model.evaluate(X_eval, y_eval, verbose=0)[1]
            accuracy_history.append(acc)
            print(f"Round {rnd}: RL global accuracy = {acc:.4f}")
        else:
            print(f"Round {rnd}: no clients elected to train")
    return global_model, accuracy_history, agents
