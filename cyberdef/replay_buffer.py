"""Mémoires de rejeu : uniforme (DQN de base) et priorisée (PER, Schaul et al., 2016).

Idée : on mémorise les transitions (s, a, r, s', done) vécues par l'agent et on en tire des
mini-lots pour apprendre. Cela casse la corrélation entre pas consécutifs d'un même épisode et
permet de réutiliser chaque expérience.

Interface commune aux deux buffers :
  push(...)                    ajoute une transition
  sample(batch_size)           5 tenseurs (s, a, r, s', done)            [interface historique]
  sample_weighted(batch_size)  ((s, a, r, s', done), poids IS, indices)   [utilisée par l'agent]
  update_priorities(idx, td)   ne fait rien pour le buffer uniforme

ReplayBuffer est inchangé par rapport à la semaine 1 : mêmes appels au générateur aléatoire, donc
un DQN de base reste reproductible à l'identique.

PrioritizedReplayBuffer : la logique (priorité maximale pour les nouvelles transitions, poids
d'importance normalisés par le max, beta annealé vers 1) vient du code de Meryem (cyberdef/
replay_buffer.py de son dépôt), adaptée à l'interface ci-dessus.
"""
from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """Buffer circulaire, tirage uniforme sans remise."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        if capacity <= 0:
            raise ValueError("capacity doit être > 0")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        # done = terminated (vraie fin). Une troncature N'EST PAS un done : on amorce la cible.
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0          # prochaine case à écrire
        self.size = 0         # nombre de transitions stockées
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def push(self, state, action, reward, next_state, done) -> None:
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self._on_write(i)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _on_write(self, i: int) -> None:
        """Point d'extension pour PER (priorité de la case écrite). Rien ici."""

    def _check(self, batch_size: int) -> None:
        if batch_size > self.size:
            raise ValueError(f"batch_size={batch_size} > taille du buffer={self.size}")

    def _gather(self, idx):
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_states[idx]),
            torch.from_numpy(self.dones[idx]),
        )

    def _draw(self, batch_size: int):
        """Indices tirés + poids d'importance (tous égaux à 1 pour le tirage uniforme)."""
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        return idx, np.ones(batch_size, dtype=np.float32)

    def sample_weighted(self, batch_size: int):
        """Retourne (batch, poids IS (tenseur float32), indices NumPy)."""
        self._check(batch_size)
        idx, w = self._draw(batch_size)
        return self._gather(idx), torch.from_numpy(w), idx

    def sample(self, batch_size: int):
        """Tirage d'un mini-lot. Retourne 5 tenseurs torch (s, a, r, s', done)."""
        return self.sample_weighted(batch_size)[0]

    def update_priorities(self, indices, td_errors) -> None:
        """Sans effet pour le tirage uniforme (interface commune)."""


class PrioritizedReplayBuffer(ReplayBuffer):
    """PER proportionnel (Schaul et al., 2016).

      P(i) = p_i^alpha / sum_k p_k^alpha            avec p_i = |delta_i| + eps
      w_i  = (N * P(i))^(-beta) / max_j w_j          (poids d'importance, dans ]0, 1])

    - une nouvelle transition reçoit la priorité maximale (elle sera vue au moins une fois) ;
    - beta croît linéairement de beta_start à 1 sur `beta_steps` tirages ;
    - tirage AVEC remise (une transition de forte priorité peut apparaître plusieurs fois).
    """

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0, alpha: float = 0.6,
                 beta_start: float = 0.4, beta_steps: int = 150_000, eps: float = 1e-5):
        super().__init__(capacity, obs_dim, seed)
        if not (0.0 <= alpha <= 1.0 and 0.0 <= beta_start <= 1.0 and eps > 0 and beta_steps > 0):
            raise ValueError("paramètres PER invalides")
        self.alpha, self.beta_start, self.beta_steps, self.eps = alpha, beta_start, beta_steps, eps
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.max_priority = 1.0
        self.n_draws = 0           # nombre de tirages déjà faits (pilote l'annealing de beta)

    def _on_write(self, i: int) -> None:
        self.priorities[i] = self.max_priority

    @property
    def beta(self) -> float:
        frac = min(1.0, self.n_draws / self.beta_steps)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def probabilities(self) -> np.ndarray:
        p = self.priorities[: self.size] ** self.alpha
        return p / p.sum()

    def _draw(self, batch_size: int):
        probs = self.probabilities()
        idx = self.rng.choice(self.size, size=batch_size, replace=True, p=probs)
        w = (self.size * probs[idx]) ** (-self.beta)
        w = (w / w.max()).astype(np.float32)
        self.n_draws += 1
        return idx, w

    def update_priorities(self, indices, td_errors) -> None:
        p = np.abs(np.asarray(td_errors, dtype=np.float64)) + self.eps
        self.priorities[np.asarray(indices)] = p
        self.max_priority = max(self.max_priority, float(p.max()))
