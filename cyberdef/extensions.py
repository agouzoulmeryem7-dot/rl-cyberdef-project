"""Extensions des EXPÉRIENCES SECONDAIRES (env.py, dqn.py et protocol.json restent intacts).

- DelayedAlerts : wrapper qui retarde les alertes (et leur moyenne glissante) de k pas.
- collect_demos / train_dqn_warm : DQN identique à train_dqn, mais le rejeu est pré-rempli avec des
  transitions jouées par l'heuristique « restaurer si alerte » (avec un peu d'aléa pour couvrir d'autres actions).
- evaluate_env : évaluation ε = 0 sur un environnement quelconque (wrapper compris).
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np

from .baselines import RestoreIfAlert
from .dqn import DQNAgent, linear_epsilon, set_global_seed
from .env import CyberDefenseEnv, EnvConfig

DEMO_SEED_BASE = 300_000      # graines des épisodes de démonstration : disjointes de l'entraînement (< 50 000)
                              # et de l'évaluation (>= 200 000 ; ici 300 000 + graine*1000 + épisode, < 305 000)


class DelayedAlerts(gym.Wrapper):
    """Les blocs « alertes » et « moyenne glissante » de l'observation arrivent avec k pas de retard.

    Observation = [alertes (N), moyenne (N), isolé (N), patché (N)]. Les deux derniers blocs sont l'état
    du défenseur lui-même : ils ne sont PAS retardés. Pendant les k premiers pas, les blocs retardés valent 0
    (aucune information disponible encore). k = 0 : comportement identique à l'environnement sans wrapper.
    """

    def __init__(self, env: gym.Env, delay: int):
        super().__init__(env)
        if delay < 0:
            raise ValueError("delay doit être >= 0")
        self.delay = int(delay)
        self.n = env.unwrapped.cfg.n_hosts
        self._buf: deque = deque()

    def _mix(self, obs):
        n = self.n
        fresh = obs[:2 * n].copy()
        self._buf.append(fresh)
        delayed = self._buf.popleft() if len(self._buf) > self.delay else np.zeros(2 * n, dtype=np.float32)
        out = obs.copy()
        out[:2 * n] = delayed
        return out

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._buf = deque()
        return self._mix(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._mix(obs), r, term, trunc, info


def evaluate_env(env, policy, n_episodes: int, seed_base: int):
    """Comme evaluate_policy, mais sur un environnement déjà construit (par ex. avec wrapper)."""
    rows = []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + k)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs))
            done = term or trunc
        rows.append({"env_seed": seed_base + k, **info["episode_metrics"]})
    return rows


def collect_demos(env_cfg: EnvConfig, n_episodes: int, seed: int, eps_demo: float = 0.2):
    """Transitions de l'heuristique (aléa eps_demo). Retourne une liste de (s, a, r, s', done)."""
    env = CyberDefenseEnv(env_cfg)
    heur = RestoreIfAlert(env_cfg.n_hosts)
    rng = np.random.default_rng(seed + 12345)
    out = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=DEMO_SEED_BASE + seed * 1000 + ep)
        done = False
        while not done:
            a = int(rng.integers(env.action_space.n)) if rng.random() < eps_demo else heur(obs)
            nxt, r, term, trunc, _ = env.step(a)
            out.append((obs, a, r, nxt, term))          # terminated, pas truncated (comme train_dqn)
            obs, done = nxt, term or trunc
    return out


def train_dqn_warm(env, cfg, seed: int, demos, n_episodes: int | None = None,
                   env_seed_stride: int = 1, device: str = "cpu"):
    """Copie fidèle de cyberdef.dqn.train_dqn + pré-remplissage du rejeu avec `demos`.

    Avec demos = [] le résultat est IDENTIQUE à train_dqn (vérifié par un test)."""
    set_global_seed(seed)
    n_episodes = cfg.n_episodes if n_episodes is None else n_episodes
    obs_dim = int(np.prod(env.observation_space.shape))
    agent = DQNAgent(obs_dim, env.action_space.n, cfg, seed=seed, device=device)
    for s, a, r, s2, d in demos:
        agent.buffer.push(s, a, r, s2, d)
    rows, returns, step = [], [], 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * env_seed_stride + ep)
        ep_return, ep_len, losses, done = 0.0, 0, [], False
        while not done:
            eps = linear_epsilon(step, cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)
            action = agent.select_action(obs, eps)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.buffer.push(obs, action, reward, next_obs, terminated)
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
            step += 1
            if step % cfg.target_update_every == 0:
                agent.sync_target()
            obs, ep_return, ep_len = next_obs, ep_return + reward, ep_len + 1
            done = terminated or truncated
        returns.append(ep_return)
        rows.append({"episode": ep + 1, "env_seed": seed * env_seed_stride + ep, "reward": ep_return,
                     "moving_avg_reward": float(np.mean(returns[-cfg.window:])), "epsilon": eps,
                     "length": ep_len, "total_steps": step,
                     "mean_loss": float(np.mean(losses)) if losses else float("nan"), "seed": seed})
    return agent, rows
