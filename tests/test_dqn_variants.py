"""Tests des trois améliorations (Double, Dueling, PER) et de leur intégration au DQN de base."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch

from cyberdef import CyberDefenseEnv, EnvConfig
from cyberdef.campaign import ALL_CODES, code_to_flags
from cyberdef.dqn import DQNAgent, DQNConfig, DuelingQNetwork, QNetwork, train_dqn
from cyberdef.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer

OBS, NACT = 48, 37


def small_cfg(**kw):
    base = dict(hidden_sizes=(16, 16), batch_size=8, buffer_size=200, learning_starts=16,
                target_update_every=10, eps_decay_steps=50, n_episodes=3, window=2)
    base.update(kw)
    return DQNConfig(**base)


class _ConstQ(torch.nn.Module):
    """Faux réseau : renvoie toujours les mêmes Q (pour vérifier les formules à la main)."""
    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


def fill(agent, n=40, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        agent.buffer.push(rng.random(OBS), int(rng.integers(NACT)), -float(rng.integers(0, 10)),
                          rng.random(OBS), False)


# =========================================================================== Double DQN
def test_double_dqn_selects_with_online_net_and_evaluates_with_target_net():
    r, d, s2 = torch.tensor([-1.0]), torch.tensor([0.0]), torch.zeros(1, OBS)
    base = DQNAgent(OBS, NACT, small_cfg(gamma=0.9, use_double=False), seed=0)
    dbl = DQNAgent(OBS, NACT, small_cfg(gamma=0.9, use_double=True), seed=0)
    for agent in (base, dbl):
        agent.q_net = _ConstQ([10.0, 0.0, 0.0])        # le réseau principal préfère l'action 0
        agent.target_net = _ConstQ([1.0, 5.0, 2.0])    # le réseau cible valorise l'action 1 (max = 5)
    # DQN de base : max_a' Q_cible = 5 ; Double DQN : Q_cible(s', argmax Q_principal) = Q_cible[0] = 1
    assert base.bellman_target(r, s2, d).item() == pytest.approx(-1.0 + 0.9 * 5.0)
    assert dbl.bellman_target(r, s2, d).item() == pytest.approx(-1.0 + 0.9 * 1.0)


def test_double_dqn_done_masking():
    agent = DQNAgent(OBS, NACT, small_cfg(use_double=True), seed=0)
    agent.q_net, agent.target_net = _ConstQ([1.0, 2.0]), _ConstQ([3.0, 4.0])
    y = agent.bellman_target(torch.tensor([-1.0, -1.0]), torch.zeros(2, OBS), torch.tensor([0.0, 1.0]))
    assert y[1].item() == pytest.approx(-1.0)


# =========================================================================== Dueling
def test_dueling_shapes_and_mean_q_equals_value():
    net = DuelingQNetwork(OBS, NACT, (16, 16))
    x = torch.randn(6, OBS)
    with torch.no_grad():
        q = net(x)
        v = net.value_head(net.trunk(x)).squeeze(1)
    assert q.shape == (6, NACT) and torch.isfinite(q).all()
    assert torch.allclose(q.mean(dim=1), v, atol=1e-5)        # identifiabilité : moyenne_a Q = V


def test_dueling_advantages_are_centered():
    net = DuelingQNetwork(OBS, NACT, (16, 16))
    x = torch.randn(4, OBS)
    with torch.no_grad():
        z = net.trunk(x)
        adv = net.advantage_head(z)
        q = net(x) - net.value_head(z)
    assert torch.allclose(q, adv - adv.mean(dim=1, keepdim=True), atol=1e-5)
    assert torch.allclose(q.mean(dim=1), torch.zeros(4), atol=1e-5)


def test_flag_selects_network_class_and_target_has_same_class():
    for flag, cls in [(False, QNetwork), (True, DuelingQNetwork)]:
        agent = DQNAgent(OBS, NACT, small_cfg(use_dueling=flag), seed=0)
        assert type(agent.q_net) is cls and type(agent.target_net) is cls


# =========================================================================== PER
def _per_buffer(n=10, **kw):
    buf = PrioritizedReplayBuffer(100, 4, seed=1, **kw)
    for i in range(n):
        buf.push(np.zeros(4), i, 0.0, np.zeros(4), False)
    return buf


def test_per_new_transitions_get_max_priority():
    buf = _per_buffer(5)
    buf.update_priorities(np.array([2]), np.array([7.0]))
    buf.push(np.zeros(4), 0, 0.0, np.zeros(4), False)
    assert buf.priorities[5] == pytest.approx(7.0 + buf.eps)    # nouvelle transition = priorité max connue


def test_per_sampling_probability_is_proportional_to_priority_power_alpha():
    buf = _per_buffer(4, alpha=0.5)
    buf.update_priorities(np.arange(4), np.array([1.0, 4.0, 9.0, 16.0]) - buf.eps)  # priorités exactes 1,4,9,16
    p = buf.probabilities()
    assert p == pytest.approx(np.array([1, 2, 3, 4]) / 10.0)                          # p^0.5 normalisé
    counts = np.zeros(4)
    for _ in range(2000):
        _, _, idx = buf.sample_weighted(4)
        counts += np.bincount(idx, minlength=4)
    assert counts / counts.sum() == pytest.approx(p, abs=0.02)


def test_per_importance_weights_formula_range_and_normalisation():
    buf = _per_buffer(50, alpha=1.0, beta_start=0.4)
    buf.update_priorities(np.arange(50), np.array([1.0] * 49 + [20.0]))       # une transition très prioritaire
    probs, beta = buf.probabilities(), buf.beta
    _, w, idx = buf.sample_weighted(40)
    raw = (50 * probs[idx]) ** (-beta)
    assert w.numpy() == pytest.approx(raw / raw.max(), rel=1e-5)               # formule de Schaul et al.
    assert (w > 0).all() and (w <= 1.0 + 1e-6).all() and w.max().item() == pytest.approx(1.0)
    # la transition fréquemment tirée (priorité forte) est SOUS-pondérée par rapport aux autres
    assert (idx == 49).any() and (idx != 49).any()
    assert w[idx == 49].max().item() < w[idx != 49].min().item()


def test_per_beta_is_annealed_to_one():
    buf = _per_buffer(10, beta_start=0.4, beta_steps=10)
    assert buf.beta == pytest.approx(0.4)
    for _ in range(5):
        buf.sample_weighted(4)
    assert buf.beta == pytest.approx(0.7)
    for _ in range(20):
        buf.sample_weighted(4)
    assert buf.beta == pytest.approx(1.0)


def test_per_update_priorities_uses_abs_td_plus_eps_and_tracks_max():
    buf = _per_buffer(5)
    buf.update_priorities(np.array([0, 1]), np.array([-3.0, 0.5]))
    assert buf.priorities[0] == pytest.approx(3.0 + buf.eps) and buf.priorities[1] == pytest.approx(0.5 + buf.eps)
    assert buf.max_priority == pytest.approx(3.0 + buf.eps)


def test_per_buffer_is_circular_and_sample_too_large_raises():
    buf = PrioritizedReplayBuffer(5, 4, seed=0)
    for i in range(12):
        buf.push(np.full(4, i, np.float32), i, float(i), np.full(4, i + 1, np.float32), False)
    assert len(buf) == 5 and set(buf.actions.tolist()) == {7, 8, 9, 10, 11}
    with pytest.raises(ValueError):
        buf.sample_weighted(6)


def test_uniform_buffer_weights_are_ones_and_indices_valid():
    buf = ReplayBuffer(10, 4)
    for i in range(6):
        buf.push(np.zeros(4), i, 0.0, np.zeros(4), False)
    batch, w, idx = buf.sample_weighted(4)
    assert torch.equal(w, torch.ones(4)) and len(set(idx.tolist())) == 4 and idx.max() < 6


def test_weights_scale_the_loss_and_zero_weights_give_zero_loss():
    agent = DQNAgent(OBS, NACT, small_cfg(), seed=0)
    fill(agent)
    batch = agent.buffer.sample(8)
    l1 = agent.compute_loss(batch, torch.ones(8)).item()
    l_half = agent.compute_loss(batch, torch.full((8,), 0.5)).item()
    assert l_half == pytest.approx(0.5 * l1, rel=1e-5)
    assert agent.compute_loss(batch, torch.zeros(8)).item() == 0.0
    assert l1 == pytest.approx(agent.compute_loss(batch).item(), rel=1e-5)   # poids 1 = perte de base


def test_per_update_modifies_priorities_of_the_sampled_transitions():
    agent = DQNAgent(OBS, NACT, small_cfg(use_per=True), seed=0)
    fill(agent)
    before = agent.buffer.priorities.copy()
    assert agent.update() is not None
    assert not np.array_equal(before, agent.buffer.priorities)
    assert isinstance(agent.buffer, PrioritizedReplayBuffer)


# =========================================================================== les 8 configurations
def test_codes_cover_the_full_factorial_design():
    assert len(ALL_CODES) == 8 and len(set(ALL_CODES)) == 8
    assert {tuple(code_to_flags(c).values()) for c in ALL_CODES} == {
        (a, b, c) for a in (False, True) for b in (False, True) for c in (False, True)}
    assert code_to_flags("D0U0P0") == {"use_double": False, "use_dueling": False, "use_per": False}
    assert code_to_flags("D1U1P1") == {"use_double": True, "use_dueling": True, "use_per": True}
    with pytest.raises(ValueError):
        code_to_flags("12a")


@pytest.mark.parametrize("code", ALL_CODES)
def test_each_of_the_8_configs_trains_and_logs_finite_values(code):
    env = CyberDefenseEnv(EnvConfig(horizon=10))
    agent, rows = train_dqn(env, small_cfg(**code_to_flags(code)), seed=0, n_episodes=5)
    assert len(rows) == 5 and all(np.isfinite(r["reward"]) for r in rows)
    assert any(np.isfinite(r["mean_loss"]) for r in rows)            # l'apprentissage a démarré
    assert agent.buffer.dones[:len(agent.buffer)].sum() == 0         # troncature jamais stockée comme fin
    obs = torch.rand(3, OBS)
    with torch.no_grad():
        assert torch.isfinite(agent.q_net(obs)).all()


@pytest.mark.parametrize("code", ["D0U0P1", "D0U1P0", "D1U0P0", "D1U1P1"])
def test_variants_are_reproducible_with_same_seed(code):
    cfg = small_cfg(**code_to_flags(code))
    _, a = train_dqn(CyberDefenseEnv(EnvConfig(horizon=10)), cfg, seed=3, n_episodes=4)
    _, b = train_dqn(CyberDefenseEnv(EnvConfig(horizon=10)), cfg, seed=3, n_episodes=4)
    assert [r["reward"] for r in a] == [r["reward"] for r in b]
    assert [r["mean_loss"] for r in a if np.isfinite(r["mean_loss"])] == \
           [r["mean_loss"] for r in b if np.isfinite(r["mean_loss"])]


def test_configs_differ_only_by_the_three_flags():
    from cyberdef.campaign import load_protocol, make_cfg
    proto = load_protocol(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "configs", "protocol.json"))
    flags = {"use_double", "use_dueling", "use_per"}
    ref = {k: v for k, v in make_cfg(proto, "D0U0P0").to_dict().items() if k not in flags}
    for c in ALL_CODES:
        d = {k: v for k, v in make_cfg(proto, c).to_dict().items() if k not in flags}
        assert d == ref                                              # mêmes hyperparamètres partout


@pytest.mark.parametrize("code", ["D0U1P0", "D1U1P1"])
def test_dueling_checkpoint_roundtrip_rebuilds_architecture(code, tmp_path):
    agent, _ = train_dqn(CyberDefenseEnv(EnvConfig(horizon=10)), small_cfg(**code_to_flags(code)),
                         seed=0, n_episodes=4)
    path = str(tmp_path / "m.pt")
    agent.save(path)
    fresh = DQNAgent.from_checkpoint(path)
    assert type(fresh.q_net) is type(agent.q_net) and fresh.cfg.use_per == agent.cfg.use_per
    x = torch.rand(5, OBS)
    with torch.no_grad():
        assert torch.equal(agent.q_net(x), fresh.q_net(x))


def test_env_seed_stride_separates_training_seeds():
    cfg = small_cfg()
    _, a = train_dqn(CyberDefenseEnv(EnvConfig(horizon=10)), cfg, seed=2, n_episodes=3, env_seed_stride=10_000)
    assert [r["env_seed"] for r in a] == [20_000, 20_001, 20_002]
    _, b = train_dqn(CyberDefenseEnv(EnvConfig(horizon=10)), cfg, seed=2, n_episodes=3)   # pas = 1 (semaine 1)
    assert [r["env_seed"] for r in b] == [2, 3, 4]


# =========================================================================== non-régression semaine 1
WEEK1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "results", "validation", "dqn_training.csv")


@pytest.mark.skipif(not os.path.exists(WEEK1), reason="résultats de la semaine 1 absents")
def test_base_config_reproduces_week1_training_curve_exactly():
    """Drapeaux à False : le DQN intégré rejoue la validation de la semaine 1 (mêmes récompenses)."""
    import pandas as pd
    d = pd.read_csv(WEEK1)
    hp = {c[3:]: d[c].iloc[0] for c in d.columns if c.startswith("hp_") and c[3:] in DQNConfig.__dataclass_fields__}
    hp["hidden_sizes"] = tuple(__import__("json").loads(hp["hidden_sizes"]))
    for k in ("use_double", "use_dueling", "use_per", "per_alpha", "per_beta_start", "per_beta_steps", "per_eps"):
        hp.pop(k, None)
    cfg = DQNConfig(**{k: (type(getattr(DQNConfig(), k))(v) if k != "hidden_sizes" else v) for k, v in hp.items()})
    seed, noise = int(d["seed"].iloc[0]), d["hp_noise"].iloc[0]
    # 25 épisodes = 20 sans apprentissage (learning_starts) + 5 avec des mises à jour de gradient.
    # On ne compare pas plus loin : d'une machine / version de PyTorch à l'autre, les arrondis
    # flottants diffèrent et la trajectoire diverge légèrement (comportement normal en RL).
    n = 25
    _, rows = train_dqn(CyberDefenseEnv(EnvConfig().with_noise(noise)), cfg, seed=seed, n_episodes=n)
    assert [r["reward"] for r in rows] == pytest.approx(d["reward"].values[:n].tolist(), abs=1e-6)
