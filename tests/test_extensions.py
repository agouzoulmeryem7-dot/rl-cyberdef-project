"""Tests des extensions secondaires (wrapper de retard, démarrage guidé, plan des runs)."""
import numpy as np
import pytest

from cyberdef.baselines import RestoreIfAlert
from cyberdef.dqn import DQNConfig, train_dqn
from cyberdef.env import CyberDefenseEnv, EnvConfig
from cyberdef.extensions import DEMO_SEED_BASE, DelayedAlerts, collect_demos, evaluate_env, train_dqn_warm
from cyberdef.secondary import jobs_for

CFG = EnvConfig().with_noise("medium")
N = CFG.n_hosts


def test_delay_zero_is_identical_to_plain_env():
    e, w = CyberDefenseEnv(CFG), DelayedAlerts(CyberDefenseEnv(CFG), 0)
    o, _ = e.reset(seed=5)
    ow, _ = w.reset(seed=5)
    assert np.allclose(o, ow)
    for a in [0, 3, 15, 30, 1] * 6:
        o, r, *_ = e.step(a)
        ow, rw, *_ = w.step(a)
        assert np.allclose(o, ow) and r == rw


def test_delay_k_shifts_alerts_but_not_own_state():
    k = 2
    e, w = CyberDefenseEnv(CFG), DelayedAlerts(CyberDefenseEnv(CFG), k)
    raw = []
    o, _ = e.reset(seed=9)
    raw.append(o)
    ow, _ = w.reset(seed=9)
    assert np.all(ow[:2 * N] == 0)                       # rien de connu au départ
    for a in [14, 0, 26, 0, 0, 0]:
        o, *_ = e.step(a)
        raw.append(o)
        ow, *_ = w.step(a)
        i = len(raw) - 1 - k
        expected = raw[i][:2 * N] if i >= 0 else np.zeros(2 * N)
        assert np.allclose(ow[:2 * N], expected)
        assert np.allclose(ow[2 * N:], o[2 * N:])        # isolé / patché : état propre, non retardé


def test_delay_does_not_change_the_dynamics():
    """Le retard ne touche que l'observation : mêmes actions -> mêmes retours."""
    acts = [0, 5, 20, 0, 31, 2] * 8
    e, w = CyberDefenseEnv(CFG), DelayedAlerts(CyberDefenseEnv(CFG), 3)
    e.reset(seed=1)
    w.reset(seed=1)
    for a in acts:
        _, r, *_ = e.step(a)
        _, rw, *_ = w.step(a)
        assert r == rw


def test_evaluate_env_matches_known_heuristic_value():
    rows = evaluate_env(CyberDefenseEnv(CFG), RestoreIfAlert(N), 100, 200_000)
    assert np.mean([r["return"] for r in rows]) == pytest.approx(-25.33, abs=0.01)   # valeur de la campagne de références


def test_demos_size_seeds_and_terminated_flag():
    d = collect_demos(CFG, n_episodes=3, seed=2)
    assert len(d) == 3 * CFG.horizon
    assert all(t[4] is False or t[4] == 0 for t in d)    # terminated toujours False (troncature à l'horizon)
    assert 200_000 + 100 < DEMO_SEED_BASE                # disjoint de l'évaluation


def _small_cfg():
    return DQNConfig(n_episodes=6, learning_starts=64, batch_size=32, buffer_size=2000,
                     hidden_sizes=(16, 16), eps_decay_steps=200)


def test_warm_with_no_demos_equals_train_dqn_exactly():
    _, a = train_dqn(CyberDefenseEnv(CFG), _small_cfg(), seed=3, env_seed_stride=10_000)
    _, b = train_dqn_warm(CyberDefenseEnv(CFG), _small_cfg(), seed=3, demos=[], env_seed_stride=10_000)
    assert [r["reward"] for r in a] == pytest.approx([r["reward"] for r in b], abs=1e-9)


def test_warm_with_demos_fills_buffer_and_runs():
    demos = collect_demos(CFG, 2, seed=0)
    agent, rows = train_dqn_warm(CyberDefenseEnv(CFG), _small_cfg(), seed=0, demos=demos, env_seed_stride=10_000)
    assert len(agent.buffer) == len(demos) + 6 * CFG.horizon
    assert len(rows) == 6


def test_delayed_env_trains():
    _, rows = train_dqn(DelayedAlerts(CyberDefenseEnv(CFG), 3), _small_cfg(), seed=0, env_seed_stride=10_000)
    assert len(rows) == 6 and all(np.isfinite(r["reward"]) for r in rows)


def test_job_plan_sizes():
    assert len(jobs_for("warmstart")) == 20            # 2 bruits x 2 configs x 5 graines
    assert len(jobs_for("delay")) == 20                # 2 retards x 2 configs x 5 graines
    assert {j["code"] for j in jobs_for("delay")} == {"D0U0P0", "D1U1P1"}
