"""Tests de l'analyse qualitative (sans PyTorch : on décrit l'heuristique et une politique aléatoire)."""
import numpy as np
import pytest

from cyberdef.baselines import RestoreIfAlert
from cyberdef.env import EnvConfig
from cyberdef.qualitative import COUNT_KEYS, profile_policy

CFG = EnvConfig().with_noise("medium")
N = CFG.n_hosts


def _random(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(1 + 3 * N))


def test_counts_sum_to_horizon():
    for pol in (RestoreIfAlert(N), _random()):
        for r in profile_policy(CFG, pol, 200_000, 10):
            assert sum(r[k] for k in COUNT_KEYS) == CFG.horizon


def test_heuristic_agrees_with_itself_and_only_restores():
    rows = profile_policy(CFG, RestoreIfAlert(N), 200_000, 20)
    assert all(r["agree_frac"] == 1.0 for r in rows)
    assert all(r["ignored_alert_frac"] == 0.0 or np.isnan(r["ignored_alert_frac"]) for r in rows)
    assert all(r["isolate_infected"] + r["isolate_healthy"] + r["patch"] == 0 for r in rows)


def test_healthy_counts_match_environment_metrics():
    """Les restaurations / isolations à tort comptées ici = celles que l'environnement mesure lui-même."""
    for pol in (RestoreIfAlert(N), _random(1)):
        for r in profile_policy(CFG, pol, 200_000, 15):
            assert r["restore_healthy"] == r["healthy_restorations"]
            assert r["isolate_healthy"] == r["healthy_isolations"]


def test_do_nothing_policy_is_all_noop_and_ignores_alerts():
    rows = profile_policy(CFG, lambda obs: 0, 200_000, 10)
    assert all(r["noop"] == CFG.horizon for r in rows)
    assert any(r["ignored_alert_frac"] == 1.0 for r in rows)


def test_return_matches_known_heuristic_value():
    rows = profile_policy(CFG, RestoreIfAlert(N), 200_000, 100)
    assert np.mean([r["return"] for r in rows]) == pytest.approx(-25.33, abs=0.01)
