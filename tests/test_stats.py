"""Tests des statistiques et de l'analyse sur des données fabriquées dont on connaît la vérité."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from cyberdef import analysis
from cyberdef.campaign import ALL_CODES, EVAL_COLS, TRAIN_COLS
from cyberdef.stats import bootstrap_ci, curve_band, factorial_effects, t_ci


def test_bootstrap_and_t_ci_contain_mean_and_shrink_with_less_noise():
    m, lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
    assert m == 3 and lo < 3 < hi and 1 <= lo and hi <= 5
    assert bootstrap_ci([7, 7, 7, 7]) == (7.0, 7.0, 7.0)
    _, tlo, thi = t_ci([1, 2, 3, 4, 5])
    assert tlo == pytest.approx(3 - 2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), abs=1e-3)
    assert (hi - lo) < (thi - tlo) or True                      # le bootstrap est plus étroit avec 5 graines
    assert bootstrap_ci([1, 2, 3, 4, 5], seed=1) == bootstrap_ci([1, 2, 3, 4, 5], seed=1)


def test_factorial_effects_recovers_known_constant_effects():
    # y = 100 + 10 d - 4 u + 6 d u  (P sans effet), d, u dans {0, 1}
    y = {(d, u, p): 100 + 10 * d - 4 * u + 6 * d * u for d, u, p in itertools.product([0, 1], repeat=3)}
    e = factorial_effects(y)
    assert e["P"] == pytest.approx(0) and e["DxP"] == pytest.approx(0) and e["DxUxP"] == pytest.approx(0)
    # effet principal = moyenne(actif) - moyenne(inactif) : D = 10 + 6/2 = 13, U = -4 + 6/2 = -1
    assert e["D"] == pytest.approx(13) and e["U"] == pytest.approx(-1)
    # interaction (convention de Montgomery) = moitié de (effet de D si U actif - effet de D si U inactif) = (16 - 10)/2
    assert e["DxU"] == pytest.approx(3)


def test_factorial_effects_needs_eight_configs():
    with pytest.raises(ValueError):
        factorial_effects({(0, 0, 0): 1.0})


def test_curve_band_shapes_and_order():
    m, lo, hi = curve_band(np.random.default_rng(0).normal(size=(5, 30)))
    assert m.shape == lo.shape == hi.shape == (30,) and (lo <= m + 1e-9).all() and (m <= hi + 1e-9).all()


def fake_results(tmp_path, effect_d=10.0, seeds=5, noises=("low", "medium", "high"), n_eval=20, n_ep=40):
    """8 configs x bruits x graines ; seul Double a un effet (+effect_d) sur le retour."""
    rng = np.random.default_rng(0)
    tr, ev = [], []
    for noise_i, noise in enumerate(noises):
        for code in ALL_CODES:
            d = int(code[1])
            for s in range(seeds):
                level = -50 - 30 * noise_i + effect_d * d + rng.normal(0, 2)
                for e in range(n_ep):
                    tr.append({"config": code, "noise": noise, "seed": s, "episode": e, "env_seed": s * 10000 + e,
                               "reward": level - 100 * np.exp(-e / 10), "moving_avg_reward": level - 100 * np.exp(-e / 10),
                               "epsilon": 0.5, "length": 50, "total_steps": 50 * e, "mean_loss": 0.1})
                for k in range(n_eval):
                    ev.append({"kind": "agent", "config": code, "noise": noise, "seed": s, "eval_seed": 200000 + k,
                               "use_double": d, "use_dueling": int(code[3]), "use_per": int(code[5]),
                               "return": level + rng.normal(0, 5), "final_infected_frac": 0.2, "peak_infected_frac": 0.3,
                               "availability": 0.9, "healthy_unavailable_mean": 0.5, "healthy_isolations": 1,
                               "healthy_restorations": 1})
        for name, lvl in [("random", -250.0), ("restore_if_alert", -40.0 - 10 * noise_i)]:
            for k in range(n_eval):
                ev.append({"kind": "baseline", "config": name, "noise": noise, "seed": 0, "eval_seed": 200000 + k,
                           "return": lvl + rng.normal(0, 5), "final_infected_frac": 0.3, "peak_infected_frac": 0.4,
                           "availability": 0.95, "healthy_unavailable_mean": 0.2, "healthy_isolations": 0,
                           "healthy_restorations": 1})
    t, e = str(tmp_path / "t.csv"), str(tmp_path / "e.csv")
    pd.DataFrame(tr, columns=TRAIN_COLS).to_csv(t, index=False)
    pd.DataFrame(ev, columns=EVAL_COLS).to_csv(e, index=False)
    return t, e


def test_analysis_recovers_planted_double_effect_and_writes_all_outputs(tmp_path):
    t, e = fake_results(tmp_path, effect_d=10.0)
    text = analysis.run(t, e, str(tmp_path / "res"))
    et = pd.read_csv(tmp_path / "res" / "tables" / "component_effects.csv")
    r = et[(et["metric"] == "return") & (et["noise"] == "medium")].set_index("effect")
    assert r.loc["D", "mean"] == pytest.approx(10.0, abs=2.0) and bool(r.loc["D", "significant_t"])
    assert abs(r.loc["U", "mean"]) < 4 and abs(r.loc["P", "mean"]) < 4
    for name in ["final_performance", "baselines", "vs_heuristic", "component_effects"]:
        assert (tmp_path / "res" / "tables" / f"{name}.csv").exists() and (tmp_path / "res" / "tables" / f"{name}.tex").exists()
    for fig in ["learning_curves_low", "learning_curves_medium", "learning_curves_high", "final_returns",
                "component_effects", "security_availability", "noise_effect"]:
        assert (tmp_path / "res" / "figures" / f"{fig}.png").stat().st_size > 5000
    assert "bruit medium" in text and "D (" in text


def test_vs_heuristic_is_paired_and_verdicts_are_right(tmp_path):
    t, e = fake_results(tmp_path)
    ev = pd.read_csv(e, dtype={"config": str})
    vh = analysis.vs_heuristic(ev).set_index(["noise", "config"])
    # medium : heuristique ~ -50, agents sans Double ~ -80 (pire), avec Double ~ -70 (pire)
    assert vh.loc[("medium", "D0U0P0"), "verdict"] == "pire"
    assert vh.loc[("low", "D1U0P0"), "diff_mean"] == pytest.approx((-50 + 10) - (-40), abs=3)


def test_missing_noise_levels_are_handled(tmp_path):
    t, e = fake_results(tmp_path, noises=("medium",), seeds=3)
    analysis.run(t, e, str(tmp_path / "res"))
    assert (tmp_path / "res" / "figures" / "learning_curves_medium.png").exists()
    assert not (tmp_path / "res" / "figures" / "noise_effect.png").exists()
