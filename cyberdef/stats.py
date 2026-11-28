"""Statistiques de l'étude. L'UNITÉ STATISTIQUE EST LA GRAINE d'entraînement (5 par configuration) :
les 100 épisodes d'évaluation d'un même run sont corrélés (même réseau), on les moyenne d'abord."""
from __future__ import annotations

import itertools

import numpy as np

FACTORS = ("D", "U", "P")                    # Double, Dueling, PER
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def t_crit(df: int) -> float:
    """Quantile 97.5 % de Student (table ; au-delà de 30 ddl, ~1.96)."""
    if df in _T975:
        return _T975[df]
    keys = [k for k in sorted(_T975) if k >= df]
    return _T975[keys[0]] if keys else 1.96


def bootstrap_ci(values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """(moyenne, borne basse, borne haute) : bootstrap percentile de la moyenne, rééchantillonnage des graines."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def t_ci(values, alpha: float = 0.05):
    """(moyenne, basse, haute) : intervalle de Student. Avec 5 graines il est plus honnête que le bootstrap."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float(v.mean()) if n else float("nan"), float("nan"), float("nan")
    half = t_crit(n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def curve_band(matrix, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """matrix : (graines, épisodes). Retourne moyenne, bande basse, bande haute (bootstrap sur les graines)."""
    m = np.asarray(matrix, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m.shape[0], size=(n_boot, m.shape[0]))
    boots = np.stack([m[i].mean(axis=0) for i in idx])
    return m.mean(axis=0), np.quantile(boots, alpha / 2, axis=0), np.quantile(boots, 1 - alpha / 2, axis=0)


def factorial_effects(y: dict) -> dict:
    """Effets du plan 2^3 pour UNE réplication (une graine).

    y : {(d, u, p): valeur} avec d, u, p dans {0, 1} (8 entrées).
    Effet principal = moyenne(facteur activé) − moyenne(facteur désactivé) ; interactions avec le produit
    des signes (±1), même convention : effet = (1/4) · Σ signe · y.
    """
    if len(y) != 8:
        raise ValueError("il faut les 8 configurations")
    out = {}
    for r in (1, 2, 3):
        for comb in itertools.combinations(range(3), r):
            s = 0.0
            for lev, val in y.items():
                s += np.prod([1 if lev[i] else -1 for i in comb]) * val
            out["x".join(FACTORS[i] for i in comb)] = s / 4.0
    return out
