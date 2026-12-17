"""Statistiques de comparaison : bootstrap (IC 95 %), Wilcoxon apparié, Holm.

Chaque candidat est comparé au MEILLEUR seulement (pas toutes les paires), ce
qui garde le nombre de tests (et donc la correction de Holm) petit.

Les scores sont des tableaux alignés par question : la position i correspond
à la même question pour tous les candidats. L'incertitude des étapes
déterministes vient du bootstrap sur les questions ; pour les étapes non
déterministes, les répétitions sont d'abord moyennées par question.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Comparison:
    candidate: str
    mean: Interval
    diff_vs_best: Interval  # candidat − meilleur (négatif = moins bon)
    p_value: float  # Wilcoxon apparié, brut
    p_holm: float  # ajusté (Holm) sur l'ensemble des comparaisons au meilleur
    significant: bool  # p_holm < alpha


def _as_array(scores: object) -> np.ndarray:
    array = np.asarray(scores, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("scores : tableau 1D non vide attendu")
    if np.isnan(array).any():
        raise ValueError("scores : NaN interdit (filtrer les questions sans objet avant)")
    return array


def _bootstrap_means(values: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_resamples, values.size))
    return values[idx].mean(axis=1)


def bootstrap_ci(
    scores: object, *, n_resamples: int = 10_000, seed: int = 0, confidence: float = 0.95
) -> Interval:
    """IC percentile de la moyenne par bootstrap sur les questions."""
    values = _as_array(scores)
    means = _bootstrap_means(values, n_resamples, seed)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return Interval(float(values.mean()), float(low), float(high))


def paired_bootstrap_ci(
    a: object, b: object, *, n_resamples: int = 10_000, seed: int = 0, confidence: float = 0.95
) -> Interval:
    """IC de la différence moyenne a − b, en rééchantillonnant les mêmes questions."""
    x, y = _as_array(a), _as_array(b)
    if x.shape != y.shape:
        raise ValueError("scores appariés de tailles différentes")
    return bootstrap_ci(x - y, n_resamples=n_resamples, seed=seed, confidence=confidence)


def wilcoxon_p(a: object, b: object) -> float:
    """p-valeur bilatérale du test de Wilcoxon apparié (1.0 si aucune différence)."""
    x, y = _as_array(a), _as_array(b)
    if x.shape != y.shape:
        raise ValueError("scores appariés de tailles différentes")
    if np.allclose(x, y):
        return 1.0
    # zsplit : les écarts nuls (fréquents avec des scores 0/1) restent dans le test.
    return float(wilcoxon(x, y, zero_method="zsplit").pvalue)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Correction de Holm-Bonferroni (p ajustées, monotones, bornées à 1)."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


def compare_to_best(
    scores: Mapping[str, object],
    *,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[str, dict[str, Comparison]]:
    """Désigne le meilleur (moyenne la plus haute) et compare chaque autre candidat à lui.

    Retourne (meilleur, comparaisons). Le meilleur figure dans les
    comparaisons avec un écart nul et p = 1.
    """
    arrays = {name: _as_array(s) for name, s in scores.items()}
    if not arrays:
        raise ValueError("aucun candidat")
    sizes = {a.size for a in arrays.values()}
    if len(sizes) != 1:
        raise ValueError("tous les candidats doivent être évalués sur les mêmes questions")
    best = max(sorted(arrays), key=lambda name: arrays[name].mean())
    raw = {name: wilcoxon_p(arrays[name], arrays[best]) for name in arrays if name != best}
    adjusted = holm(raw) if raw else {}
    comparisons: dict[str, Comparison] = {}
    for name, values in arrays.items():
        p = raw.get(name, 1.0)
        p_adj = adjusted.get(name, 1.0)
        comparisons[name] = Comparison(
            candidate=name,
            mean=bootstrap_ci(values, n_resamples=n_resamples, seed=seed),
            diff_vs_best=paired_bootstrap_ci(
                values, arrays[best], n_resamples=n_resamples, seed=seed
            ),
            p_value=p,
            p_holm=p_adj,
            significant=name != best and p_adj < alpha,
        )
    return best, comparisons
