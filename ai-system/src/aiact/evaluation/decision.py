"""Règle de gel d'une phase.

1. Seuls les candidats qui respectent les garde-fous sont éligibles.
2. Le meilleur est celui de score composite moyen le plus haut.
3. Chaque éligible est comparé au meilleur (Wilcoxon apparié + Holm). L'ensemble
   « ex aequo » regroupe le meilleur et ceux dont l'écart n'est pas significatif.
4. Gagnant : départage de l'ensemble ex aequo selon `rule.tiebreak` (par
   défaut le moins cher, puis le plus rapide ; en phase 1 : VRAM au pic, puis
   dimension des vecteurs, puis latence), puis le meilleur score.
5. Finalistes (`max_finalists` > 1, phase 1) : le gagnant, puis les autres ex
   aequo par score décroissant, jusqu'à `max_finalists`. Ils sont départagés
   à la phase suivante.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from aiact.evaluation.protocol import DecisionRule
from aiact.evaluation.stats import Comparison, compare_to_best


@dataclass(frozen=True)
class CandidateOutcome:
    name: str
    composite: Sequence[float]  # aligné sur les questions communes
    cost: float
    latency: float
    violations: tuple[str, ...] = ()
    footprint: Mapping[str, float] = field(default_factory=dict)  # ex. peak_vram_gb, dim

    def key(self, name: str) -> float:
        if name == "cost":
            return self.cost
        if name == "latency":
            return self.latency
        if name not in self.footprint:
            raise KeyError(f"{self.name} : clé de départage {name!r} absente de l'empreinte")
        return float(self.footprint[name])

    @property
    def eligible(self) -> bool:
        return not self.violations


@dataclass(frozen=True)
class Decision:
    best: str
    winner: str
    finalists: tuple[str, ...]
    tied: tuple[str, ...]
    excluded: dict[str, tuple[str, ...]]
    comparisons: dict[str, Comparison]
    reason: str


class NoEligibleCandidateError(RuntimeError):
    pass


def decide(outcomes: Sequence[CandidateOutcome], rule: DecisionRule) -> Decision:
    excluded = {o.name: o.violations for o in outcomes if not o.eligible}
    eligible = [o for o in outcomes if o.eligible]
    if not eligible:
        raise NoEligibleCandidateError(
            "aucun candidat ne respecte les garde-fous : " + repr(excluded)
        )
    by_name: Mapping[str, CandidateOutcome] = {o.name: o for o in eligible}
    best, comparisons = compare_to_best(
        {o.name: o.composite for o in eligible},
        alpha=rule.alpha,
        n_resamples=rule.n_resamples,
        seed=rule.seed,
    )
    tied = [name for name, c in comparisons.items() if not c.significant]
    by_score = sorted(tied, key=lambda n: -comparisons[n].mean.mean)
    winner = min(
        by_score,
        key=lambda n: (*(by_name[n].key(k) for k in rule.tiebreak), -comparisons[n].mean.mean),
    )
    finalists = [winner] + [n for n in by_score if n != winner]
    finalists = finalists[: rule.max_finalists]
    if winner == best:
        reason = f"{best} : meilleur score composite parmi les candidats éligibles"
    else:
        diff = comparisons[winner].diff_vs_best
        reason = (
            f"{winner} retenu au lieu de {best} : écart non significatif "
            f"(Δ = {diff.mean:+.4f}, IC 95 % [{diff.low:+.4f}, {diff.high:+.4f}], "
            f"p Holm = {comparisons[winner].p_holm:.3f}), départage : {', '.join(rule.tiebreak)}"
        )
    return Decision(
        best=best,
        winner=winner,
        finalists=tuple(finalists),
        tied=tuple(by_score),
        excluded=excluded,
        comparisons=comparisons,
        reason=reason,
    )
