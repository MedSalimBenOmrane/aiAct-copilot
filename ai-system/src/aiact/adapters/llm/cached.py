"""Décorateur de cache pour le port LLM (toutes les réponses de LLM sont mises en cache).

La clé contient le modèle, le prompt système, le prompt et un `salt` : pour
une étape non déterministe répétée (génération, juge), chaque répétition a
son propre salt (`rep0`, `rep1`…), donc sa propre entrée de cache. Relancer
une évaluation rejoue les mêmes réponses sans rien repayer.
"""

from aiact.cache import JsonCache
from aiact.domain.models import Generation
from aiact.domain.ports import LLM


class CachedLLM:
    def __init__(
        self,
        llm: LLM,
        cache: JsonCache,
        *,
        model_id: str,
        salt: str = "",
        params: dict | None = None,
    ) -> None:
        self._llm = llm
        self.params = params  # réglages de génération (température, longueur…), dans la clé
        self._cache = cache
        self.model_id = model_id
        self.salt = salt
        self.last_meta: dict = {}  # coût, latence, raisonnement, arrêt de l'appel d'origine
        self.last_hit = False
        self.hits = 0
        self.misses = 0

    def with_salt(self, salt: str) -> "CachedLLM":
        return CachedLLM(
            self._llm, self._cache, model_id=self.model_id, salt=salt, params=self.params
        )

    def generate(self, system: str, prompt: str) -> Generation:
        key = {"model": self.model_id, "system": system, "prompt": prompt, "salt": self.salt}
        if self.params is not None:  # absent : clés des entrées existantes inchangées
            key["params"] = self.params
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            self.last_hit = True
            self.last_meta = cached.pop("meta", {})
            return Generation(**cached)
        self.last_hit = False
        self.misses += 1
        generation = self._llm.generate(system, prompt)
        self.last_meta = {
            "cost": getattr(self._llm, "last_cost", None),
            "latency": getattr(self._llm, "last_latency", None),
            "reasoning_tokens": getattr(self._llm, "last_reasoning_tokens", None),
            "stop_reason": getattr(self._llm, "last_stop_reason", None),
        }
        self._cache.put(
            key,
            {
                "text": generation.text,
                "model": generation.model,
                "input_tokens": generation.input_tokens,
                "output_tokens": generation.output_tokens,
                "meta": self.last_meta,
            },
        )
        return generation
