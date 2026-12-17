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
    def __init__(self, llm: LLM, cache: JsonCache, *, model_id: str, salt: str = "") -> None:
        self._llm = llm
        self._cache = cache
        self.model_id = model_id
        self.salt = salt
        self.hits = 0
        self.misses = 0

    def with_salt(self, salt: str) -> "CachedLLM":
        return CachedLLM(self._llm, self._cache, model_id=self.model_id, salt=salt)

    def generate(self, system: str, prompt: str) -> Generation:
        key = {"model": self.model_id, "system": system, "prompt": prompt, "salt": self.salt}
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return Generation(**cached)
        self.misses += 1
        generation = self._llm.generate(system, prompt)
        self._cache.put(
            key,
            {
                "text": generation.text,
                "model": generation.model,
                "input_tokens": generation.input_tokens,
                "output_tokens": generation.output_tokens,
            },
        )
        return generation
