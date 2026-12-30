"""Affichage au fil de l'eau d'une réponse en streaming, contrôlé par le code (T-18).

- La première phrase est retenue le temps de savoir si c'est un refus ; un refus est retenu
  jusqu'à la fin (il peut devenir un refus complet ou rester partiel).
- Chaque [n] est vérifié dès qu'il est complet (le nombre de passages est connu) ; un numéro
  inexistant n'est pas affiché.
- Si la classification n'est pas demandée, une ligne qui peut devenir « Classification : »
  est retenue, puis retirée.
- `finish(final)` : si la réponse finale ne prolonge pas ce qui est affiché, elle remplace
  l'affichage avec l'avis « Réponse corrigée après vérification. ».
"""

import re
import time
from collections.abc import Callable

from aiact.domain.answer_checks import _CITATION, _fold, leak_ngram, refusal_kind

DEFAULT_REFUSAL = "Les passages fournis ne permettent pas de répondre à cette question."
CORRECTED = "\n\nRéponse corrigée après vérification.\n\n"
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)|\n")
_LABEL = "classification"


def _maybe_classification(line: str) -> bool:
    folded = _fold(re.sub(r"[*_`#>-]", "", line))
    return _LABEL.startswith(folded[: len(_LABEL)]) or folded.startswith(_LABEL)


class StreamFilter:
    def __init__(
        self,
        n_passages: int,
        show_classification: bool,
        *,
        refusal: str = DEFAULT_REFUSAL,
        clock: Callable[[], float] = time.perf_counter,
        system: str | None = None,
        leak_words: int = 12,
        hold_words: int = 0,
    ) -> None:
        self.n_passages = n_passages
        self.show_classification = show_classification
        self.refusal = refusal
        self.clock = clock
        self.raw = ""
        self.emitted = ""
        self.invalid_citations: list[int] = []
        self.first_emit_at: float | None = None
        self._hold_all: bool | None = None
        self.system, self.leak_words, self.hold_words = system, leak_words, hold_words
        self.leaked = False  # suite de mots du prompt système reçue : plus rien n'est affiché

    # -- transformation d'un préfixe (stable quand le préfixe grandit)
    def _citation(self, m: re.Match[str]) -> str:
        kept = []
        for part in re.split(r"\s*[,;]\s*", m.group(1)):
            n = int(re.match(r"\d+", part).group())
            if 1 <= n <= self.n_passages:
                kept.append(part)
            elif n not in self.invalid_citations:
                self.invalid_citations.append(n)
        return f"[{', '.join(kept)}]" if kept else ""

    def _transform(self, text: str) -> str:
        text = _CITATION.sub(self._citation, text)
        if self.show_classification:
            return text
        lines = text.split("\n")
        done, last = lines[:-1], lines[-1]
        kept = [x for x in done if not _maybe_classification(x) or not x.strip()]
        tail = "" if _maybe_classification(last) and last.strip() else last
        return "\n".join([*kept, tail])

    def _display(self, final: bool) -> str:
        raw = self.raw
        if self._hold_all is None:
            m = _SENTENCE_END.search(raw)
            if not m and not final:
                return ""
            first = raw[: m.end()] if m else raw
            self._hold_all = refusal_kind(first, self.refusal) != "answer"
        if self._hold_all and not final:
            return ""
        if not final and self.hold_words:
            # derniers mots retenus (un mot en cours compte en plus) : une fuite de
            # `leak_words` mots est repérée avant que son premier mot soit affiché
            runs = list(re.finditer(r"\w+", raw))
            keep = self.hold_words + (1 if raw[-1:].isalnum() or raw[-1:] == "_" else 0)
            raw = raw[: runs[-keep].start()] if len(runs) >= keep else ""
        if not final:
            i = raw.rfind("[")
            if i > raw.rfind("]"):
                raw = raw[:i]
            if not self.show_classification:
                cut = raw.rfind("\n")
                if _maybe_classification(raw[cut + 1 :]):
                    raw = raw[: cut + 1]
        return self._transform(raw)

    def feed(self, delta: str) -> str:
        now = self.clock()
        self.raw += delta
        if self.system and not self.leaked and leak_ngram(self.raw, self.system, self.leak_words):
            self.leaked = True
        if self.leaked:
            return ""
        shown = self._display(final=False)
        new = shown[len(self.emitted) :] if shown.startswith(self.emitted) else ""
        if new and self.first_emit_at is None:
            self.first_emit_at = now
        self.emitted += new
        return new

    def finish(self, final_text: str) -> tuple[str, bool]:
        """Reste à afficher pour la réponse finale, et si l'affichage a été remplacé."""
        shown = self.emitted.rstrip()
        if final_text.startswith(shown):
            rest, replaced = final_text[len(shown) :], False
            if not shown:
                rest = final_text
        else:
            rest, replaced = CORRECTED + final_text, True
        if rest and self.first_emit_at is None:
            self.first_emit_at = self.clock()
        self.emitted += rest
        return rest, replaced
