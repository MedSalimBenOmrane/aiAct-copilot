"""Recherche lexicale BM25 avec une analyse française standard.

Analyse (requêtes et passages) : minuscules, élisions retirées (l', d', qu',
j', n', s', t', m', c', jusqu', lorsqu', puisqu', quoiqu'), mots vides français
de Snowball, racinisation Snowball française.

Pondération BM25 de Lucene / Elasticsearch (k1 = 1,2, b = 0,75) :
idf = log(1 + (N - n + 0,5) / (n + 0,5)), toujours positive et décroissante.
`rank_bm25.BM25Okapi` (dépôt de référence) remplace l'idf négative des mots
présents dans plus de la moitié des passages par un plancher epsilon × idf
moyenne : un mot très fréquent peut alors peser plus qu'un mot présent dans
la moitié des passages (idf ≈ 0). D'où cette implémentation, qui garde
l'interface de `BM25Retriever` de la référence.
"""

import math
import re
from collections import Counter

import snowballstemmer

from aiact.domain.models import Chunk, ScoredChunk

K1 = 1.2
B = 0.75

_ELISION = re.compile(r"\b(?:l|d|qu|j|n|s|t|m|c|jusqu|lorsqu|puisqu|quoiqu)['’]", re.IGNORECASE)
_TOKEN = re.compile(r"\w+")
# Liste de mots vides française de Snowball (snowballstem.org/algorithms/french/stop.txt).
FRENCH_STOPWORDS = frozenset(
    {
        "au",
        "aux",
        "avec",
        "ce",
        "ces",
        "dans",
        "de",
        "des",
        "du",
        "elle",
        "en",
        "et",
        "eux",
        "il",
        "je",
        "la",
        "le",
        "leur",
        "lui",
        "ma",
        "mais",
        "me",
        "même",
        "mes",
        "moi",
        "mon",
        "ne",
        "nos",
        "notre",
        "nous",
        "on",
        "ou",
        "par",
        "pas",
        "pour",
        "qu",
        "que",
        "qui",
        "sa",
        "se",
        "ses",
        "son",
        "sur",
        "ta",
        "te",
        "tes",
        "toi",
        "ton",
        "tu",
        "un",
        "une",
        "vos",
        "votre",
        "vous",
        "c",
        "d",
        "j",
        "l",
        "à",
        "m",
        "n",
        "s",
        "t",
        "y",
        "été",
        "étée",
        "étées",
        "étés",
        "étant",
        "suis",
        "es",
        "est",
        "sommes",
        "êtes",
        "sont",
        "serai",
        "seras",
        "sera",
        "serons",
        "serez",
        "seront",
        "serais",
        "serait",
        "serions",
        "seriez",
        "seraient",
        "étais",
        "était",
        "étions",
        "étiez",
        "étaient",
        "fus",
        "fut",
        "fûmes",
        "fûtes",
        "furent",
        "sois",
        "soit",
        "soyons",
        "soyez",
        "soient",
        "fusse",
        "fusses",
        "fût",
        "fussions",
        "fussiez",
        "fussent",
        "ayant",
        "eu",
        "eue",
        "eues",
        "eus",
        "ai",
        "as",
        "avons",
        "avez",
        "ont",
        "aurai",
        "auras",
        "aura",
        "aurons",
        "aurez",
        "auront",
        "aurais",
        "aurait",
        "aurions",
        "auriez",
        "auraient",
        "avais",
        "avait",
        "avions",
        "aviez",
        "avaient",
        "eut",
        "eûmes",
        "eûtes",
        "eurent",
        "aie",
        "aies",
        "ait",
        "ayons",
        "ayez",
        "aient",
        "eusse",
        "eusses",
        "eût",
        "eussions",
        "eussiez",
        "eussent",
        "ceci",
        "cela",
        "celà",
        "cet",
        "cette",
        "ici",
        "ils",
        "les",
        "leurs",
        "quel",
        "quels",
        "quelle",
        "quelles",
        "sans",
        "soi",
    }
)
_STEMMER = snowballstemmer.stemmer("french")


def analyze(text: str) -> list[str]:
    words = _TOKEN.findall(_ELISION.sub(" ", text.lower()))
    return _STEMMER.stemWords([w for w in words if w not in FRENCH_STOPWORDS])


def idf(n: int, total: int) -> float:
    return math.log(1 + (total - n + 0.5) / (n + 0.5))


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = K1, b: float = B) -> None:
        self._chunks = chunks
        self._k1, self._b = k1, b
        self._tf = [Counter(analyze(c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / len(chunks) if chunks else 0.0
        df: Counter[str] = Counter(t for tf in self._tf for t in tf)
        self._idf = {t: idf(n, len(chunks)) for t, n in df.items()}
        self._postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self._tf):
            for t in tf:
                self._postings.setdefault(t, []).append(i)

    def score(self, query: str) -> list[float]:
        scores = [0.0] * len(self._chunks)
        for term in set(analyze(query)):
            weight = self._idf.get(term)
            if weight is None:
                continue
            for i in self._postings[term]:
                f = self._tf[i][term]
                norm = self._k1 * (1 - self._b + self._b * self._len[i] / (self._avg or 1))
                scores[i] += weight * f * (self._k1 + 1) / (f + norm)
        return scores

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        if not self._chunks or k <= 0:
            return []
        scores = self.score(query)
        order = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], self._chunks[i].id))
        return [ScoredChunk(self._chunks[i], scores[i]) for i in order[:k]]
