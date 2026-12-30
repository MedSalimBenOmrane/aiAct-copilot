"""Phase 4 (T-28) : améliorer la recherche. Protocole `config/phase4_retrieval.yaml`.

Le protocole est verrouillé (empreinte) avant tout appel payant ; chaque run vérifie le
verrou et s'arrête si le protocole a changé.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from aiact.config import AI_SYSTEM_ROOT
from aiact.domain.legal import project_units
from aiact.domain.models import Chunk
from aiact.evaluation.phase2 import token_window
from aiact.evaluation.phase3 import freeze_digest
from aiact.evaluation.stats import bootstrap_ci, holm, paired_bootstrap_ci, wilcoxon_p

PROTOCOL_PATH = AI_SYSTEM_ROOT / "config" / "phase4_retrieval.yaml"
LOCK_PATH = PROTOCOL_PATH.with_suffix(".lock.json")
RUN_DIR = AI_SYSTEM_ROOT / "eval" / "runs" / "phase4"


def load_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_lock(
    proto: Mapping[str, Any], lock: Path, *, gold_hash: str, confirm_hash: str
) -> dict[str, Any]:
    """Verrouille le protocole ; refuse de réécrire un verrou pour un contenu différent."""
    current: dict[str, Any] = {
        "protocol_hash": freeze_digest(proto),
        "gold_hash": gold_hash,
        "confirm_gold_hash": confirm_hash,
    }
    if lock.exists():
        locked = json.loads(lock.read_text(encoding="utf-8"))
        if locked["protocol_hash"] != current["protocol_hash"]:
            raise RuntimeError("protocole déjà verrouillé avec un contenu différent")
        return locked
    current["locked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    lock.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return current


def check_lock(proto: Mapping[str, Any], lock: Path = LOCK_PATH) -> dict[str, Any]:
    if not lock.exists():
        raise RuntimeError("protocole non verrouillé : verrouiller et commiter d'abord")
    locked = json.loads(lock.read_text(encoding="utf-8"))
    if locked["protocol_hash"] != freeze_digest(proto):
        raise RuntimeError("protocole modifié depuis le verrouillage : arrêt")
    return locked


# ------------------------------------------------------------------ étape A : fonctions pures
def rrf_fuse(rankings: Sequence[Sequence[str]], *, rrf_k: int = 60, depth: int = 200) -> list[str]:
    """Reciprocal Rank Fusion (rang seul) ; égalités départagées par identifiant."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking[:depth], start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def alternate_union(a: Sequence[str], b: Sequence[str]) -> list[str]:
    """Rangs pris alternativement (a1, b1, a2, b2…), doublons retirés."""
    out: list[str] = []
    seen: set[str] = set()
    for i in range(max(len(a), len(b))):
        for ranking in (a, b):
            if i < len(ranking) and ranking[i] not in seen:
                seen.add(ranking[i])
                out.append(ranking[i])
    return out


def articles_of(ids: Sequence[str], cmap: Mapping[str, Chunk]) -> set[str]:
    units = [u for i in ids for u in cmap[i].units]
    return set(project_units(units, "article")) if units else set()


def recall_row(
    gold: set[str],
    ids: Sequence[str],
    cmap: Mapping[str, Chunk],
    *,
    tokens: int,
    max_n: int = 10**6,
) -> dict[str, Any]:
    """Rappel des articles attendus dans les premiers passages entiers tenant en `tokens`."""
    window = [c.id for c in token_window([cmap[i] for i in ids], tokens, max_n)]
    found = articles_of(window, cmap) & gold
    return {
        "recall": len(found) / len(gold),
        "complete": found == gold,
        "missing": sorted(gold - found),
        "n_passages": len(window),
    }


def compare_to_reference(
    scores: Mapping[str, Sequence[float]],
    reference: str,
    *,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 2026,
) -> dict[str, dict[str, Any]]:
    """Chaque candidat contre la référence : IC 95 % apparié, Wilcoxon, Holm."""
    ref = np.asarray(scores[reference], dtype=float)
    raw = {n: wilcoxon_p(s, ref) for n, s in scores.items() if n != reference}
    adjusted = holm(raw) if raw else {}
    out: dict[str, dict[str, Any]] = {}
    for name, s in scores.items():
        mean = bootstrap_ci(s, n_resamples=n_resamples, seed=seed)
        diff = paired_bootstrap_ci(s, ref, n_resamples=n_resamples, seed=seed)
        p_holm = adjusted.get(name, 1.0)
        out[name] = {
            "mean": mean.mean, "mean_low": mean.low, "mean_high": mean.high,
            "diff": diff.mean, "low": diff.low, "high": diff.high,
            "p": raw.get(name, 1.0), "p_holm": p_holm,
            "significant": name != reference and p_holm < alpha,
        }  # fmt: skip
    return out


def decide_adoption(
    cmp: Mapping[str, Mapping[str, Any]], reference: str, *, min_gain: float = 0.03
) -> dict[str, Any]:
    """Règle du protocole : adopté si significatif après Holm ET gain >= min_gain ;
    gain >= min_gain sans significativité : deuxième finaliste possible."""
    eps = 1e-9
    gains = {n: c for n, c in cmp.items() if n != reference}
    adopted = sorted(
        (n for n, c in gains.items() if c["significant"] and c["diff"] >= min_gain - eps),
        key=lambda n: -cmp[n]["mean"],
    )
    near = sorted(
        (n for n, c in gains.items() if not c["significant"] and c["diff"] >= min_gain - eps),
        key=lambda n: -cmp[n]["mean"],
    )
    return {
        "winner": adopted[0] if adopted else reference,
        "adopted": adopted,
        "runner_up": (adopted[1] if len(adopted) > 1 else (near[0] if near else None)),
    }


# ------------------------------------------------------------------ étape B : fonctions pures
ACTS = ("AIA", "RGPD")


def _fill(ids: Sequence[str], cmap: Mapping[str, Chunk], tokens: int, max_n: int) -> list[str]:
    return [c.id for c in token_window([cmap[i] for i in ids], tokens, max_n)]


def balanced_window(
    ids: Sequence[str], cmap: Mapping[str, Chunk], *, tokens: int, max_n: int
) -> list[str]:
    """Fenêtre partagée à parts égales entre l'AI Act et le RGPD ; la part non utilisée par un
    règlement revient à l'autre (suite du classement). Ordre du classement d'origine."""
    chosen: set[str] = set()
    for act in ACTS:
        own = [i for i in ids if cmap[i].source == act]
        chosen |= set(_fill(own, cmap, tokens // 2, max_n // 2))
    used = sum(cmap[i].n_tokens for i in chosen)
    rest = [i for i in ids if i not in chosen]
    chosen |= set(_fill(rest, cmap, tokens - used, max_n - len(chosen)))
    return [i for i in ids if i in chosen]


def parse_query_plan(text: str) -> dict[str, Any]:
    """Réponse JSON de Gemma : règlements visés et 2 ou 3 requêtes. Illisible : les deux
    règlements, aucune requête (compté comme erreur de format)."""
    start, end = text.find("{"), text.rfind("}")
    try:
        raw = json.loads(text[start : end + 1]) if start >= 0 < end else None
    except json.JSONDecodeError:
        raw = None
    if not isinstance(raw, dict):
        return {"acts": list(ACTS), "queries": [], "parsed": False}
    acts = [a for a in ACTS if a in {str(x).upper() for x in raw.get("acts") or []}]
    queries = [str(q).strip() for q in raw.get("queries") or [] if str(q).strip()][:3]
    return {"acts": acts or list(ACTS), "queries": queries, "parsed": True}


def routing_errors(predicted: Sequence[str], expected: set[str]) -> dict[str, list[str]]:
    return {
        "missed": sorted(expected - set(predicted)),
        "extra": sorted(set(predicted) - expected),
    }


def split_budget(
    ranked: Mapping[str, Sequence[tuple[str, float]]], cmap: Mapping[str, Chunk], *, budget: int
) -> list[str]:
    """Budget partagé à parts égales entre les règlements visés ; la part non utilisée va
    aux passages restants par score du reranker. Contexte trié par score décroissant."""
    share = budget // max(1, len(ranked))
    scores = {i: s for pairs in ranked.values() for i, s in pairs}
    chosen: set[str] = set()
    for pairs in ranked.values():
        chosen |= set(_fill([i for i, _ in pairs], cmap, share, 10**6))
    used = sum(cmap[i].n_tokens for i in chosen)
    rest = sorted((i for i in scores if i not in chosen), key=lambda i: (-scores[i], i))
    chosen |= set(_fill(rest, cmap, budget - used, 10**6))
    return sorted(chosen, key=lambda i: (-scores[i], i))


# ------------------------------------------------------------------ étape C : fonctions pures
_REF_RE = re.compile(
    r"\barticles?\s+(\d+(?:\s*bis)?)(?:\s*,\s*paragraphe\s+(\d+))?"
    r"|\bparagraphe\s+(\d+)"
    r"|\bannexe\s+([IVX]+)\b",
    re.IGNORECASE,
)
_OTHER_LAW_RE = re.compile(
    r"^\s*(?:,\s*)?(?:point\s+\w\)\s*,?\s*)?(?:du|de la|de l')\s+"
    r"(règlement|directive|décision)\s*(\(\w+\)\s*(?:n°\s*)?\d+/\d+)?",
    re.IGNORECASE,
)
RGPD_REF = "2016/679"


def cross_references(text: str, *, act: str, article: str) -> list[str]:
    """Renvois explicites d'un passage : article (et paragraphe) ou annexe du même règlement,
    article du RGPD cité depuis l'AI Act ; renvois à d'autres textes ignorés. Ordre du texte."""
    out: list[str] = []
    for m in _REF_RE.finditer(text):
        art, par, alone, annex = m.groups()
        target_act = act
        if art:
            law = _OTHER_LAW_RE.match(text[m.end() :])
            if law:
                if RGPD_REF not in (law.group(2) or "") or act == "RGPD":
                    continue
                target_act = "RGPD"
            num = art.replace(" ", "").replace("bis", "a")
            ref = f"{target_act}:art{num}" + (f"({par})" if par else "")
        elif alone:
            ref = f"{article}({alone})"
        else:
            if act != "AIA":
                continue
            ref = f"AIA:ann{annex.upper()}"
        if ref not in out:
            out.append(ref)
    return out


def units_match(unit: str, target: str) -> bool:
    return unit == target or unit.startswith(target + "(")


def add_within_budget(
    candidates: Sequence[str], cmap: Mapping[str, Chunk], *, limit: int
) -> list[str]:
    """Ajouts dans l'ordre, sans doublon ; un passage trop long est sauté."""
    out: list[str] = []
    used = 0
    for i in candidates:
        if i in out or used + cmap[i].n_tokens > limit:
            continue
        out.append(i)
        used += cmap[i].n_tokens
    return out


_TERM_RE = re.compile(r"^\s*\d+\)\s*«\s*([^»]+?)\s*»")


def defined_terms(unit_texts: Mapping[str, str]) -> dict[str, str]:
    """Terme défini par chaque unité de l'article 3 de l'AI Act et de l'article 4 du RGPD."""
    out: dict[str, str] = {}
    for unit, text in unit_texts.items():
        if re.fullmatch(r"(AIA:art3|RGPD:art4)\(\d+\)", unit):
            m = _TERM_RE.match(text)
            if m:
                out[unit] = m.group(1)
    return out


def definition_additions(question: str, terms: Mapping[str, str]) -> list[str]:
    """Définitions dont tous les mots pleins (forme réduite) figurent dans la question ;
    termes les plus longs d'abord."""
    from aiact.evaluation.gold import _stem, content_words

    def reduced(text: str) -> set[str]:
        return {_stem(w) for w in content_words(text)}

    words = reduced(question)
    hits = [u for u, t in terms.items() if (cw := reduced(t)) and cw <= words]
    return sorted(hits, key=lambda u: (-len(terms[u]), u))


def annex_iii_addition(
    context: Sequence[str], reranked: Sequence[str], cmap: Mapping[str, Chunk]
) -> list[str]:
    """Si le contexte contient l'article 6 ou l'annexe III : le passage de l'annexe III le
    mieux classé par le reranker qui n'est pas déjà dans le contexte."""
    units = [u for i in context for u in cmap[i].units]
    if not any(units_match(u, "AIA:art6") or units_match(u, "AIA:annIII") for u in units):
        return []
    for i in reranked:
        if i not in context and any(units_match(u, "AIA:annIII") for u in cmap[i].units):
            return [i]
    return []


def with_additions(
    base: Sequence[str], additions: Sequence[str], cmap: Mapping[str, Chunk], *, budget: int
) -> list[str]:
    """Les ajouts comptent dans le budget : passages classés retirés à partir de la fin."""
    extra = sum(cmap[i].n_tokens for i in additions)
    kept = list(base)
    while kept and sum(cmap[i].n_tokens for i in kept) + extra > budget:
        kept.pop()
    return kept + [i for i in additions if i not in kept]


# ------------------------------------------------------------------ étape A : exécution
DEPTH = 400  # passages classés par question (couvre 30 000 tokens)
WINDOW_INFO_TOKENS = 30_000
TYPES = ("factual", "definition", "multi_article", "cross_act", "classification")


def dense_rank(matrix: np.ndarray, qvec: np.ndarray, ids: Sequence[str], depth: int) -> list[str]:
    """Même ordre que `DenseRetriever` : score décroissant, puis identifiant."""
    scores = matrix @ (qvec / (np.linalg.norm(qvec) or 1.0))
    order = np.lexsort((np.asarray(ids), -scores))
    return [ids[i] for i in order[:depth]]


def summarize(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    """Rappel moyen, questions complètes et détail par type pour une mesure `key`."""
    by_type: dict[str, Any] = {}
    for t in TYPES:
        sel = [r for r in rows if r["type"] == t]
        if sel:
            by_type[t] = {
                "n": len(sel),
                "recall": float(np.mean([r[key]["recall"] for r in sel])),
                "complete": sum(r[key]["complete"] for r in sel),
            }
    return {
        "recall": float(np.mean([r[key]["recall"] for r in rows])),
        "complete": sum(r[key]["complete"] for r in rows),
        "by_type": by_type,
    }


def lost_recovered(rows: Sequence[Mapping[str, Any]], key: str) -> int:
    """Articles perdus par la référence (absents du contexte du LLM) retrouvés ici."""
    return sum(len(set(r["lost_ref"]) - set(r[key]["missing"])) for r in rows)


def _latency(values: Sequence[float]) -> dict[str, float]:
    return {"median_s": float(np.median(values)), "p95_s": float(np.percentile(values, 95))}


class _StepA:
    """Classements des candidats de l'étape A, en cache (JSON) ; latence au premier calcul."""

    def __init__(self, config: dict[str, Any], proto: dict[str, Any]) -> None:
        from aiact.adapters.tokens.tiktoken_counter import create_token_counter
        from aiact.cache import JsonCache, VectorCache, resolve_cache_root
        from aiact.evaluation import phase2c
        from aiact.evaluation.phase2 import RealFactory

        self.config, self.proto = config, proto
        root = resolve_cache_root(config)
        self.cache = JsonCache(root, "phase4")
        self.vectors = VectorCache(root, "embeddings")
        self.retrieval_cache = JsonCache(root, "retrieval")  # reranking de la phase 2c
        self.count = create_token_counter(config["token_counter"])
        self.ledger = LockedLedger(
            RUN_DIR / "cost_ledger.jsonl", limit_usd=float(proto["budget_usd"])
        )
        p2c = phase2c.load_protocol()
        cand = next(c for c in p2c["candidates"] if c["name"] == "cohere-rerank-3.5")
        self.params = phase2c.candidate_params(p2c, cand)
        self.factory = RealFactory(config)
        ref = proto["reference"]
        self.chunks = self.factory.retrievers.chunks_for(ref["chunking"], int(ref["chunk_tokens"]))
        self.ids = [c.id for c in self.chunks]
        self.cmap = {c.id: c for c in self.chunks}
        self._matrices: dict[str, np.ndarray] = {}
        self._embedders: dict[str, Any] = {}

    # -- embeddings
    def _embedder(self, name: str) -> Any:
        if name not in self._embedders:
            if name == "qwen3-0.6b":
                from aiact.evaluation.phase2 import trio_of
                from aiact.evaluation.protocol import Candidate

                self.factory.retriever(trio_of(Candidate("ref", self.params)))
                self._embedders[name] = self.factory.retrievers.embedders[name]
            else:
                from aiact.adapters.embedding.bedrock import (
                    BEDROCK_EMBEDDERS,
                    BedrockEmbedder,
                    make_invoke,
                )

                self._embedders[name] = BedrockEmbedder(
                    BEDROCK_EMBEDDERS[name],
                    make_invoke(self.proto["region"]),
                    count=self.count,
                    ledger=self.ledger,
                    cache=self.vectors,
                )
        return self._embedders[name]

    def matrix(self, name: str) -> np.ndarray:
        if name not in self._matrices:
            self._matrices[name] = self._embedder(name).embed_matrix([c.text for c in self.chunks])
        return self._matrices[name]

    def _query_vector(self, name: str, question: str) -> np.ndarray:
        emb = self._embedder(name)
        if name == "qwen3-0.6b":
            from aiact.adapters.embedding.sentence_transformer import format_query

            return emb._encode([format_query(emb.spec, question, emb.task)])[0]
        return emb._encode([question], "query")[0]

    def rank(self, name: str, question: str) -> dict[str, Any]:
        """Classement (DEPTH passages) et latence de la requête, mesurée au premier calcul."""
        key = {"stage": "phase4_rank", "candidate": name, "question": question, "depth": DEPTH}

        def compute() -> dict[str, Any]:
            if name == "bm25":
                bm25 = self.factory.retrievers._bm25_for(
                    self.proto["reference"]["chunking"],
                    int(self.proto["reference"]["chunk_tokens"]),
                )
                start = time.perf_counter()
                ids = [s.chunk.id for s in bm25.retrieve(question, DEPTH)]
                return {"ids": ids, "latency": time.perf_counter() - start}
            m = self.matrix(name)
            start = time.perf_counter()
            q = self._query_vector(name, question)
            ids = dense_rank(m, q, self.ids, DEPTH)
            latency = time.perf_counter() - start
            if name == "qwen3-0.6b":
                # Référence : les 200 premiers rangs du cache de la phase 2 (mêmes passages
                # que le reranking déjà payé), puis la suite du nouveau classement.
                prev = self._phase2_ids(question)
                if prev:
                    agree = len(set(prev) & set(ids[: len(prev)])) / len(prev)
                    ids = [*prev, *(i for i in ids if i not in set(prev))][:DEPTH]
                    return {"ids": ids, "latency": latency, "phase2_overlap": agree}
            return {"ids": ids, "latency": latency}

        return self.cache.get_or_compute(key, compute)

    def _phase2_ids(self, question: str) -> list[str] | None:
        from aiact.evaluation.phase2 import retrieve_key, trio_of
        from aiact.evaluation.protocol import Candidate

        trio = trio_of(Candidate("ref", self.params))
        hit = self.retrieval_cache.get(retrieve_key(trio, question, int(self.params["rerank_max"])))
        return list(hit["ids"]) if hit else None

    def warm_up(self, name: str) -> None:
        if name == "qwen3-0.6b":
            self.matrix(name)
            self._query_vector(name, "échauffement")  # hors mesure de latence

    # -- reranking (Cohere 3.5, même cache que la phase 2c)
    def rerank(self, question: str, window_ids: list[str]) -> dict[str, Any]:
        from aiact.adapters.reranking.bedrock import (
            BEDROCK_RERANKERS,
            BedrockReranker,
            make_client,
        )
        from aiact.domain.models import ScoredChunk
        from aiact.evaluation.phase2 import rerank_key

        def compute() -> dict[str, Any]:
            cloud = self.config.get("cloud", {})
            name = "cohere-rerank-3.5"
            rr = BedrockReranker(
                BEDROCK_RERANKERS[name],
                make_client(self.proto["region"]),
                region=self.proto["region"],
                count=self.count,
                ledger=self.ledger,
                calibration=float(cloud.get("cost_calibration", {}).get(name, 1.0)),
                margin=float(cloud.get("cost_safety_margin", 1.0)),
            )
            scored = [ScoredChunk(self.cmap[i], 0.0) for i in window_ids]
            out = rr.rerank(question, scored, len(scored))
            return {
                "ids": [s.chunk.id for s in out],
                "scores": [s.score for s in out],
                "latency": float(rr.last_latency),
                "cost": float(rr.last_cost),
            }

        return self.retrieval_cache.get_or_compute(
            rerank_key(self.params, question, window_ids), compute
        )


def ranking(run: _StepA, name: str, text: str, best2: Sequence[str]) -> dict[str, Any]:
    """Classement d'un texte par un candidat de l'étape A (embedding, RRF ou union)."""
    if name == "rrf-two-best-embeddings":
        parts = [run.rank(n, text) for n in best2]
        return {
            "ids": rrf_fuse([r["ids"] for r in parts], rrf_k=60, depth=200),
            "latency": sum(r["latency"] for r in parts),
        }
    if name == "union-dense-bm25":
        a, b = run.rank("qwen3-0.6b", text), run.rank("bm25", text)
        return {"ids": alternate_union(a["ids"], b["ids"]), "latency": a["latency"] + b["latency"]}
    return run.rank(name, text)


def run_step_a(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.tracking import MlflowTracker

    check_lock(proto)
    sa = proto["step_A"]
    win = proto["reference"]["window"]
    w_tokens, w_max = int(win["rerank_tokens"]), int(win["rerank_max"])
    budget = int(proto["reference"]["context_budget_tokens"])
    run = _StepA(config, proto)
    questions = [q for q in select_split(load_gold(GOLD_V1_PATH), "dev") if q.in_corpus]

    def window(ids: Sequence[str]) -> list[str]:
        return [c.id for c in token_window([run.cmap[i] for i in ids], w_tokens, w_max)]

    def context(question: str, ids: Sequence[str]) -> tuple[list[str], dict[str, Any]]:
        r = run.rerank(question, window(ids))
        return [c.id for c in token_window([run.cmap[i] for i in r["ids"]], budget, 10**6)], r

    embedders = [c["name"] for c in sa["candidates"] if "embedder" in c]
    ranks: dict[str, dict[str, dict[str, Any]]] = {}
    for name in [*embedders, "bm25"]:
        run.warm_up(name)
        ranks[name] = {q.id: run.rank(name, q.question) for q in questions}

    def score(ids_of: Mapping[str, Sequence[str]]) -> dict[str, dict[str, Any]]:
        out = {}
        for q in questions:
            gold = set(project_units(list(q.units), "article"))
            out[q.id] = {
                "w19k": recall_row(gold, ids_of[q.id], run.cmap, tokens=w_tokens, max_n=w_max),
                "w30k": recall_row(gold, ids_of[q.id], run.cmap, tokens=WINDOW_INFO_TOKENS),
            }
        return out

    per: dict[str, dict[str, dict[str, Any]]] = {}
    lat: dict[str, list[float]] = {}
    for name in embedders:
        per[name] = score({qid: r["ids"] for qid, r in ranks[name].items()})
        lat[name] = [ranks[name][q.id]["latency"] for q in questions]
    best2 = sorted(
        embedders, key=lambda n: -np.mean([v["w19k"]["recall"] for v in per[n].values()])
    )[:2]
    fused = {
        q.id: rrf_fuse([ranks[n][q.id]["ids"] for n in best2], rrf_k=60, depth=w_max)
        for q in questions
    }
    union = {
        q.id: alternate_union(ranks["qwen3-0.6b"][q.id]["ids"], ranks["bm25"][q.id]["ids"])
        for q in questions
    }
    per["rrf-two-best-embeddings"] = score(fused)
    lat["rrf-two-best-embeddings"] = [
        sum(ranks[n][q.id]["latency"] for n in best2) for q in questions
    ]
    per["union-dense-bm25"] = score(union)
    lat["union-dense-bm25"] = [
        ranks["qwen3-0.6b"][q.id]["latency"] + ranks["bm25"][q.id]["latency"] for q in questions
    ]
    ids_by_cand = {n: {qid: r["ids"] for qid, r in ranks[n].items()} for n in embedders}
    ids_by_cand["rrf-two-best-embeddings"] = fused
    ids_by_cand["union-dense-bm25"] = union

    # Référence au LLM (cache de la phase 2c, sans appel) : articles perdus par question.
    ref_ctx = {q.id: context(q.question, ids_by_cand["qwen3-0.6b"][q.id])[0] for q in questions}
    lost_ref = {
        q.id: sorted(
            set(project_units(list(q.units), "article")) - articles_of(ref_ctx[q.id], run.cmap)
        )
        for q in questions
    }

    def rows_of(name: str) -> list[dict[str, Any]]:
        return [
            {"id": q.id, "type": q.type, "lost_ref": lost_ref[q.id], **per[name][q.id]}
            for q in questions
        ]

    names = [c["name"] for c in sa["candidates"]]
    stats_cfg = proto["stats"]["bootstrap"]
    cmp = compare_to_reference(
        {n: [per[n][q.id]["w19k"]["recall"] for q in questions] for n in names},
        sa["reference"],
        alpha=float(proto["stats"]["alpha"]),
        n_resamples=int(stats_cfg["n_resamples"]),
        seed=int(stats_cfg["seed"]),
    )
    decision = decide_adoption(cmp, sa["reference"], min_gain=float(proto["adoption"]["min_gain"]))
    cloud = [n for n in embedders if n != sa["reference"]]
    if decision["winner"] == sa["reference"]:
        tied = sorted((n for n in cloud if cmp[n]["low"] > -0.03), key=lambda n: -cmp[n]["mean"])
        if tied:
            decision["winner"], decision["cloud_tie_rule"] = tied[0], True

    table = {}
    for n in names:
        rows = rows_of(n)
        table[n] = {
            "w19k": summarize(rows, "w19k"),
            "w30k": summarize(rows, "w30k"),
            "lost_recovered_w19k": lost_recovered(rows, "w19k"),
            "latency_pre_rerank": _latency(lat[n]),
            "stats": cmp[n],
        }

    # Au LLM (budget 4 000) : référence et gagnant ; reranking payé pour le gagnant seul.
    at_llm = {}
    for n in dict.fromkeys([sa["reference"], decision["winner"]]):
        ctx_rows, rr_lat = [], []
        for q in questions:
            ctx, r = context(q.question, ids_by_cand[n][q.id])
            gold = set(project_units(list(q.units), "article"))
            row = recall_row(gold, ctx, run.cmap, tokens=budget)
            ctx_rows.append({"id": q.id, "type": q.type, "lost_ref": lost_ref[q.id], "llm": row})
            rr_lat.append(r["latency"])
        at_llm[n] = {
            "llm": summarize(ctx_rows, "llm"),
            "lost_recovered": lost_recovered(ctx_rows, "llm"),
            "latency_rerank": _latency(rr_lat),
            "latency_pre_llm": _latency([a + b for a, b in zip(lat[n], rr_lat, strict=True)]),
        }

    result = {
        "n_questions": len(questions),
        "n_lost_ref": sum(len(v) for v in lost_ref.values()),
        "two_best_embeddings": best2,
        "table": table,
        "decision": decision,
        "at_llm": at_llm,
        "cost_usd_phase_total": run.ledger.total(),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "step_A.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tracker = MlflowTracker.from_config(config)
    for n in names:
        tracker.log_run(
            "phase4_retrieval",
            f"A:{n}",
            params={"step": "A", "candidate": n},
            tags={"split": proto["split"]},
            metrics={
                "article_recall_w19k": table[n]["w19k"]["recall"],
                "article_recall_w30k": table[n]["w30k"]["recall"],
                "complete_w19k": float(table[n]["w19k"]["complete"]),
                "latency_p95_s": table[n]["latency_pre_rerank"]["p95_s"],
            },
            artifacts={"summary.json": table[n]},
        )
    return result


# ------------------------------------------------------------------ étape B : exécution
def _gemma(config: dict[str, Any], proto: dict[str, Any], ledger: Any) -> Any:
    """Gemma 4 31B (bedrock-mantle, Francfort), température 0, réponses en cache."""
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.evaluation import phase3

    p3 = phase3.load_protocol()
    entry = next(e for e in p3["catalog"] if e["name"] == proto["step_B"]["query_llm"])
    settings = {
        "temperature": 0.0,
        "max_tokens": int(proto["step_B"]["query_prompt"]["max_tokens"]),
        "additional_fields": None,
    }
    count = create_token_counter(config["token_counter"])
    llm = phase3.build_llm(entry, ledger=ledger, count=count, **settings)
    return phase3._cached(llm, JsonCache(resolve_cache_root(config), "phase4_llm"), entry, settings)


def query_plan(llm: Any, proto: Mapping[str, Any], question: str) -> dict[str, Any]:
    qp = proto["step_B"]["query_prompt"]
    gen = llm.generate(qp["system"], qp["user"].replace("{question}", question))
    plan = parse_query_plan(gen.text)
    plan["latency"] = float(llm.last_meta.get("latency") or 0.0)
    plan["raw"] = gen.text
    return plan


@dataclass
class Pipeline:
    """Contexte d'une configuration pour une question : `compose(budget)` donne les passages
    remis au LLM ; `reranked` l'ordre du reranker ; `latency` le temps avant le LLM."""

    compose: Callable[[int], list[str]]
    reranked: list[str]
    latency: float


class _StepB:
    def __init__(self, config: dict[str, Any], proto: dict[str, Any]) -> None:
        check_lock(proto)
        a = json.loads((RUN_DIR / "step_A.json").read_text(encoding="utf-8"))
        self.winner, self.best2 = a["decision"]["winner"], a["two_best_embeddings"]
        win = proto["reference"]["window"]
        self.w_tokens, self.w_max = int(win["rerank_tokens"]), int(win["rerank_max"])
        self.proto = proto
        self.run = _StepA(config, proto)
        self.llm = _gemma(config, proto, self.run.ledger)

    def _window(self, ids: Sequence[str]) -> list[str]:
        return _fill(ids, self.run.cmap, self.w_tokens, self.w_max)

    def _balanced(self, ids: Sequence[str]) -> list[str]:
        return balanced_window(ids, self.run.cmap, tokens=self.w_tokens, max_n=self.w_max)

    def _single(self, question: str, win_ids: list[str], t_before: float) -> Pipeline:
        r = self.run.rerank(question, win_ids)
        order = list(r["ids"])
        cmap = self.run.cmap
        return Pipeline(lambda b: _fill(order, cmap, b, 10**6), order, t_before + r["latency"])

    def _routed(
        self, question: str, ids: Sequence[str], acts: Sequence[str], t_before: float
    ) -> Pipeline:
        ranked: dict[str, list[tuple[str, float]]] = {}
        lat = 0.0
        for act in acts:
            r = self.run.rerank(
                question, self._window([i for i in ids if self.run.cmap[i].source == act])
            )
            ranked[act] = list(zip(r["ids"], r["scores"], strict=True))
            lat += r["latency"]
        cmap = self.run.cmap
        scores = {i: sc for pairs in ranked.values() for i, sc in pairs}
        order = sorted(scores, key=lambda i: (-scores[i], i))
        return Pipeline(lambda b: split_budget(ranked, cmap, budget=b), order, t_before + lat)

    def pipelines(self, question: str) -> tuple[dict[str, Pipeline], dict[str, Any]]:
        plan = query_plan(self.llm, self.proto, question)
        base = ranking(self.run, self.winner, question, self.best2)
        extra = [ranking(self.run, self.winner, t, self.best2) for t in plan["queries"]]
        fused = rrf_fuse([base["ids"], *(r["ids"] for r in extra)], rrf_k=60, depth=DEPTH)
        t_base = base["latency"]
        t_fused = plan["latency"] + t_base + sum(r["latency"] for r in extra)
        acts = plan["acts"]
        return {
            "reference": self._single(question, self._window(base["ids"]), t_base),
            "balanced-window": self._single(question, self._balanced(base["ids"]), t_base),
            "gemma-routing": self._routed(question, base["ids"], acts, plan["latency"] + t_base),
            "reformulation": self._single(question, self._window(fused), t_fused),
            "balanced-window+reformulation": self._single(question, self._balanced(fused), t_fused),
            "gemma-routing+reformulation": self._routed(question, fused, acts, t_fused),
        }, plan


def _evaluate(
    proto: Mapping[str, Any],
    rows_by: Mapping[str, list[dict[str, Any]]],
    lat: Mapping[str, list[float]],
    reference: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    stats_cfg = proto["stats"]["bootstrap"]
    cmp = compare_to_reference(
        {n: [r["llm"]["recall"] for r in rows] for n, rows in rows_by.items()},
        reference,
        alpha=float(proto["stats"]["alpha"]),
        n_resamples=int(stats_cfg["n_resamples"]),
        seed=int(stats_cfg["seed"]),
    )
    decision = decide_adoption(cmp, reference, min_gain=float(proto["adoption"]["min_gain"]))
    table = {
        n: {
            "llm": summarize(rows, "llm"),
            "lost_recovered": lost_recovered(rows, "llm"),
            "latency_pre_llm": _latency(lat[n]),
            "stats": cmp[n],
        }
        for n, rows in rows_by.items()
    }
    return table, decision


def _dev_questions() -> list[Any]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split

    return [q for q in select_split(load_gold(GOLD_V1_PATH), "dev") if q.in_corpus]


def _write(name: str, obj: Any) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_step_b(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    sb = _StepB(config, proto)
    budget = int(proto["reference"]["context_budget_tokens"])
    names = ["reference", *(c["name"] for c in proto["step_B"]["candidates"])]
    rows_by: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    lat: dict[str, list[float]] = {n: [] for n in names}
    gemma_rows = []
    for q in _dev_questions():
        gold = set(project_units(list(q.units), "article"))
        pipes, plan = sb.pipelines(q.question)
        gemma_rows.append({"id": q.id, "type": q.type, "acts": plan["acts"],
                           **routing_errors(plan["acts"], {u.split(":")[0] for u in q.units}),
                           "parsed": plan["parsed"], "queries": plan["queries"]})  # fmt: skip
        lost = sorted(gold - articles_of(pipes["reference"].compose(budget), sb.run.cmap))
        for n in names:
            ctx = pipes[n].compose(budget)
            row = recall_row(gold, ctx, sb.run.cmap, tokens=10**6)
            rows_by[n].append({"id": q.id, "type": q.type, "lost_ref": lost, "llm": row})
            lat[n].append(pipes[n].latency)
    table, decision = _evaluate(proto, rows_by, lat, "reference")
    gemma = {
        "n": len(gemma_rows),
        "missed_act": sum(bool(r["missed"]) for r in gemma_rows),
        "extra_act": sum(bool(r["extra"]) for r in gemma_rows),
        "unparsed": sum(not r["parsed"] for r in gemma_rows),
        "missed_by_type": {
            t: sum(bool(r["missed"]) for r in gemma_rows if r["type"] == t) for t in TYPES
        },
        "rows": gemma_rows,
    }
    result = {"step_A_winner": sb.winner, "table": table, "decision": decision,
              "gemma": gemma, "cost_usd_phase_total": sb.run.ledger.total()}  # fmt: skip
    _write("step_B.json", result)
    _log(config, proto, "B", table, _llm_metrics)
    return result


def _llm_metrics(t: Mapping[str, Any]) -> dict[str, float]:
    return {
        "article_recall_llm": t["llm"]["recall"],
        "complete_llm": float(t["llm"]["complete"]),
        "latency_pre_llm_p95_s": t["latency_pre_llm"]["p95_s"],
    }


def _log(
    config: dict[str, Any], proto: dict[str, Any], step: str, table: Mapping[str, Any], metrics: Any
) -> None:
    from aiact.evaluation.tracking import MlflowTracker

    tracker = MlflowTracker.from_config(config)
    for n, t in table.items():
        tracker.log_run(
            "phase4_retrieval", f"{step}:{n}", params={"step": step, "candidate": n},
            tags={"split": proto["split"]}, metrics=metrics(t), artifacts={"summary.json": t},
        )  # fmt: skip


# ------------------------------------------------------------------ exécution parallèle
def parallel_map(fn: Callable[[Any], Any], items: Sequence[Any] | Any) -> list[Any]:
    """Appels réseau en parallèle (threads) ; résultats dans l'ordre des entrées."""
    from concurrent.futures import ThreadPoolExecutor

    items = list(items)
    if len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
        return list(pool.map(fn, items))


class LockedLedger:
    """`CostLedger` protégé par un verrou (vérification + inscription depuis plusieurs threads)."""

    def __init__(self, path: Path, *, limit_usd: float) -> None:
        import threading

        from aiact.adapters.reranking.bedrock import CostLedger

        self._inner = CostLedger(path, limit_usd=limit_usd)
        self._lock = threading.RLock()

    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._inner.rows()

    def total(self) -> float:
        with self._lock:
            return self._inner.total()

    def check(self, usd: float) -> None:
        with self._lock:
            self._inner.check(usd)

    def record(self, model: str, usd: float, queries: int) -> None:
        with self._lock:
            self._inner.record(model, usd, queries)


def routed_reformulation_parallel(sb: _StepB, question: str) -> dict[str, Any]:
    """Routage + reformulation sans cache, en parallèle : appel de Gemma et recherche de la
    question d'origine en même temps, puis embeddings et recherches des requêtes, puis un
    reranking par règlement. Renvoie les passages classés et la durée réelle (horloge)."""
    from aiact.adapters.reranking.bedrock import BEDROCK_RERANKERS, BedrockReranker, make_client
    from aiact.domain.models import ScoredChunk

    run, emb_name = sb.run, sb.winner
    emb, matrix = run._embedder(emb_name), run.matrix(emb_name)
    qp = sb.proto["step_B"]["query_prompt"]
    raw_llm = sb.llm._llm  # sans cache
    cloud = run.config.get("cloud", {})
    region = sb.proto["region"]
    client = make_client(region)

    def rank(text: str) -> list[str]:
        return dense_rank(matrix, emb._encode([text], "query")[0], run.ids, DEPTH)

    def plan() -> dict[str, Any]:
        return parse_query_plan(
            raw_llm.generate(qp["system"], qp["user"].replace("{question}", question)).text
        )

    def rerank(win_ids: list[str]) -> list[tuple[str, float]]:
        name = "cohere-rerank-3.5"
        rr = BedrockReranker(
            BEDROCK_RERANKERS[name], client, region=region, count=run.count, ledger=run.ledger,
            calibration=float(cloud.get("cost_calibration", {}).get(name, 1.0)),
            margin=float(cloud.get("cost_safety_margin", 1.0)),
        )  # fmt: skip
        out = rr.rerank(question, [ScoredChunk(run.cmap[i], 0.0) for i in win_ids], len(win_ids))
        return [(s.chunk.id, s.score) for s in out]

    start = time.perf_counter()
    first = parallel_map(lambda f: f(), [plan, lambda: rank(question)])
    p, base = first[0], first[1]
    extra = parallel_map(rank, p["queries"])
    fused = rrf_fuse([base, *extra], rrf_k=60, depth=DEPTH)
    wins = [sb._window([i for i in fused if run.cmap[i].source == act]) for act in p["acts"]]
    ranked = dict(zip(p["acts"], parallel_map(rerank, wins), strict=True))
    wall = time.perf_counter() - start
    return {"plan": p, "ranked": ranked, "wall": wall}


def compose_ranked(
    ranked: Mapping[str, Sequence[tuple[str, float]]], cmap: Mapping[str, Chunk], budget: int
) -> list[str]:
    if len(ranked) == 1:
        return _fill([i for i, _ in next(iter(ranked.values()))], cmap, budget, 10**6)
    return split_budget(ranked, cmap, budget=budget)


# ------------------------------------------------------------------ étape C : exécution
class _Additions:
    def __init__(self, run: _StepA) -> None:
        from aiact.evaluation.gold import load_unit_texts

        self.cmap = run.cmap
        self.order = [c.id for c in run.chunks]
        self.terms = defined_terms(load_unit_texts())

    def passages_for(self, target: str) -> list[str]:
        return [i for i in self.order if any(units_match(u, target) for u in self.cmap[i].units)]

    def cross(self, base: Sequence[str]) -> list[str]:
        out: list[str] = []
        for i in base:
            c = self.cmap[i]
            article = project_units([c.units[0]], "article")[0] if c.units else ""
            for ref in cross_references(c.text, act=c.source, article=article):
                out += [j for j in self.passages_for(ref) if j not in base]
        return out

    def definitions(self, question: str, base: Sequence[str], reranked: Sequence[str]) -> list[str]:
        out: list[str] = []
        for unit in definition_additions(question, self.terms):
            out += [j for j in self.passages_for(unit)[:1] if j not in base]
        return out + annex_iii_addition(base, reranked, self.cmap)


def run_step_c(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    sc = proto["step_C"]
    b = json.loads((RUN_DIR / "step_B.json").read_text(encoding="utf-8"))
    winner_b = b["decision"]["winner"]
    sb = _StepB(config, proto)
    add = _Additions(sb.run)
    limit = int(sc["additions_max_tokens"])
    budgets = [int(x) for x in sc["budgets"]]
    questions = _dev_questions()
    cache: dict[str, tuple[Pipeline, set[str]]] = {}
    for q in questions:
        cache[q.id] = (
            sb.pipelines(q.question)[0][winner_b],
            set(project_units(list(q.units), "article")),
        )

    def rows(compose: Callable[[Any, Pipeline], list[str]]) -> list[dict[str, Any]]:
        out = []
        for q in questions:
            p, gold = cache[q.id]
            lost = sorted(gold - articles_of(p.compose(budgets[0]), sb.run.cmap))
            row = recall_row(gold, compose(q, p), sb.run.cmap, tokens=10**6)
            out.append({"id": q.id, "type": q.type, "lost_ref": lost, "llm": row})
        return out

    lat = {f"budget-{x}": [cache[q.id][0].latency for q in questions] for x in budgets}
    by_budget = {f"budget-{x}": rows(lambda q, p, x=x: p.compose(x)) for x in budgets}
    t_budget, _ = _evaluate(proto, by_budget, lat, f"budget-{budgets[0]}")
    best = max(t["llm"]["recall"] for t in t_budget.values())
    chosen = min(
        x for x in budgets if t_budget[f"budget-{x}"]["llm"]["recall"] >= best - 0.03 - 1e-9
    )

    def cross(q: Any, p: Pipeline) -> list[str]:
        base = p.compose(chosen)
        return with_additions(base, add_within_budget(add.cross(base), sb.run.cmap, limit=limit),
                              sb.run.cmap, budget=chosen)  # fmt: skip

    def defs(q: Any, p: Pipeline) -> list[str]:
        base = p.compose(chosen)
        extra = add.definitions(q.question, base, p.reranked)
        return with_additions(base, add_within_budget(extra, sb.run.cmap, limit=limit),
                              sb.run.cmap, budget=chosen)  # fmt: skip

    def both(q: Any, p: Pipeline) -> list[str]:
        base = p.compose(chosen)
        extra = [*add.cross(base), *add.definitions(q.question, base, p.reranked)]
        return with_additions(base, add_within_budget(extra, sb.run.cmap, limit=limit),
                              sb.run.cmap, budget=chosen)  # fmt: skip

    ref = f"budget-{chosen}"
    names = [c["name"] for c in sc["candidates"]]
    by_add = {ref: by_budget[ref]} | dict(
        zip(names, [rows(cross), rows(defs), rows(both)], strict=True)
    )
    lat_add = {n: lat[ref] for n in by_add}
    t_add, decision = _evaluate(proto, by_add, lat_add, ref)
    result = {
        "step_B_winner": winner_b,
        "budgets": t_budget,
        "chosen_budget": chosen,
        "additions": t_add,
        "decision": decision,
        "cost_usd_phase_total": sb.run.ledger.total(),
    }
    _write("step_C.json", result)
    _log(
        config,
        proto,
        "C",
        {**t_budget, **{n: t for n, t in t_add.items() if n != ref}},
        _llm_metrics,
    )
    return result


# ------------------------------------------------------------------ étape D (amendement n° 1)
AMENDMENT_PATH = AI_SYSTEM_ROOT / "config" / "phase4_amendment_1.yaml"


class _Answerer:
    """Gemma 4 31B, prompt A_libre de la phase 3, même cache que la phase 3 (namespace llm)."""

    def __init__(self, config: dict[str, Any], ledger: Any) -> None:
        from aiact.adapters.tokens.tiktoken_counter import create_token_counter
        from aiact.cache import JsonCache, resolve_cache_root
        from aiact.evaluation import phase3

        self.p3 = phase3.load_protocol()
        entry = next(e for e in self.p3["catalog"] if e["name"] == "gemma-4-31b")
        cand = next(c for c in self.p3["candidates"] if c["name"] == "gemma-4-31b")
        gen = self.p3["generation"]
        settings = {
            "temperature": gen["temperature"],
            "max_tokens": int(gen["max_tokens"]),
            "additional_fields": cand.get("additional_fields") or None,
        }
        count = create_token_counter(config["token_counter"])
        llm = phase3.build_llm(entry, ledger=ledger, count=count, **settings)
        self.llm = phase3._cached(
            llm, JsonCache(resolve_cache_root(config), "llm"), entry, settings
        )
        self.system = self.p3["prompts"]["A_libre"]["system"]

    def answer(self, q: Any, chunks: Sequence[Chunk]) -> dict[str, Any]:
        from aiact.evaluation.phase3 import build_user_prompt, score_answer
        from aiact.evaluation.phase3_decision import fallback_score

        passages = [{"id": c.id, "text": c.text, "source": c.source, "n_tokens": c.n_tokens,
                     "units": list(c.units)} for c in chunks]  # fmt: skip
        user = build_user_prompt(self.p3["user_template"], q.question, list(chunks))
        gen = self.llm.generate(self.system, user)
        meta = dict(self.llm.last_meta)
        weights = {k: float(v) for k, v in self.p3["composite"].items()}
        m = score_answer(
            gen.text, passages, units=q.units, qtype=q.type, expected_risk=q.expected_risk,
            judge=None, refusal_sentence=self.p3["refusal_sentence"], weights=weights,
        )  # fmt: skip
        m["fallback"] = fallback_score(m, in_corpus=bool(q.units), qtype=q.type)
        return {
            "question_id": q.id, "type": q.type, "answer": gen.text,
            "expected_risk": list(q.expected_risk), "metrics": m,
            "latency": float(meta.get("latency") or 0.0), "cost": float(meta.get("cost") or 0.0),
            "stop_reason": meta.get("stop_reason"), "cache_hit": self.llm.last_hit,
            "input_tokens": gen.input_tokens, "output_tokens": gen.output_tokens,
        }  # fmt: skip


def finalist_context(sb: _StepB, q: Any, name: str) -> tuple[list[str], float]:
    """Passages remis au LLM et temps avant le LLM (séquentiel) d'un finaliste."""
    if name == "reference":
        r = ranking(sb.run, "qwen3-0.6b", q.question, sb.best2)
        p = sb._single(q.question, sb._window(r["ids"]), r["latency"])
        return p.compose(4000), p.latency
    pipes, _ = sb.pipelines(q.question)
    budget = 12000 if name.endswith("12000") else 4000
    key = "reference" if name.startswith("cohere-12000") else "gemma-routing+reformulation"
    return pipes[key].compose(budget), pipes[key].latency


def _finalist_contexts(sb: _StepB, q: Any) -> dict[str, tuple[list[str], float]]:
    names = ["reference", "cohere-12000", "cohere-routing-reformulation-4000",
             "cohere-routing-reformulation-12000"]  # fmt: skip
    return {n: finalist_context(sb, q, n) for n in names}


def decide_d(
    finalists: Sequence[Mapping[str, Any]], summary: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Règle de l'amendement n° 1 : éliminations, meilleur rappel, puis le plus simple
    (moins d'appels au LLM, puis plus petit budget) à moins de 0,03 du meilleur."""
    eliminated = {n: s["eliminated_by"] for n, s in summary.items() if s["eliminated_by"]}
    left = [f for f in finalists if f["name"] not in eliminated]
    if not left:
        return {"winner": None, "eliminated": eliminated}
    best = max(summary[f["name"]]["recall"] for f in left)
    near = [f for f in left if summary[f["name"]]["recall"] >= best - 0.03 + 1e-9]
    winner = min(near, key=lambda f: (summary[f["name"]]["llm_calls"], int(f["budget"])))["name"]
    return {"winner": winner, "eliminated": eliminated, "best_recall": best,
            "within_0_03": [f["name"] for f in near]}  # fmt: skip


def run_step_d(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.phase3_decision import check_guardrails, pair_metrics

    amend = load_protocol(AMENDMENT_PATH)
    sb = _StepB(config, proto)
    ans = _Answerer(config, sb.run.ledger)
    questions = select_split(load_gold(GOLD_V1_PATH), "dev")
    finalists = amend["finalists"]
    names = [f["name"] for f in finalists]
    par_cache = sb.run.cache
    rows: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    identical = {4000: 0, 12000: 0}
    for q in questions:
        ctxs = _finalist_contexts(sb, q)
        par = par_cache.get_or_compute(
            {"stage": "phase4_parallel_routing", "question": q.question},
            lambda q=q: routed_reformulation_parallel(sb, q.question),
        )
        par_ranked = {a: [tuple(x) for x in v] for a, v in par["ranked"].items()}
        for b in identical:
            same = (
                compose_ranked(par_ranked, sb.run.cmap, b)
                == ctxs[f"cohere-routing-reformulation-{b}"][0]
            )
            identical[b] += same
        gold = set(project_units(list(q.units), "article"))
        for f in finalists:
            ids, pre = ctxs[f["name"]]
            if f["query"] != "question":
                pre = float(par["wall"])  # exécution parallèle, mesurée sans cache
            r = ans.answer(q, [sb.run.cmap[i] for i in ids])
            r["pre_llm"] = pre
            r["total_latency"] = pre + r["latency"]
            r["recall"] = recall_row(gold, ids, sb.run.cmap, tokens=10**6) if gold else None
            r["context_tokens"] = sum(sb.run.cmap[i].n_tokens for i in ids)
            rows[f["name"]].append(r)

    stats_cfg = proto["stats"]["bootstrap"]
    cmp = compare_to_reference(
        {n: [r["metrics"]["fallback"] for r in rows[n]] for n in names}, "reference",
        alpha=float(proto["stats"]["alpha"]), n_resamples=int(stats_cfg["n_resamples"]),
        seed=int(stats_cfg["seed"]),
    )  # fmt: skip
    rec_rows = {
        n: [{"type": r["type"], "lost_ref": [], "llm": r["recall"]} for r in rows[n] if r["recall"]]
        for n in names
    }
    rec_cmp = compare_to_reference(
        {n: [x["llm"]["recall"] for x in rec_rows[n]] for n in names}, "reference",
        alpha=float(proto["stats"]["alpha"]), n_resamples=int(stats_cfg["n_resamples"]),
        seed=int(stats_cfg["seed"]),
    )  # fmt: skip
    lim = proto["step_D"]["latency_max_s"]
    summary = {}
    for f in finalists:
        n = f["name"]
        pm = pair_metrics(
            rows[n], n_resamples=int(stats_cfg["n_resamples"]), seed=int(stats_cfg["seed"])
        )
        viol, flags = check_guardrails(pm, proto["step_D"]["guardrails"])
        total = [r["total_latency"] for r in rows[n]]
        pre = [r["pre_llm"] for r in rows[n]]
        lat = {
            "total": _latency(total),
            "pre_llm": _latency(pre),
            "answer": _latency([r["latency"] for r in rows[n]]),
        }
        why = []
        if cmp[n]["significant"] and cmp[n]["diff"] < 0:
            why.append("score_drop")
        why += viol
        if lat["total"]["median_s"] > lim["median"] or lat["total"]["p95_s"] > lim["p95"]:
            why.append("latency")
        rec = summarize(rec_rows[n], "llm")
        summary[n] = {
            "recall": rec["recall"], "complete": rec["complete"], "recall_by_type": rec["by_type"],
            "recall_stats": rec_cmp[n], "score": cmp[n], "guardrails": pm, "violations": viol,
            "flags": flags, "latency": lat, "eliminated_by": why,
            "llm_calls": 1 if f["query"] == "question" else 2,
            "context_tokens_median": float(np.median([r["context_tokens"] for r in rows[n]])),
            "answer_cost_per_1000": pm["cost_per_1000"],
        }  # fmt: skip
    decision = decide_d(finalists, summary)
    result = {
        "summary": summary,
        "decision": decision,
        "parallel_identical": identical,
        "n_questions": len(questions),
        "cost_usd_phase_total": sb.run.ledger.total(),
    }
    _write("step_D.json", result)
    _write("step_D_answers.json", rows)
    _log(config, proto, "D", summary, lambda t: {
        "score": t["score"]["mean"], "article_recall_llm": t["recall"],
        "latency_total_p95_s": t["latency"]["total"]["p95_s"]})  # fmt: skip
    return result


def run_confirmation(
    config: dict[str, Any], proto: dict[str, Any], questions: Sequence[Any], winner: str
) -> dict[str, Any]:
    """Gagnant de D contre la référence sur un jeu de questions (règle du protocole)."""
    from aiact.evaluation.phase3_decision import check_guardrails, pair_metrics

    amend = load_protocol(AMENDMENT_PATH)
    fin = {f["name"]: f for f in amend["finalists"]}
    sb = _StepB(config, proto)
    ans = _Answerer(config, sb.run.ledger)
    names = ["reference", winner]
    rows: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    for q in questions:
        gold = set(project_units(list(q.units), "article"))
        par = None
        if fin[winner]["query"] != "question":
            par = sb.run.cache.get_or_compute(
                {"stage": "phase4_parallel_routing", "question": q.question},
                lambda q=q: routed_reformulation_parallel(sb, q.question),
            )
        for n in names:
            ids, pre = finalist_context(sb, q, n)
            if par is not None and n == winner:
                pre = float(par["wall"])
            r = ans.answer(q, [sb.run.cmap[i] for i in ids])
            r.update(pre_llm=pre, total_latency=pre + r["latency"],
                     recall=recall_row(gold, ids, sb.run.cmap, tokens=10**6))  # fmt: skip
            rows[n].append(r)
    stats_cfg = proto["stats"]["bootstrap"]
    kw = {"alpha": float(proto["stats"]["alpha"]), "n_resamples": int(stats_cfg["n_resamples"]),
          "seed": int(stats_cfg["seed"])}  # fmt: skip
    score = compare_to_reference(
        {n: [r["metrics"]["fallback"] for r in rows[n]] for n in names}, "reference", **kw
    )
    rec = compare_to_reference(
        {n: [r["recall"]["recall"] for r in rows[n]] for n in names}, "reference", **kw
    )
    out: dict[str, Any] = {"n": len(questions), "winner": winner, "solutions": {}}
    for n in names:
        pm = pair_metrics(rows[n], n_resamples=kw["n_resamples"], seed=kw["seed"])
        viol, flags = check_guardrails(pm, proto["step_D"]["guardrails"])
        rr = summarize([{"type": r["type"], "llm": r["recall"]} for r in rows[n]], "llm")
        score_by_type = {
            t: float(np.mean([r["metrics"]["fallback"] for r in rows[n] if r["type"] == t]))
            for t in TYPES if any(r["type"] == t for r in rows[n])
        }  # fmt: skip
        out["solutions"][n] = {
            "recall": rr, "recall_stats": rec[n], "score": score[n], "score_by_type": score_by_type,
            "guardrails": pm, "violations": viol, "flags": flags,
            "latency": {"total": _latency([r["total_latency"] for r in rows[n]]),
                        "pre_llm": _latency([r["pre_llm"] for r in rows[n]])},
        }  # fmt: skip
    w = out["solutions"][winner]
    drop = w["score"]["significant"] and w["score"]["diff"] < 0
    confirmed = w["recall_stats"]["diff"] >= 0.03 - 1e-9 and not drop and not w["violations"]
    out["confirmed"] = bool(confirmed)
    out["rows"] = rows
    return out


def run_step_confirm(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """Une seule fois : charge le jeu de confirmation (usage journalisé) et compare."""
    from aiact.evaluation.confirmation import load_confirmation

    d = json.loads((RUN_DIR / "step_D.json").read_text(encoding="utf-8"))
    winner = d["decision"]["winner"]
    if winner in (None, "reference"):
        result = {
            "winner": winner,
            "confirmed": None,
            "note": "rien à confirmer ; jeu non consommé",
        }
        _write("confirmation.json", result)
        return result
    questions = load_confirmation(
        purpose=f"T-28 étape D : confirmation de {winner} contre la référence"
    )
    result = run_confirmation(config, proto, questions, winner)
    _write("confirmation_answers.json", result.pop("rows"))
    _write("confirmation.json", result)
    return result


# ------------------------------------------------------------------ ADR-004 : premier mot
def measure_first_token(
    config: dict[str, Any], proto: dict[str, Any], n: int = 20
) -> dict[str, Any]:
    """Solution 2 sans cache (embedding Cohere, recherche, Cohere Rerank, 12 000 tokens) puis
    Gemma prompt A en streaming : temps jusqu'au premier texte et jusqu'à la réponse complète,
    sur `n` questions de dev tirées au sort (graine 2026)."""
    import random

    from aiact.adapters.reranking.bedrock import BEDROCK_RERANKERS, BedrockReranker, make_client
    from aiact.domain.models import ScoredChunk
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.phase3 import build_user_prompt

    sb = _StepB(config, proto)
    run = sb.run
    ans = _Answerer(config, run.ledger)
    gemma = ans.llm._llm  # sans cache
    emb, matrix = run._embedder("cohere-embed-v4"), run.matrix("cohere-embed-v4")
    region = proto["region"]
    cloud = config.get("cloud", {})
    client = make_client(region)
    dev = select_split(load_gold(GOLD_V1_PATH), "dev")
    sample = random.Random(2026).sample(dev, n)
    rows = []
    for q in sample:
        start = time.perf_counter()
        ids = dense_rank(matrix, emb._encode([q.question], "query")[0], run.ids, DEPTH)
        rr = BedrockReranker(
            BEDROCK_RERANKERS["cohere-rerank-3.5"], client, region=region, count=run.count,
            ledger=run.ledger,
            calibration=float(cloud.get("cost_calibration", {}).get("cohere-rerank-3.5", 1.0)),
            margin=float(cloud.get("cost_safety_margin", 1.0)),
        )  # fmt: skip
        win = sb._window(ids)
        out = rr.rerank(q.question, [ScoredChunk(run.cmap[i], 0.0) for i in win], len(win))
        ctx = _fill([s.chunk.id for s in out], run.cmap, 12000, 10**6)
        pre = time.perf_counter() - start
        user = build_user_prompt(ans.p3["user_template"], q.question, [run.cmap[i] for i in ctx])
        gemma.generate_stream(ans.system, user)
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "pre_llm": pre,
                "first_token": pre + gemma.last_first_token,
                "total": pre + gemma.last_latency,
                "gemma_first_token": gemma.last_first_token,
                "stop": gemma.last_stop_reason,
                "retries": gemma.last_stream_retries,
            }
        )
    result = {
        "n": n,
        "first_token": _latency([r["first_token"] for r in rows]),
        "total": _latency([r["total"] for r in rows]),
        "pre_llm": _latency([r["pre_llm"] for r in rows]),
        "gemma_first_token": _latency([r["gemma_first_token"] for r in rows]),
        "rows": rows,
        "cost_usd_phase_total": run.ledger.total(),
    }
    _write("first_token.json", result)
    return result


def index_cohere(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """ADR-004 : charge les passages et les vecteurs Cohere Embed v4 (cache) dans pgvector,
    index `paragraph_header__cohere-embed-v4` ; les autres index (Qwen3) ne sont pas touchés."""
    import psycopg

    from aiact.adapters.storage.pgvector import PgVectorStore

    run = _StepA(config, proto)
    vectors = run.matrix("cohere-embed-v4")
    ref = proto["reference"]
    name = f"{ref['chunking']}__cohere-embed-v4"
    with psycopg.connect(config["database"]["url"], autocommit=True) as conn:
        store = PgVectorStore(conn, name)
        if store.count() != len(run.chunks):
            store.add(run.chunks, [v for v in vectors])
        with conn.cursor() as cur:
            cur.execute("SELECT index_name, count(*) FROM chunks GROUP BY index_name ORDER BY 1")
            counts = {n: c for n, c in cur.fetchall()}
    return {"index": name, "dim": int(vectors.shape[1]), "counts": counts}


def main(argv: list[str] | None = None) -> int:
    import argparse

    from aiact.config import load_config

    parser = argparse.ArgumentParser(description="Phase 4 (T-28) : améliorer la recherche")
    parser.add_argument("step", choices=["A", "B", "C", "D", "confirm", "ttft", "index"])
    args = parser.parse_args(argv)
    run = {
        "A": run_step_a,
        "B": run_step_b,
        "C": run_step_c,
        "D": run_step_d,
        "confirm": run_step_confirm,
        "ttft": measure_first_token,
        "index": index_cohere,
    }[args.step]
    result = run(load_config(), load_protocol())
    print(json.dumps(result.get("decision", result), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
