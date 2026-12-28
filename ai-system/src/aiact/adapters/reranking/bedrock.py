"""Rerankers cloud via l'API Rerank d'Amazon Bedrock (`bedrock-agent-runtime`), phase 2c.

Modèles (fournis par l'utilisateur), région eu-central-1 : cohere.rerank-v3-5:0 et
amazon.rerank-v1:0. Le client boto3 lit les identifiants dans la configuration AWS locale ;
ils ne passent jamais par ce code.

Coût : Bedrock facture par requête, une requête couvrant jusqu'à 100 morceaux de passage.
L'estimation brute est multipliée par un facteur d'étalonnage mesuré sur CloudWatch
(config `cloud.cost_calibration`), puis par une marge de sécurité pour la provision.
L'estimation est prudente : un passage compte pour ceil((requête + passage) / 500) morceaux
(tokens o200k), et le total est arrondi à la centaine supérieure. Le coût réel est celui de
la facture AWS (métrique CloudWatch SearchUnits). Le registre `CostLedger` refuse un appel
qui ferait dépasser le budget, AVANT l'appel.
"""

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from aiact.domain.models import ScoredChunk

CHUNK_TOKENS = 500  # estimation prudente du découpage facturé
CHUNKS_PER_QUERY = 100
MAX_THROTTLE_RETRIES = 8


@dataclass(frozen=True)
class BedrockRerankerSpec:
    name: str
    model_id: str
    price_per_1000: float  # USD pour 1000 requêtes (tarif public, vérifié le 2026-12-26)


BEDROCK_RERANKERS: dict[str, BedrockRerankerSpec] = {
    s.name: s
    for s in (
        BedrockRerankerSpec("cohere-rerank-3.5", "cohere.rerank-v3-5:0", 2.0),
        BedrockRerankerSpec("amazon-rerank-1.0", "amazon.rerank-v1:0", 1.0),
    )
}


class BudgetExceededError(RuntimeError):
    pass


class CostLedger:
    """Registre JSONL des coûts estimés, avec un plafond qui s'applique avant chaque appel."""

    def __init__(self, path: Path, *, limit_usd: float) -> None:
        self.path = path
        self.limit_usd = limit_usd

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def total(self) -> float:
        return sum(float(r["usd"]) for r in self.rows())

    def check(self, usd: float) -> None:
        if self.total() + usd > self.limit_usd + 1e-12:
            raise BudgetExceededError(
                f"budget de {self.limit_usd:.2f} $ atteint ({self.total():.4f} $ dépensés, "
                f"appel estimé à {usd:.4f} $) : demander l'accord de l'utilisateur"
            )

    def record(self, model: str, usd: float, queries: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "model": model,
                        "usd": usd,
                        "queries": queries,
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                + "\n"
            )


def estimate_queries(doc_tokens: Sequence[int], *, query_tokens: int) -> int:
    chunks = sum(math.ceil((query_tokens + n) / CHUNK_TOKENS) for n in doc_tokens)
    return max(1, math.ceil(chunks / CHUNKS_PER_QUERY))


def calibration_factors(
    ledger: Sequence[Mapping[str, Any]], billed_units: Mapping[str, float]
) -> dict[str, float]:
    """Facteur réel / estimé par modèle : unités facturées (CloudWatch SearchUnits) sur la
    même période que les requêtes estimées du registre."""
    estimated: dict[str, float] = {}
    for row in ledger:
        estimated[row["model"]] = estimated.get(row["model"], 0.0) + float(row["queries"])
    return {m: billed_units[m] / estimated[m] for m in billed_units if estimated.get(m)}


def billed_search_units(region: str, model_id: str, start: Any, end: Any) -> float:
    """Unités facturées (métrique CloudWatch AWS/Bedrock SearchUnits) pour un modèle."""
    import boto3

    cw = boto3.client("cloudwatch", region_name=region)
    arn = f"arn:aws:bedrock:{region}::foundation-model/{model_id}"
    r = cw.get_metric_statistics(
        Namespace="AWS/Bedrock",
        MetricName="SearchUnits",
        Dimensions=[{"Name": "ModelId", "Value": arn}],
        StartTime=start,
        EndTime=end,
        Period=int((end - start).total_seconds()) // 60 * 60 or 60,
        Statistics=["Sum"],
    )
    return float(sum(p["Sum"] for p in r["Datapoints"]))


class RerankClient(Protocol):
    def rerank(self, **kwargs: Any) -> dict[str, Any]: ...


def make_client(region: str) -> RerankClient:
    import boto3
    from botocore.config import Config

    # Pas de nouvel essai caché dans botocore : l'adaptateur gère le quota lui-même, hors
    # chronométrage (sinon les attentes gonfleraient la latence mesurée).
    return boto3.client(
        "bedrock-agent-runtime",
        region_name=region,
        config=Config(retries={"max_attempts": 1, "mode": "standard"}),
    )


class BedrockReranker:
    """Port `Reranker`."""

    def __init__(
        self,
        spec: BedrockRerankerSpec,
        client: RerankClient,
        *,
        region: str,
        count: Callable[[str], int],
        ledger: CostLedger | None = None,
        sleep: Callable[[float], None] = time.sleep,
        calibration: float = 1.0,
        margin: float = 1.0,
    ) -> None:
        """`calibration` : coût réel / coût estimé, mesuré sur CloudWatch (SearchUnits) ;
        `margin` : marge de sécurité appliquée à la provision du registre (blocage avant le
        plafond réel)."""
        self.spec = spec
        self.client = client
        self.arn = f"arn:aws:bedrock:{region}::foundation-model/{spec.model_id}"
        self.count = count
        self.ledger = ledger
        self.sleep = sleep
        self.calibration = calibration
        self.margin = margin
        self.last_cost = 0.0
        self.last_queries = 0
        self.last_latency = 0.0  # durée des appels réussis seulement (attentes exclues)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        self.last_cost, self.last_queries = 0.0, 0
        if not texts:
            return []
        queries = estimate_queries([self.count(t) for t in texts], query_tokens=self.count(query))
        expected = queries * self.spec.price_per_1000 / 1000 * self.calibration
        usd = expected * self.margin  # provision inscrite au registre
        if self.ledger is not None:
            self.ledger.check(usd)
        request: dict[str, Any] = {
            "queries": [{"type": "TEXT", "textQuery": {"text": query}}],
            "sources": [
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": t}},
                }
                for t in texts
            ],
            "rerankingConfiguration": {
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": len(texts),
                    "modelConfiguration": {"modelArn": self.arn},
                },
            },
        }
        values: dict[int, float] = {}
        token: str | None = None
        self.last_latency = 0.0
        while True:
            response, seconds = self._call(request, token, usd, queries)
            self.last_latency += seconds
            for r in response["results"]:
                values[int(r["index"])] = float(r["relevanceScore"])
            token = response.get("nextToken")
            if not token:
                break
        self.last_cost, self.last_queries = expected, queries
        if len(values) != len(texts):
            raise RuntimeError(
                f"{self.spec.name} : {len(values)} scores pour {len(texts)} passages"
            )
        return [values[i] for i in range(len(texts))]

    def _call(
        self, request: dict[str, Any], token: str | None, usd: float, queries: int
    ) -> tuple[dict[str, Any], float]:
        """Un appel ; quota dépassé (ThrottlingException) -> attente puis nouvel essai, ni
        facturé ni chronométré. Toute autre erreur remonte (et compte au registre)."""
        from botocore.exceptions import ClientError

        extra = {"nextToken": token} if token else {}
        for attempt in range(MAX_THROTTLE_RETRIES + 1):
            start = time.perf_counter()
            try:
                response = self.client.rerank(**request, **extra)
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code == "ThrottlingException" and attempt < MAX_THROTTLE_RETRIES:
                    self.sleep(min(2.0 * 2**attempt, 60.0))
                    continue
                if self.ledger is not None and code != "ThrottlingException":
                    self.ledger.record(self.spec.name, usd, queries)
                raise
            seconds = time.perf_counter() - start
            if self.ledger is not None and token is None:
                self.ledger.record(self.spec.name, usd, queries)
            return response, seconds
        raise AssertionError("inaccessible")

    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        values = self.scores(query, [s.chunk.text for s in chunks])
        order = sorted(range(len(chunks)), key=lambda i: (-values[i], i))
        return [ScoredChunk(chunks[i].chunk, values[i]) for i in order[:top_n]]
