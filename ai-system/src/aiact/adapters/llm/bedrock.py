"""Adaptateur LLM Amazon Bedrock (API Converse), derrière le port `LLM`.

- Un seul format d'appel pour Mistral, Amazon Nova, Claude et le juge : l'API Converse.
- Coût réel calculé sur l'usage renvoyé par Bedrock (tokens d'entrée et de sortie), inscrit
  au registre de coûts ; avant l'appel, le registre vérifie le pire cas (entrée estimée avec
  une marge, sortie au maximum de `max_tokens`) : rien n'est envoyé si le plafond serait
  dépassé.
- Quota dépassé (ThrottlingException) : attente puis nouvel essai, ni facturé ni compté ;
  nouveaux essais de botocore désactivés.
- Les blocs de raisonnement (modèles « reasoning ») sont ignorés : seul le texte compte.
- Identifiants AWS : configuration locale ou rôle IAM, jamais dans le code.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from aiact.adapters.reranking.bedrock import CostLedger
from aiact.domain.models import Generation

MAX_THROTTLE_RETRIES = 8
# Le tokenizer du modèle compte plus de tokens qu'o200k en français : marge du pire cas.
INPUT_TOKEN_MARGIN = 1.5


@dataclass(frozen=True)
class LLMSpec:
    name: str
    model_id: str  # identifiant du modèle ou du profil d'inférence (eu.…)
    region: str
    input_per_mtok: float  # USD par million de tokens d'entrée
    output_per_mtok: float  # USD par million de tokens de sortie


class ConverseClient(Protocol):
    def converse(self, **kwargs: Any) -> dict[str, Any]: ...


def make_client(region: str) -> ConverseClient:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=Config(retries={"max_attempts": 1, "mode": "standard"}),
    )


class BedrockLLM:
    def __init__(
        self,
        spec: LLMSpec,
        client: ConverseClient,
        *,
        count: Callable[[str], int],
        ledger: CostLedger | None = None,
        max_tokens: int = 800,
        temperature: float | None = 0.0,
        system_in_user: bool = False,
        additional_fields: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.spec = spec
        self.client = client
        self.count = count
        self.ledger = ledger
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_in_user = system_in_user  # modèles sans prompt système dans Converse
        # champs propres au modèle, ex. {"thinking": {"type": "disabled"}} (Claude)
        self.additional_fields = additional_fields
        self.sleep = sleep
        self.last_cost = 0.0
        self.last_latency = 0.0
        self.last_stop_reason: str | None = None
        self.last_reasoning_tokens = 0  # Converse : estimé sur le texte de raisonnement

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.spec.input_per_mtok + output_tokens * self.spec.output_per_mtok
        ) / 1e6

    def generate(self, system: str, prompt: str) -> Generation:
        if self.system_in_user:
            request: dict[str, Any] = {"messages": [_user(f"{system}\n\n{prompt}")]}
        else:
            request = {"system": [{"text": system}], "messages": [_user(prompt)]}
        request["modelId"] = self.spec.model_id
        request["inferenceConfig"] = {"maxTokens": self.max_tokens}
        if self.temperature is not None:  # None : modèle qui refuse le réglage
            request["inferenceConfig"]["temperature"] = self.temperature
        if self.additional_fields:
            request["additionalModelRequestFields"] = self.additional_fields
        if self.ledger is not None:
            worst_in = int(self.count(system + "\n\n" + prompt) * INPUT_TOKEN_MARGIN) + 50
            self.ledger.check(self.cost(worst_in, self.max_tokens))
        response = self._call(request)
        usage = response.get("usage", {})
        n_in, n_out = int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0))
        self.last_cost = self.cost(n_in, n_out)
        if self.ledger is not None:
            self.ledger.record(self.spec.name, self.last_cost, 0)
        self.last_stop_reason = response.get("stopReason")
        blocks = response["output"]["message"]["content"]
        reasoning = "".join(
            b["reasoningContent"].get("reasoningText", {}).get("text", "")
            for b in blocks
            if "reasoningContent" in b
        )
        self.last_reasoning_tokens = self.count(reasoning) if reasoning else 0
        text = "".join(b["text"] for b in blocks if "text" in b).strip()
        return Generation(
            text=text, model=self.spec.model_id, input_tokens=n_in, output_tokens=n_out
        )

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        from botocore.exceptions import ClientError

        for attempt in range(MAX_THROTTLE_RETRIES + 1):
            start = time.perf_counter()
            try:
                response = self.client.converse(**request)
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code == "ThrottlingException" and attempt < MAX_THROTTLE_RETRIES:
                    self.sleep(min(2.0 * 2**attempt, 60.0))
                    continue
                raise
            self.last_latency = time.perf_counter() - start
            return response
        raise AssertionError("inaccessible")


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"text": text}]}
