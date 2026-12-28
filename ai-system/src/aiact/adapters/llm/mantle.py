"""Adaptateur LLM Amazon Bedrock, point d'accès `bedrock-mantle` (API compatible OpenAI).

Pour les modèles servis seulement par bedrock-mantle (ex. Gemma 4 31B à Francfort). Même
contrat que `BedrockLLM` : coût réel sur l'usage, pire cas vérifié avant l'appel, quota
(HTTP 429) attendu et réessayé sans être facturé, réponse coupée signalée, tokens de
raisonnement relevés. Requêtes signées SigV4 avec les identifiants AWS locaux ; point
d'accès régional (jamais global).
"""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from aiact.adapters.llm.bedrock import INPUT_TOKEN_MARGIN, MAX_THROTTLE_RETRIES, BedrockLLM
from aiact.domain.models import Generation

Transport = Callable[[str, bytes], tuple[int, bytes]]


class MantleHTTPError(RuntimeError):
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(f"bedrock-mantle : HTTP {status} : {body[:300]!r}")
        self.status = status


def mantle_url(region: str) -> str:
    return f"https://bedrock-mantle.{region}.api.aws/openai/v1/chat/completions"


def make_transport(region: str, timeout: float = 120.0) -> Transport:
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    credentials = boto3.Session().get_credentials()

    def post(url: str, body: bytes) -> tuple[int, bytes]:
        req = AWSRequest(
            method="POST", url=url, data=body, headers={"Content-Type": "application/json"}
        )
        SigV4Auth(credentials, "bedrock-mantle", region).add_auth(req)
        request = urllib.request.Request(url, data=body, headers=dict(req.headers))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    return post


class MantleLLM(BedrockLLM):
    def __init__(self, spec: Any, transport: Transport, **kwargs: Any) -> None:
        super().__init__(spec, client=None, **kwargs)  # type: ignore[arg-type]
        self.transport = transport

    def generate(self, system: str, prompt: str) -> Generation:
        body: dict[str, Any] = {"model": self.spec.model_id, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        body.update(self.additional_fields or {})
        if self.ledger is not None:
            worst_in = int(self.count(system + "\n\n" + prompt) * INPUT_TOKEN_MARGIN) + 50
            self.ledger.check(self.cost(worst_in, self.max_tokens))
        data = self._post(json.dumps(body).encode("utf-8"))
        usage = data.get("usage", {})
        n_in, n_out = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        details = usage.get("completion_tokens_details") or {}
        self.last_reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        self.last_cost = self.cost(n_in, n_out)
        if self.ledger is not None:
            self.ledger.record(self.spec.name, self.last_cost, 0)
        choice = data["choices"][0]
        finish = choice.get("finish_reason")
        self.last_stop_reason = "max_tokens" if finish == "length" else finish
        text = (choice["message"].get("content") or "").strip()
        return Generation(
            text=text, model=self.spec.model_id, input_tokens=n_in, output_tokens=n_out
        )

    def _post(self, body: bytes) -> dict[str, Any]:
        url = mantle_url(self.spec.region)
        for attempt in range(MAX_THROTTLE_RETRIES + 1):
            start = time.perf_counter()
            status, raw = self.transport(url, body)
            if status == 429 and attempt < MAX_THROTTLE_RETRIES:
                self.sleep(min(2.0 * 2**attempt, 60.0))
                continue
            if status != 200:
                raise MantleHTTPError(status, raw)
            self.last_latency = time.perf_counter() - start
            return json.loads(raw)
        raise AssertionError("inaccessible")
