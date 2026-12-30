"""Adaptateur LLM Amazon Bedrock, point d'accès `bedrock-mantle` (API compatible OpenAI).

Pour les modèles servis seulement par bedrock-mantle (ex. Gemma 4 31B à Francfort). Même
contrat que `BedrockLLM` : coût réel sur l'usage, pire cas vérifié avant l'appel, quota
(HTTP 429) attendu et réessayé sans être facturé, réponse coupée signalée, tokens de
raisonnement relevés. Requêtes signées SigV4 avec les identifiants AWS locaux ; point
d'accès régional (jamais global).
"""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

from aiact.adapters.llm.bedrock import INPUT_TOKEN_MARGIN, MAX_THROTTLE_RETRIES, BedrockLLM
from aiact.domain.models import Generation

Transport = Callable[[str, bytes], tuple[int, bytes]]
MAX_STREAM_RETRIES = 2


class MantleHTTPError(RuntimeError):
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(f"bedrock-mantle : HTTP {status} : {body[:300]!r}")
        self.status = status


StreamTransport = Callable[[str, bytes], Iterator[bytes]]


def parse_sse(lines: Iterator[bytes]) -> Iterator[dict[str, Any]]:
    """Événements d'un flux SSE de chat/completions : {"content", "finish", "usage"}."""
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        data = json.loads(payload)
        event: dict[str, Any] = {}
        if data.get("service_tier"):
            event["service_tier"] = data["service_tier"]
        if data.get("usage"):
            event["usage"] = data["usage"]
        for choice in data.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if content:
                event["content"] = content
            if choice.get("finish_reason"):
                event["finish"] = choice["finish_reason"]
        if event:
            yield event


def make_stream_transport(region: str, timeout: float = 120.0) -> StreamTransport:
    """POST signé SigV4 dont la réponse est lue ligne à ligne (streaming)."""
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    credentials = boto3.Session().get_credentials()

    def post(url: str, body: bytes) -> Iterator[bytes]:
        req = AWSRequest(
            method="POST", url=url, data=body, headers={"Content-Type": "application/json"}
        )
        SigV4Auth(credentials, "bedrock-mantle", region).add_auth(req)
        request = urllib.request.Request(url, data=body, headers=dict(req.headers))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                yield from r
        except urllib.error.HTTPError as e:
            raise MantleHTTPError(e.code, e.read()) from e

    return post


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
        self.stream_transport: StreamTransport | None = None
        self.clock: Callable[[], float] = time.perf_counter
        self.last_first_token = 0.0  # secondes jusqu'au premier texte (streaming)
        self.last_stream_retries = 0
        # niveau de service Bedrock (T-18, avenant n° 3) : "default" n'envoie rien
        self.service_tier = "default"
        self.tier_premiums: dict[str, float] = {}

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        premium = self.tier_premiums.get(self.service_tier, 0.0)
        return super().cost(input_tokens, output_tokens) * (1.0 + premium)

    def _tier_body(self, body: dict[str, Any], stats: dict[str, Any] | None) -> None:
        if self.service_tier != "default":
            body["service_tier"] = self.service_tier
        if stats is not None:
            stats.update(tier_requested=self.service_tier, tier_returned=None)

    def _tier_seen(self, returned: str | None, stats: dict[str, Any] | None) -> None:
        if stats is not None:
            stats["tier_returned"] = returned
            stats["tier_mismatch"] = self.service_tier != "default" and returned != (
                self.service_tier
            )

    @staticmethod
    def _http_error(e: MantleHTTPError, raw: bytes, stats: dict[str, Any] | None) -> None:
        if stats is not None:
            stats["error_status"] = e.status
            stats["tier_refused"] = b"service_tier" in raw.lower() or b"tier" in raw.lower()

    def generate_stream(
        self,
        system: str,
        prompt: str,
        on_text: Callable[[str], None] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Generation:
        """Même requête en streaming ; mesure le temps jusqu'au premier texte affiché."""
        if self.stream_transport is None:
            self.stream_transport = make_stream_transport(self.spec.region)
        body: dict[str, Any] = {
            "model": self.spec.model_id,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        body.update(self.additional_fields or {})
        self._tier_body(body, stats)
        worst_in = int(self.count(system + "\n\n" + prompt) * INPUT_TOKEN_MARGIN) + 50
        if self.ledger is not None:
            self.ledger.check(self.cost(worst_in, self.max_tokens))
        start = self.clock()
        payload = json.dumps(body).encode("utf-8")
        self.last_stream_retries = 0
        while True:
            parts: list[str] = []
            usage: dict[str, Any] = {}
            finish = None
            first = None
            last = None
            tier = None
            stream: Any = None
            try:
                stream = self.stream_transport(mantle_url(self.spec.region), payload)
                for event in parse_sse(stream):
                    tier = event.get("service_tier", tier)
                    if "content" in event:
                        last = self.clock() - start
                        if first is None:
                            first = last
                        parts.append(event["content"])
                        if on_text is not None:
                            on_text(event["content"])
                    finish = event.get("finish", finish)
                    usage = event.get("usage", usage)
                if first is None and finish is None:
                    raise ConnectionError("flux vide : ni texte ni fin")
                break
            except MantleHTTPError as e:
                self._http_error(e, str(e).encode(), stats)
                raise
            except (http.client.HTTPException, urllib.error.URLError, ConnectionError):
                # connexion coupée avant le premier texte : nouvel essai (temps compté depuis
                # le premier essai) ; après le premier texte, l'erreur remonte
                if first is not None or self.last_stream_retries >= MAX_STREAM_RETRIES:
                    raise
                self.last_stream_retries += 1
            except BaseException:
                # rappel interrompu (page fermée, budget ; T-21) : la connexion est fermée tout
                # de suite, rien n'est relancé, et les tokens déjà produits sont comptés
                if hasattr(stream, "close"):
                    stream.close()
                if self.ledger is not None:
                    self.ledger.record(
                        self.spec.name, self.cost(worst_in, self.count("".join(parts))), 0
                    )
                raise
        self.last_latency = self.clock() - start
        self.last_first_token = first if first is not None else self.last_latency
        text = "".join(parts).strip()
        n_in = int(usage.get("prompt_tokens") or worst_in)
        n_out = int(usage.get("completion_tokens") or self.count(text))
        self.last_cost = self.cost(n_in, n_out)
        if self.ledger is not None:
            self.ledger.record(self.spec.name, self.last_cost, 0)
        self.last_stop_reason = "max_tokens" if finish == "length" else finish
        self._tier_seen(tier, stats)
        if stats is not None:
            flow = (last - first) if first is not None and last is not None else 0.0
            stats.update(
                sent_at=start,
                first_chunk_s=first,
                stream_s=flow,
                chunks=len(parts),
                output_tokens=n_out,
                tokens_per_s=n_out / flow if flow > 0 else None,
                chunks_per_s=len(parts) / flow if flow > 0 else None,
                latency_s=self.last_latency,
                stream_retries=self.last_stream_retries,
            )
        return Generation(
            text=text, model=self.spec.model_id, input_tokens=n_in, output_tokens=n_out
        )

    def generate(self, system: str, prompt: str, stats: dict[str, Any] | None = None) -> Generation:
        body: dict[str, Any] = {"model": self.spec.model_id, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        body.update(self.additional_fields or {})
        self._tier_body(body, stats)
        if self.ledger is not None:
            worst_in = int(self.count(system + "\n\n" + prompt) * INPUT_TOKEN_MARGIN) + 50
            self.ledger.check(self.cost(worst_in, self.max_tokens))
        sent = time.perf_counter()
        try:
            data = self._post(json.dumps(body).encode("utf-8"))
        except MantleHTTPError as e:
            self._http_error(e, str(e).encode(), stats)
            raise
        self._tier_seen(data.get("service_tier"), stats)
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
        if stats is not None:
            stats.update(sent_at=sent, output_tokens=n_out, latency_s=self.last_latency)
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
