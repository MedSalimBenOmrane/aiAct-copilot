"""T-21 : l'agent de l'API est construit exactement comme celui de la mesure (T-18)."""

from aiact.adapters.agent.setup import load_agent_protocol, worst_case_usd


def test_protocol_gives_the_measured_settings() -> None:
    p = load_agent_protocol()
    s = p.settings
    assert (s.threshold, s.analysis_timeout_s, s.budget_tokens) == (0.1222, 3.0, 12000)
    assert (s.leak_words, s.hold_words) == (12, 11)
    assert p.tier == ("priority", {"priority": 0.75})
    llm = p.llm_settings()
    assert llm["answer"]["entry"] == "gemma-4-31b" and llm["answer"]["max_tokens"] == 800
    assert llm["analysis"]["max_tokens"] == 300 and llm["fallback"]["entry"] == "nova-2-lite"
    assert p.prompts.refusal.startswith("Les passages fournis ne permettent pas")


def test_same_settings_and_prompts_as_t18_services() -> None:
    from aiact.evaluation import t18

    p = load_agent_protocol()
    proto, amend = t18.load_protocol(), t18.load_amendment()
    from aiact.adapters.agent.setup import agent_prompts, agent_settings
    from aiact.evaluation import phase3

    assert agent_settings(proto, amend) == p.settings
    assert agent_prompts(phase3.load_protocol(), amend) == p.prompts
    assert t18.tier_settings(t18.load_amendment3()) == p.tier


def test_worst_case_of_a_whole_question_is_bounded() -> None:
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.config import load_config

    cfg = load_config()
    count = create_token_counter(cfg["token_counter"])

    def worst(question: str) -> dict:
        return worst_case_usd(load_agent_protocol(), count=count, question=question,
                              cloud=cfg["cloud"], rerank_price_per_1000=2.0,
                              embed_price_per_mtok=0.12)  # fmt: skip

    w = worst("Qu'est-ce qu'un fournisseur au sens de l'AI Act ?")
    assert w["total"] == sum(v for k, v in w.items() if k != "total")
    assert 0.02 < w["total"] < 0.10  # réserve de T-18 (avenant n° 4) : 0,10 $
    longest = ("Mon entreprise développe un système d'IA de tri de CV. " * 40)[:2000]
    assert worst(longest)["total"] > w["total"]
    assert w["reranks_x3"] > 0 and w["fallbacks_nova_x2"] > w["answers_gemma_x2"] / 4
