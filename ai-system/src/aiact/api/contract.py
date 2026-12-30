"""Contrat OpenAPI du service IA (`contracts/ai-system.openapi.json`), source de vérité entre
`ai-system/` et `web/`. Généré depuis FastAPI ; `--check` échoue s'il diffère du fichier commité.

`uv run python -m aiact.api.contract` (écrit) ; `uv run python -m aiact.api.contract --check`.
"""

from __future__ import annotations

import copy
import json
import sys

from aiact.config import AI_SYSTEM_ROOT, load_config

CONTRACT = AI_SYSTEM_ROOT.parent / "contracts" / "ai-system.openapi.json"


def generate() -> str:
    from aiact.api.app import create_app

    cfg = copy.deepcopy(load_config())
    cfg["api"]["mode"] = "simulated"  # le contrat ne dépend pas du mode
    spec = create_app(cfg).openapi()
    return json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str]) -> int:
    text = generate()
    if "--check" in argv:
        current = CONTRACT.read_text(encoding="utf-8") if CONTRACT.exists() else ""
        if current != text:
            print(f"{CONTRACT.name} n'est pas à jour : uv run python -m aiact.api.contract")
            return 1
        print(f"{CONTRACT.name} à jour")
        return 0
    CONTRACT.write_text(text, encoding="utf-8", newline="\n")
    print(f"écrit : {CONTRACT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
