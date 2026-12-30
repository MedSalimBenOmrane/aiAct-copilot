"""L'API (les deux modes) n'importe ni PyTorch, ni sentence-transformers, ni l'évaluation :
l'image Docker installe seulement les dépendances principales (`--no-default-groups`)."""

import subprocess
import sys

CODE = """
import sys
from aiact.api.app import create_app
from aiact.api.services import build_simulated
import aiact.api.services, aiact.adapters.agent.setup, aiact.adapters.storage.quota_pg
from aiact.config import load_config
build_simulated(load_config())
create_app(load_config()).openapi()
bad = sorted(m for m in sys.modules if m.split(".")[0] in
             {"torch", "sentence_transformers", "mlflow", "scipy", "lxml", "rank_bm25"}
             or m.startswith("aiact.evaluation"))
print(",".join(bad))
"""


def test_api_imports_no_heavy_or_evaluation_module() -> None:
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_production_dependencies_exclude_torch() -> None:
    import tomllib

    from aiact.config import AI_SYSTEM_ROOT

    project = tomllib.loads((AI_SYSTEM_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    main = " ".join(project["project"]["dependencies"])
    assert "torch" not in main and "sentence-transformers" not in main
    assert "torch>=2.6" in project["dependency-groups"]["local-models"]
