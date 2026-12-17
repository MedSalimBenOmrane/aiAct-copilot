"""Réglages matériels des modèles locaux (embeddings, rerankers).

Rien n'est codé en dur : appareil, taille des lots et précision viennent de la
section `hardware:` de la configuration. `max_vram_gb` décrit la machine
FINALE (GTX 1050 Ti, 4 Go), pas la machine de développement : un candidat
local qui ne tient pas dans cette limite est refusé avant tout calcul.
"""

from dataclasses import dataclass
from typing import Any

DEVICES = frozenset({"auto", "cpu", "cuda"})
PRECISIONS = frozenset({"fp16", "fp32"})
BYTES_PER_PARAM = {"fp16": 2, "fp32": 4}


@dataclass(frozen=True)
class HardwareConfig:
    device: str
    batch_size: int
    precision: str
    max_vram_gb: float

    def __post_init__(self) -> None:
        if self.device not in DEVICES:
            raise ValueError(f"hardware.device inconnu : {self.device!r} ({sorted(DEVICES)})")
        if self.precision not in PRECISIONS:
            raise ValueError(
                f"hardware.precision inconnue : {self.precision!r} ({sorted(PRECISIONS)})"
            )
        if self.batch_size < 1:
            raise ValueError("hardware.batch_size doit être >= 1")
        if self.max_vram_gb <= 0:
            raise ValueError("hardware.max_vram_gb doit être > 0")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HardwareConfig":
        """Construit depuis `config["hardware"]` (KeyError si une clé manque)."""
        section = config["hardware"]
        return cls(
            device=section["device"],
            batch_size=int(section["batch_size"]),
            precision=section["precision"],
            max_vram_gb=float(section["max_vram_gb"]),
        )

    def estimated_weights_gb(self, n_params: float) -> float:
        """Mémoire des poids seuls, en Go, pour la précision configurée."""
        return n_params * BYTES_PER_PARAM[self.precision] / 1024**3

    def fits(self, n_params: float, overhead_ratio: float = 0.5) -> bool:
        """Vrai si les poids plus une marge (activations, contexte CUDA) tiennent en VRAM.

        La marge par défaut (+50 % des poids) est volontairement prudente ; la
        mesure réelle se fait sur la machine finale avant de figer un choix.
        """
        return self.estimated_weights_gb(n_params) * (1 + overhead_ratio) <= self.max_vram_gb
