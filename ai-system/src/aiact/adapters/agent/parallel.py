"""Appels réseau en parallèle (threads), avec délai maximal pour un appel.

Chaque thread reçoit une copie du contexte de l'appelant (`contextvars`) : le registre de coût
de la question en cours (T-21) le suit dans l'analyse et les rerankings en parallèle.
"""

import contextvars
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any


def parallel_map(fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """Résultats dans l'ordre des entrées ; un seul élément : appel direct."""
    items = list(items)
    if len(items) <= 1:
        return [fn(x) for x in items]
    contexts = [contextvars.copy_context() for _ in items]
    with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
        return list(pool.map(lambda c, x: c.run(fn, x), contexts, items))


class Background:
    """Lance `fn` dans un thread ; `result(timeout)` -> (statut, valeur).

    Statuts : "ok", "timeout" (le thread continue mais son résultat est ignoré), "error".
    """

    def __init__(self, fn: Callable[[], Any]) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future = self._pool.submit(contextvars.copy_context().run, fn)

    def result(
        self, timeout: float, reraise: tuple[type[BaseException], ...] = ()
    ) -> tuple[str, Any]:
        """`reraise` : erreurs qui ne deviennent jamais un statut (ex. erreur de budget, T-21)."""
        try:
            return "ok", self._future.result(timeout=max(0.0, timeout))
        except FutureTimeout:
            return "timeout", None
        except reraise:
            raise
        except Exception as exc:
            return "error", type(exc).__name__
        finally:
            self._pool.shutdown(wait=False, cancel_futures=True)
