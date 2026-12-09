"""Le due strategie di esplorazione della Fase 1."""
from __future__ import annotations

import random

from mondo import AZIONI, Stato

from cervelli.base import WorldModel


def scegli_casuale(stato: Stato, cervello: WorldModel, rng: random.Random) -> str:
    """A ogni passo un'azione a caso tra le quattro."""
    return rng.choice(AZIONI)


def scegli_curiosa(stato: Stato, cervello: WorldModel, rng: random.Random, epsilon: float = 0.1) -> str:
    """L'azione con incertezza massima; con probabilità epsilon un'azione a caso.

    A parità di incertezza (anche zero) si sceglie a caso tra le migliori.
    """
    if rng.random() < epsilon:
        return rng.choice(AZIONI)
    valori = [(cervello.uncertainty(stato, a), a) for a in AZIONI]
    massimo = max(v for v, _ in valori)
    migliori = [a for v, a in valori if v == massimo]
    return rng.choice(migliori)


STRATEGIE = {"casuale": scegli_casuale, "curiosa": scegli_curiosa}
