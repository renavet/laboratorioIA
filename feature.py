"""Fase 4: le feature che l'albero di decisione guarda, e la loro codifica in numeri.

Tre insiemi:
- giuste: davanti, dietro, tasca > 0 (la stessa informazione del cervello simbolico);
- povere: davanti, tasca > 0 (manca "dietro": le spinte non si possono imparare);
- ricche: le giuste + azione, posizione x e y, celle a sinistra e a destra dell'agente (rispetto alla
  direzione della mossa), cella a tre passi. Le aggiunte sono inutili: il mondo non dipende da loro.

Le celle e l'azione sono codificate una colonna per valore (0/1); x e y sono numeri; la tasca è 0/1.
"""
from __future__ import annotations

from mondo import AZIONI, BLOCCO, CHIAVE, DIREZIONI, MURO, PORTA, VUOTO, cella

TIPI_CELLA = (VUOTO, MURO, BLOCCO, CHIAVE, PORTA)


def _celle(stato, azione):
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    davanti = cella(stato, (x + dx, y + dy))
    dietro = cella(stato, (x + 2 * dx, y + 2 * dy))
    return x, y, dx, dy, davanti, dietro


def grezze_giuste(stato, azione):
    _, _, _, _, davanti, dietro = _celle(stato, azione)
    return (davanti, dietro, stato.tasca > 0)


def grezze_povere(stato, azione):
    _, _, _, _, davanti, _ = _celle(stato, azione)
    return (davanti, stato.tasca > 0)


def grezze_ricche(stato, azione):
    x, y, dx, dy, davanti, dietro = _celle(stato, azione)
    sinistra = cella(stato, (x + dy, y - dx))
    destra = cella(stato, (x - dy, y + dx))
    tre = cella(stato, (x + 3 * dx, y + 3 * dy))
    return (davanti, dietro, stato.tasca > 0, azione, x, y, sinistra, destra, tre)


class InsiemeFeature:
    """schema: lista di (nome, tipo) con tipo 'cella', 'azione', 'bool' o 'numero'."""

    def __init__(self, nome, grezze, schema):
        self.nome, self.grezze, self.schema = nome, grezze, schema
        self.colonne = []
        for n, t in schema:
            if t == "cella":
                self.colonne += [f"{n}={v}" for v in TIPI_CELLA]
            elif t == "azione":
                self.colonne += [f"{n}={a}" for a in AZIONI]
            else:
                self.colonne.append(n)

    def codifica_grezze(self, g) -> tuple:
        out = []
        for v, (_, t) in zip(g, self.schema):
            if t == "cella":
                out += [int(v == c) for c in TIPI_CELLA]
            elif t == "azione":
                out += [int(v == a) for a in AZIONI]
            else:
                out.append(int(v))
        return tuple(out)

    def __call__(self, stato, azione) -> tuple:
        return self.codifica_grezze(self.grezze(stato, azione))


FEATURE = {
    "giuste": InsiemeFeature("giuste", grezze_giuste,
                             [("davanti", "cella"), ("dietro", "cella"), ("tasca", "bool")]),
    "povere": InsiemeFeature("povere", grezze_povere, [("davanti", "cella"), ("tasca", "bool")]),
    "ricche": InsiemeFeature("ricche", grezze_ricche,
                             [("davanti", "cella"), ("dietro", "cella"), ("tasca", "bool"), ("azione", "azione"),
                              ("x", "numero"), ("y", "numero"), ("sinistra", "cella"), ("destra", "cella"),
                              ("tre_passi", "cella")]),
}
