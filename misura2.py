"""Insieme di test della Fase 2, diviso per tipo di situazione, e accuratezza.

Come nella Fase 1: livelli da un generatore separato ("test2-<seme>"), al massimo `per_situazione`
transizioni per situazione. Le situazioni che non si riescono a raccogliere si riportano a parte.
"""
from __future__ import annotations

import random

from mondo import AZIONI, BLOCCO, CHIAVE, MURO, PORTA, VUOTO, Stato, cella, genera_livello, step

from cervelli.base import Transizione, situazione2

TIPI = ("movimento", "muri", "blocchi", "chiavi", "porte senza chiave", "porte con chiave")


def tipo(sit) -> str:
    davanti, _, tasca = sit
    return {VUOTO: "movimento", MURO: "muri", BLOCCO: "blocchi", CHIAVE: "chiavi"}.get(
        davanti, "porte con chiave" if tasca else "porte senza chiave")


def insieme_di_test2(seme: int = 0, per_situazione: int = 20, max_livelli: int = 3000, **param):
    param = {"max_chiavi": 2, "max_porte": 2, **param}
    rng = random.Random(f"test2-{seme}")
    raccolte: dict[tuple, list[Transizione]] = {}
    for _ in range(max_livelli):
        liv = genera_livello(rng, **param)
        libere = [(x, y) for x in range(1, liv.larghezza - 1) for y in range(1, liv.altezza - 1)
                  if cella(liv, (x, y)) == VUOTO]
        for pos in libere:
            for tasca in (0, 1):
                s = Stato(liv.larghezza, liv.altezza, pos, liv.muri, liv.blocchi, liv.chiavi, liv.porte, tasca)
                for a in AZIONI:
                    lista = raccolte.setdefault(situazione2(s, a), [])
                    if len(lista) < per_situazione:
                        lista.append(Transizione(s, a, step(s, a)))
        if len(raccolte) == 50 and all(len(v) >= per_situazione for v in raccolte.values()):
            break
    complete = {s: v for s, v in raccolte.items() if len(v) >= per_situazione}
    return [t for v in complete.values() for t in v], sorted(set(raccolte) - set(complete), key=str)


def accuratezza2(cervello, insieme):
    """(totale, {tipo: accuratezza})."""
    giusti: dict[str, list[int]] = {}
    for t in insieme:
        giusti.setdefault(tipo(situazione2(t.prima, t.azione)), []).append(
            int(cervello.predict(t.prima, t.azione) == t.dopo))
    return (sum(sum(v) for v in giusti.values()) / len(insieme),
            {k: sum(v) / len(v) for k, v in giusti.items()})
