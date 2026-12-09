"""Insieme di test e accuratezza.

L'insieme di test viene da livelli generati con un generatore separato da quello dell'esplorazione
(seme in forma di stringa "test-<seme>"), così non si valuta mai su livelli già visti esplorando.
È bilanciato: esattamente `per_situazione` transizioni per ciascuna delle 9 situazioni. Così
l'accuratezza totale è la media delle accuratezze per situazione e non è dominata dai movimenti nel vuoto.
"""
from __future__ import annotations

import random

from mondo import AZIONI, VUOTO, Stato, cella, genera_livello, step

from cervelli.base import Transizione, WorldModel, situazione
from cervelli.simbolico import SITUAZIONI


def insieme_di_test(seme: int = 0, per_situazione: int = 20, max_livelli: int = 5000,
                    **parametri_livello) -> list[Transizione]:
    rng = random.Random(f"test-{seme}")
    raccolte: dict[tuple[str, str], list[Transizione]] = {s: [] for s in SITUAZIONI}
    for _ in range(max_livelli):
        liv = genera_livello(rng, **parametri_livello)
        # tutte le posizioni libere dell'agente, tutte le azioni: tante transizioni per livello
        libere = [(x, y) for x in range(1, liv.larghezza - 1) for y in range(1, liv.altezza - 1)
                  if cella(liv, (x, y)) == VUOTO]
        rng.shuffle(libere)
        for pos in libere:
            s = Stato(liv.larghezza, liv.altezza, pos, liv.muri, liv.blocchi)
            for a in AZIONI:
                sit = situazione(s, a)
                if len(raccolte[sit]) < per_situazione:
                    raccolte[sit].append(Transizione(s, a, step(s, a)))
        if all(len(v) >= per_situazione for v in raccolte.values()):
            break
    mancanti = [s for s, v in raccolte.items() if len(v) < per_situazione]
    if mancanti:
        raise RuntimeError(f"situazioni non raccolte abbastanza volte: {mancanti}")
    return [t for s in SITUAZIONI for t in raccolte[s]]


def accuratezza(cervello: WorldModel, insieme: list[Transizione]) -> tuple[float, dict[tuple[str, str], float]]:
    """(accuratezza totale, accuratezza per situazione): quota di transizioni previste esattamente."""
    giusti: dict[tuple[str, str], list[int]] = {}
    for t in insieme:
        ok = cervello.predict(t.prima, t.azione) == t.dopo
        giusti.setdefault(situazione(t.prima, t.azione), []).append(int(ok))
    per_sit = {s: sum(v) / len(v) for s, v in giusti.items()}
    totale = sum(sum(v) for v in giusti.values()) / len(insieme)
    return totale, per_sit
