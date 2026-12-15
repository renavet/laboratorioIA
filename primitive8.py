"""Fase 8: il menu delle primitive, le esplorazioni registrate e gli insiemi di test per mondo.

Primitive (31):
- 29 caselle di una finestra orientata con la mossa: avanti da -2 (due alle spalle) a +3, lato da -2
  (sinistra) a +2 (destra), tranne la casella dell'agente. "davanti" è (1, 0), "dietro" (2, 0).
- tasca: almeno una chiave in tasca.
- direzione: la mossa è verticale (su/giù) o orizzontale.

Le esplorazioni sono casuali, quindi non dipendono dal cervello: si registrano una volta con tutte le
primitive e un insieme si valuta scegliendo le colonne.
"""
from __future__ import annotations

import random

import numpy as np

from mondo import _con, AZIONI, BLOCCO, CHIAVE, DIREZIONI, MURO, PORTA, VUOTO, Stato, cella, genera_livello

from mondi8 import ESITI_8, step8

TIPI = (VUOTO, MURO, BLOCCO, CHIAVE, PORTA)
_CODICE = {t: i for i, t in enumerate(TIPI)}
CASELLE = [(a, l) for a in range(-2, 4) for l in range(-2, 3) if (a, l) != (0, 0)]
TASCA, DIREZIONE = len(CASELLE), len(CASELLE) + 1
N_PRIMITIVE = len(CASELLE) + 2
PARAM = {"max_chiavi": 2, "max_porte": 4}
OGNI_LIVELLO = 10


def nome(p: int) -> str:
    if p == TASCA:
        return "tasca"
    if p == DIREZIONE:
        return "direzione"
    a, l = CASELLE[p]
    parti = []
    if a:
        parti.append(f"{a} avanti" if a > 0 else f"{-a} indietro")
    if l:
        parti.append(f"{l} a destra" if l > 0 else f"{-l} a sinistra")
    return ", ".join(parti)


P = {n: i for i, n in enumerate(nome(i) for i in range(N_PRIMITIVE))}
DAVANTI, DIETRO, TRE_AVANTI, ALLE_SPALLE = P["1 avanti"], P["2 avanti"], P["3 avanti"], P["1 indietro"]
NOSTRE_TRE = frozenset({DAVANTI, DIETRO, TASCA})
IDEALE = frozenset({DAVANTI, DIETRO, TRE_AVANTI, ALLE_SPALLE, TASCA})
TUTTE = frozenset(range(N_PRIMITIVE))


def grezze(stato: Stato, azione: str) -> list[int]:
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    # destra rispetto alla mossa: (-dy, dx)
    riga = [_CODICE[cella(stato, (x + a * dx - l * dy, y + a * dy + l * dx))] for a, l in CASELLE]
    return riga + [int(stato.tasca > 0), int(dx == 0)]


def colonne(insieme) -> list[int]:
    """Colonne della matrice codificata (una per valore delle caselle, una per tasca e direzione)."""
    out = []
    for p in sorted(insieme):
        out += list(range(5 * p, 5 * p + 5)) if p < len(CASELLE) else [5 * len(CASELLE) + p - len(CASELLE)]
    return out


def codifica(righe: np.ndarray) -> np.ndarray:
    n = len(righe)
    x = np.zeros((n, 5 * len(CASELLE) + 2), dtype=np.uint8)
    for j in range(len(CASELLE)):
        x[np.arange(n), 5 * j + righe[:, j]] = 1
    x[:, 5 * len(CASELLE):] = righe[:, len(CASELLE):]
    return x


def registra(mondo: str, seme: int, passi: int = 1500):
    """Esplorazione casuale: (matrice codificata, esiti come indici di ESITI_8)."""
    rng = random.Random(f"esplora8-{mondo}-{seme}")
    righe, esiti = [], []
    s = None
    for passo in range(passi):
        if passo % OGNI_LIVELLO == 0:
            # metà dei livelli parte con una chiave in tasca, come l'insieme di test: altrimenti
            # "apre" capita 1-2 volte su 3000 passi e le regole delle porte non si possono imparare
            s = _con(genera_livello(rng, **PARAM), tasca=rng.randint(0, 1))
        a = rng.choice(AZIONI)
        dopo, e = step8(s, a, mondo)
        righe.append(grezze(s, a))
        esiti.append(ESITI_8.index(e))
        s = dopo
    return codifica(np.array(righe, dtype=np.int64)), np.array(esiti, dtype=np.int64)


def insieme_di_test(mondo: str, seme: int = 0, per_gruppo: int = 100, max_livelli: int = 2000):
    """Transizioni da livelli nuovi, divise in gruppi di situazioni equivalenti per i mondi della famiglia
    (esito, casella davanti, tasca); al massimo per_gruppo per gruppo.
    Restituisce (matrice codificata, esiti, gruppo di ogni riga). L'accuratezza è la media sui gruppi,
    come nella Fase 2: una situazione rara pesa quanto una comune."""
    rng = random.Random(f"test8-{mondo}-{seme}")
    chiave = [CASELLE.index((1, 0)), TASCA]
    raccolte: dict[tuple, list] = {}
    for _ in range(max_livelli):
        liv = genera_livello(rng, **PARAM)
        libere = [(x, y) for x in range(1, liv.larghezza - 1) for y in range(1, liv.altezza - 1)
                  if cella(liv, (x, y)) == VUOTO]
        rng.shuffle(libere)
        for pos in libere[:8]:
            s = Stato(liv.larghezza, liv.altezza, pos, liv.muri, liv.blocchi, liv.chiavi, liv.porte,
                      rng.randint(0, 1))
            for a in AZIONI:
                _, e = step8(s, a, mondo)
                g = grezze(s, a)
                lista = raccolte.setdefault((ESITI_8.index(e),) + tuple(g[k] for k in chiave), [])
                if len(lista) < per_gruppo:
                    lista.append(g)
    gruppi = sorted(raccolte)
    righe = [r for k in gruppi for r in raccolte[k]]
    esiti = [k[0] for k in gruppi for _ in raccolte[k]]
    ids = [i for i, k in enumerate(gruppi) for _ in raccolte[k]]
    return codifica(np.array(righe, dtype=np.int64)), np.array(esiti, dtype=np.int64), np.array(ids)
