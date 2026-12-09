"""Pianificazione con ricerca in ampiezza (BFS) su un modello del mondo.

Un modello è una funzione (stato, azione) -> stato: `mondo.step` (il modello vero) oppure
`cervello.predict` (il modello appreso). La BFS non tocca né il mondo né il cervello.
"""
from __future__ import annotations

import random
from collections import deque

from mondo import AZIONI, Stato

MAX_PROFONDITA = 25


def bfs(stato: Stato, modello, obiettivo, max_prof: int = MAX_PROFONDITA, max_nodi: int | None = None,
        prepara=None):
    """Il piano (lista di azioni) più corto che porta in uno stato con obiettivo(stato) vero.

    Restituisce [] se lo stato di partenza soddisfa già l'obiettivo, None se nel modello
    l'obiettivo è irraggiungibile entro max_prof passi (o entro max_nodi stati visitati, se dato).
    `prepara` (Fase 5, facoltativo): funzione chiamata con tutti gli stati di un livello della ricerca
    prima di espanderli, così un cervello a reti calcola le previsioni in blocco. Non cambia il risultato.
    """
    if obiettivo(stato):
        return []
    padri = {stato: None}
    coda = deque([(stato, 0)])
    livello = -1
    while coda:
        s, d = coda.popleft()
        if d == max_prof:
            continue
        if prepara is not None and d > livello:
            livello = d
            prepara([s] + [x for x, _ in coda])
        for a in AZIONI:
            t = modello(s, a)
            if t in padri:
                continue
            padri[t] = (s, a)
            if max_nodi is not None and len(padri) > max_nodi:
                return None
            if obiettivo(t):
                piano = []
                while padri[t] is not None:
                    t, a2 = padri[t]
                    piano.append(a2)
                return piano[::-1]
            coda.append((t, d + 1))
    return None


def bfs_ottimista(stato: Stato, successori, obiettivo, max_prof: int = MAX_PROFONDITA,
                  max_nodi: int | None = None, prepara=None):
    """Come bfs, ma il modello dice per ogni (stato, azione) l'INSIEME degli stati possibili:
    l'ottimista pianifica come se potesse scegliere l'esito che gli conviene.
    Restituisce una lista di (azione, stato atteso), [] o None."""
    if obiettivo(stato):
        return []
    padri = {stato: None}
    coda = deque([(stato, 0)])
    livello = -1
    while coda:
        s, d = coda.popleft()
        if d == max_prof:
            continue
        if prepara is not None and d > livello:
            livello = d
            prepara([s] + [x for x, _ in coda])
        for a in AZIONI:
            for t in successori(s, a):
                if t in padri:
                    continue
                padri[t] = (s, a)
                if max_nodi is not None and len(padri) > max_nodi:
                    return None
                if obiettivo(t):
                    piano = []
                    while padri[t] is not None:
                        prima, a2 = padri[t]
                        piano.append((a2, t))
                        t = prima
                    return piano[::-1]
                coda.append((t, d + 1))
    return None


def piano_verso(stato: Stato, modello, pos, max_prof: int = MAX_PROFONDITA):
    return bfs(stato, modello, lambda s: s.agente == pos, max_prof)


PROF_CURIOSITA, NODI_CURIOSITA = 15, 3000


def piano_verso_incertezza(stato: Stato, cervello, max_prof: int = PROF_CURIOSITA,
                           max_nodi: int = NODI_CURIOSITA):
    """Il piano più corto verso uno stato in cui un'azione è incerta, seguito da quell'azione.

    None se nel modello nessuna situazione incerta è raggiungibile (entro i limiti di ricerca).
    """
    def incerto(s):
        return any(cervello.uncertainty(s, a) > 0 for a in AZIONI)

    piano = bfs(stato, cervello.predict, incerto, max_prof, max_nodi, getattr(cervello, "precalcola", None))
    if piano is None:
        return None
    fine = stato
    for a in piano:
        fine = cervello.predict(fine, a)
    migliore = max(AZIONI, key=lambda a: cervello.uncertainty(fine, a))
    return piano + [migliore]


class CuriositaPianificata:
    """Curiosità che pianifica: l'azione più incerta se ce n'è una adesso, altrimenti il primo passo
    del piano verso l'incertezza più vicina; a caso con probabilità epsilon o se non c'è piano.

    Risparmio dichiarato: se da uno stato non si raggiunge nessuna incertezza, non la si raggiunge
    neanche dagli stati che il modello prevede raggiungibili da lì. Quindi non si ricerca di nuovo
    finché non cambia il cervello (comitato) o il livello (insieme dei muri).
    """

    def __init__(self, epsilon: float = 0.1):
        self.epsilon = epsilon
        self._vano = None  # (situazioni osservate, muri) per cui la ricerca è fallita

    def __call__(self, stato: Stato, cervello, rng: random.Random) -> str:
        if rng.random() < self.epsilon:
            return rng.choice(AZIONI)
        valori = [(cervello.uncertainty(stato, a), a) for a in AZIONI]
        massimo = max(v for v, _ in valori)
        if massimo > 0:
            return rng.choice([a for v, a in valori if v == massimo])
        chiave = (len(cervello.osservati), stato.muri)
        if self._vano != chiave:
            piano = piano_verso_incertezza(stato, cervello)
            if piano:
                return piano[0]
            self._vano = chiave
        return rng.choice(AZIONI)
