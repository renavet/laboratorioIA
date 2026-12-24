"""Fase 9b: gli agenti che scelgono cosa provare in Craftax.

- Memoria: la mappa di ciò che l'agente ha visto (finestra 7x9 a ogni passo), -1 dove non sa. In un mondo
  nuovo (dopo la morte) la mappa riparte vuota; il cervello no.
- AgenteCasuale: azioni a caso (come nella 9a).
- AgenteCuriosoLocale: tra le 17 azioni sceglie quella su cui il comitato del cervello è meno d'accordo,
  guardando solo dove si trova (curiosità della Fase 1).
- AgentePianificatore: sulla mappa ricordata cerca la coppia (casella da guardare, azione) che vale di più,
  ci va con il percorso più breve e la prova (curiosità che pianifica, Fase 3).
  Valore = incertezza del cervello + GAMMA x novità, meno LAMBDA x distanza, diviso (1 + tentativi già fatti
  nella stessa situazione). Novità: se il cervello prevede che l'azione cambi l'inventario, la massima
  incertezza delle azioni "crea" e "piazza" con l'inventario nuovo (così raccogliere ha valore finché
  apre ricette ignote). Una situazione mai vista ha incertezza piena (ottimismo verso l'ignoto).
  Il percorso si cerca sugli stati (casella, direzione): un movimento verso una casella che il cervello
  prevede attraversabile sposta l'agente, verso le altre lo gira soltanto. Si evitano le mosse che il
  cervello prevede mortali e le caselle mai viste. Se nulla vale almeno SOGLIA, va verso la casella
  attraversabile più vicina al confine del conosciuto; se non c'è, fa un'azione a caso.
"""
from __future__ import annotations

import random
from collections import Counter, deque

import numpy as np

from .ponte import (AZIONI, BLOCCHI, DAVANTI, MAX_LIVELLO, MOVIMENTI, MUORE, N_AZIONI, OGGETTI, SI_SPOSTA,
                    VISTA, Osservazione)

DIREZIONI = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}  # come DIRECTIONS di Craftax
VICINI8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
LATO = 64
TAVOLO_B, FORNACE_B, FUORI_B, ERBA_B = (BLOCCHI.index(n) for n in ("tavolo", "fornace", "fuori mappa", "erba"))
AZIONI_RICETTE = tuple(range(7, 17))  # piazza e crea
GAMMA, LAMBDA, SOGLIA = 0.5, 0.01, 0.1


class Memoria:
    def __init__(self):
        self.mappa = np.full((LATO, LATO), -1, dtype=np.int64)
        self.oss: Osservazione | None = None

    def aggiorna(self, oss: Osservazione):
        self.oss = oss
        r0, c0 = oss.pos[0] - VISTA[0] // 2, oss.pos[1] - VISTA[1] // 2
        for i in range(VISTA[0]):
            for j in range(VISTA[1]):
                r, c = r0 + i, c0 + j
                if 0 <= r < LATO and 0 <= c < LATO:
                    self.mappa[r, c] = oss.blocchi[i, j]

    def blocco(self, cella) -> int:
        r, c = cella
        if not (0 <= r < LATO and 0 <= c < LATO):
            return FUORI_B
        return int(self.mappa[r, c])

    def cosa(self, cella) -> int:
        """Ciò che c'è nella casella per il cervello: la creatura se la si vede ora, altrimenti il blocco."""
        o = self.oss
        i, j = cella[0] - o.pos[0] + VISTA[0] // 2, cella[1] - o.pos[1] + VISTA[1] // 2
        if 0 <= i < VISTA[0] and 0 <= j < VISTA[1] and o.creature[i, j] >= 0:
            return len(BLOCCHI) + int(o.creature[i, j])
        return self.blocco(cella)

    def vicino(self, cella, tipo) -> int:
        return int(any(self.blocco((cella[0] + dr, cella[1] + dc)) == tipo for dr, dc in VICINI8))


def livelli(inventario) -> tuple:
    return tuple(min(x, MAX_LIVELLO) for x in inventario)


def situazione(davanti, liv, tavolo, fornace, dorme=0) -> tuple:
    return (davanti,) + tuple(liv) + (tavolo, fornace, dorme)


def inventario_dopo(liv, esito) -> tuple:
    """I livelli d'inventario dopo un esito previsto ("legno +1"...)."""
    nuovo = list(liv)
    for parte in esito:
        for i, nome in enumerate(OGGETTI):
            if parte.startswith(nome + " ") and parte[len(nome) + 1:].lstrip("+-").isdigit():
                nuovo[i] = max(0, min(MAX_LIVELLO, nuovo[i] + int(parte[len(nome) + 1:])))
    return tuple(nuovo)


class AgenteCasuale:
    nome = "casuale"

    def __init__(self, cervello, seme):
        self.rng = random.Random(seme)

    def nuovo_mondo(self):
        pass

    def scegli(self, oss: Osservazione) -> int:
        return self.rng.randrange(N_AZIONI)

    def dopo(self, passo):
        pass


class _Curioso:
    def __init__(self, cervello, seme):
        self.cervello = cervello
        self.rng = random.Random(seme)
        self.memoria = Memoria()
        self.tentativi = Counter()  # (situazione, azione) -> volte provata

    def nuovo_mondo(self):
        self.memoria = Memoria()

    def valore(self, sit, a) -> float:
        return self.cervello.uncertainty(sit, a) / (1 + self.tentativi[(sit, a)])

    def dopo(self, passo):
        self.tentativi[(passo.situazione, passo.azione)] += 1

    def sit_azione(self, oss, a) -> tuple:
        m = self.memoria
        d = a if a in MOVIMENTI else oss.direzione
        dr, dc = DIREZIONI[d]
        t = (oss.pos[0] + dr, oss.pos[1] + dc)
        return situazione(m.cosa(t), livelli(oss.inventario), m.vicino(oss.pos, TAVOLO_B),
                          m.vicino(oss.pos, FORNACE_B), int(oss.dorme))


class AgenteCuriosoLocale(_Curioso):
    nome = "curiosa locale"

    def scegli(self, oss: Osservazione) -> int:
        self.memoria.aggiorna(oss)
        valori = [(self.valore(self.sit_azione(oss, a), a), a) for a in range(N_AZIONI)]
        migliore = max(v for v, _ in valori)
        if migliore < SOGLIA:
            return self.rng.randrange(N_AZIONI)
        return self.rng.choice([a for v, a in valori if v == migliore])


class AgentePianificatore(_Curioso):
    nome = "pianificata"

    def __init__(self, cervello, seme):
        super().__init__(cervello, seme)
        self.piano: list[int] = []
        self.atteso = None  # (posizione, direzione) attese dopo il prossimo movimento del piano
        self.ripianificazioni = 0
        self.esplorazioni = 0

    def nuovo_mondo(self):
        super().nuovo_mondo()
        self.piano, self.atteso = [], None

    def dopo(self, passo):
        super().dopo(passo)
        if passo.fine:
            self.piano, self.atteso = [], None

    def _attraversabili(self, liv, dorme) -> dict:
        """Per ogni cosa che può stare in una casella: (si attraversa?, si muore?) secondo il cervello."""
        out = {}
        for b in range(len(DAVANTI)):
            e = self.cervello.predict(situazione(b, liv, 0, 0, dorme), 2)
            out[b] = (SI_SPOSTA in e and MUORE not in e, MUORE in e)
        return out

    def _bfs(self, oss, passa):
        """Distanze e predecessori sugli stati (r, c, d) raggiungibili."""
        m = self.memoria
        inizio = (oss.pos[0], oss.pos[1], oss.direzione)
        dist = {inizio: 0}
        prec = {}
        coda = deque([inizio])
        while coda:
            r, c, d = st = coda.popleft()
            for a, (dr, dc) in DIREZIONI.items():
                t = (r + dr, c + dc)
                if not (0 <= t[0] < LATO and 0 <= t[1] < LATO):
                    continue
                b = m.cosa(t)  # le creature visibili ora contano, quelle lontane no
                if b < 0:
                    continue  # mai vista: non ci si pianifica
                si, muore = passa[b]
                if muore:
                    continue
                nuovo = (t[0], t[1], a) if si else (r, c, a)
                if nuovo not in dist:
                    dist[nuovo] = dist[st] + 1
                    prec[nuovo] = (st, a)
                    coda.append(nuovo)
        return dist, prec

    def _valori(self, liv, dorme, chiavi) -> dict:
        """{(b, tavolo, fornace, azione): valore senza distanza} per le chiavi richieste."""
        out = {}
        for b, tav, forn in chiavi:
            for a in range(1, N_AZIONI):
                if a in MOVIMENTI:
                    continue  # i movimenti si valutano a parte (dipendono dalla direzione)
                sit = situazione(b, liv, tav, forn, dorme)
                out[(b, tav, forn, a)] = self.valore(sit, a) + GAMMA * self._novita(sit, a, liv, tav, forn, dorme)
        return out

    def _novita(self, sit, a, liv, tav, forn, dorme) -> float:
        liv2 = inventario_dopo(liv, self.cervello.predict(sit, a))
        if liv2 == liv:
            return 0.0
        return max(self.cervello.uncertainty(situazione(ERBA_B, liv2, tav, forn, dorme), a2)
                   for a2 in AZIONI_RICETTE)

    def _ricostruisci(self, prec, st) -> list[int]:
        azioni = []
        while st in prec:
            st, a = prec[st]
            azioni.append(a)
        return azioni[::-1]

    def _pianifica(self, oss):
        self.ripianificazioni += 1
        m = self.memoria
        liv, dorme = livelli(oss.inventario), int(oss.dorme)
        passa = self._attraversabili(liv, dorme)
        dist, prec = self._bfs(oss, passa)
        # chiavi (cosa davanti, tavolo, fornace) per ogni stato raggiungibile
        stati = {}
        for (r, c, d), k in dist.items():
            dr, dc = DIREZIONI[d]
            t = (r + dr, c + dc)
            b = m.cosa(t) if (r, c) == oss.pos else m.blocco(t)
            if b < 0:
                continue
            chiave = (b, m.vicino((r, c), TAVOLO_B), m.vicino((r, c), FORNACE_B))
            stati[(r, c, d)] = (chiave, k)
        valori = self._valori(liv, dorme, {ch for ch, _ in stati.values()})
        migliore, scelta = SOGLIA, None
        for st, ((b, tav, forn), k) in stati.items():
            for a in range(1, N_AZIONI):
                if a in MOVIMENTI:
                    if a != st[2]:
                        continue
                    v = self.valore(situazione(b, liv, tav, forn, dorme), a)
                else:
                    v = valori[(b, tav, forn, a)]
                v -= LAMBDA * k
                if v > migliore + 1e-12:
                    migliore, scelta = v, (st, a)
        if scelta is not None:
            st, a = scelta
            return self._ricostruisci(prec, st) + [a]
        # niente di interessante: verso il confine del conosciuto
        self.esplorazioni += 1
        confine = None
        for (r, c, d), k in sorted(dist.items(), key=lambda kv: kv[1]):
            if any(m.blocco((r + dr, c + dc)) == -1 for dr, dc in DIREZIONI.values()):
                confine = (r, c, d)
                break
        if confine is None or confine == (oss.pos[0], oss.pos[1], oss.direzione):
            return [self.rng.randrange(N_AZIONI)]
        return self._ricostruisci(prec, confine)

    def scegli(self, oss: Osservazione) -> int:
        self.memoria.aggiorna(oss)
        if self.atteso is not None and self.atteso != (oss.pos, oss.direzione):
            self.piano = []  # qualcosa è andato diversamente (una creatura in mezzo...): si ripianifica
        if not self.piano:
            self.piano = self._pianifica(oss)
        a = self.piano.pop(0)
        self.atteso = None
        if a in MOVIMENTI and self.piano:
            dr, dc = DIREZIONI[a]
            t = (oss.pos[0] + dr, oss.pos[1] + dc)
            si, _ = self._attraversabili(livelli(oss.inventario), int(oss.dorme))[self.memoria.cosa(t)]
            self.atteso = ((t if si else oss.pos), a)
        return a


AGENTI = {"casuale": AgenteCasuale, "curiosa locale": AgenteCuriosoLocale, "pianificata": AgentePianificatore}
