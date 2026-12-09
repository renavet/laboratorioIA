"""Cervello simbolico, versione 2: ricerca delle ipotesi più corte al posto dell'enumerazione.

Un'ipotesi è una lista di regole "SE condizione ALLORA esito" controllate in ordine, più un default.
La lunghezza è: numero di regole + numero di condizioni specificate (come nella Fase 1).

La ricerca trova tutti i COMPORTAMENTI (esito previsto per ogni situazione) prodotti da liste
compatibili con le osservazioni e lunghe al massimo minima + 1. Due potature la rendono piccola:
- in una lista minima ogni regola cattura almeno una situazione osservata non ancora catturata;
- una regola non può catturare situazioni osservate con esiti diversi dal suo.
In più: con k esiti diversi ancora da spiegare servono almeno k-1 regole, ciascuna lunga almeno 2.
I sotto-problemi si ricordano (memo) per (situazioni non catturate, osservate rimaste, budget).

Previsione: un comportamento di lunghezza minima, scelto a caso con il seme nei pareggi e tenuto
finché resta compatibile e minimo (regola dell'8 dic 2026).
Incertezza: disaccordo nel COMITATO dei comportamenti di lunghezza fino a minima + 2
(al massimo 1000, estratti con il seme se sono di più). Con + 1 il comitato degenera: una regola costa
almeno 2, quindi spesso non esiste nessuna lista lunga minima + 1 e il comitato si riduce a una sola ipotesi.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache

from mondo import BLOCCO, CHIAVE, MURO, PORTA, VUOTO, Stato

from .base import ESITI, ESITI_2, Transizione, WorldModel, applica, esito, situazione, situazione2

MAX_COMITATO = 1000


class Linguaggio:
    """Le caratteristiche che il cervello guarda e gli esiti possibili."""

    def __init__(self, valori: list[tuple], esiti: tuple[str, ...], estrai):
        self.valori = valori
        self.esiti = esiti
        self.estrai = estrai  # (stato, azione) -> situazione (tupla)
        self.situazioni = list(itertools.product(*valori))
        self.indice = {s: i for i, s in enumerate(self.situazioni)}
        self.condizioni = []  # (condizione, costo, maschera delle situazioni catturate)
        for cond in itertools.product(*[v + (None,) for v in valori]):
            spec = sum(c is not None for c in cond)
            if spec == 0:
                continue  # "qualsiasi" su tutto equivale al default
            maschera = 0
            for i, s in enumerate(self.situazioni):
                if all(c is None or c == x for c, x in zip(cond, s)):
                    maschera |= 1 << i
            self.condizioni.append((cond, 1 + spec, maschera))
        self.condizioni.sort(key=lambda c: c[1])


FASE1 = Linguaggio([(VUOTO, MURO, BLOCCO)] * 2, ESITI, situazione)
FASE2 = Linguaggio([(VUOTO, MURO, BLOCCO, CHIAVE, PORTA)] * 2 + [(False, True)], ESITI_2, situazione2)


def _bits(m: int):
    while m:
        b = m & -m
        yield b.bit_length() - 1
        m ^= b


def cerca(lingua: Linguaggio, osservati: dict[int, int], extra: int = 2) -> dict[tuple, int]:
    """{comportamento: lunghezza} per le liste compatibili lunghe al massimo minima + extra.

    `osservati` mappa indice di situazione -> indice di esito. Un comportamento è una tupla di indici
    di esito, una per situazione.
    """
    n = len(lingua.situazioni)
    tutte = (1 << n) - 1
    oss_mask = 0
    per_esito = [0] * len(lingua.esiti)
    for i, e in osservati.items():
        oss_mask |= 1 << i
        per_esito[e] |= 1 << i

    @lru_cache(maxsize=None)
    def risolvi(scoperte: int, rimaste: int, budget: int):
        """Assegnazioni possibili delle situazioni `scoperte`: {tupla di (indice, esito): costo}."""
        risultati: dict[tuple, int] = {}
        esiti_rimasti = [e for e in range(len(per_esito)) if per_esito[e] & rimaste]
        k = len(esiti_rimasti)
        # default
        if k <= 1:
            for e in (esiti_rimasti or range(len(per_esito))):
                ass = tuple((i, e) for i in _bits(scoperte))
                risultati[ass] = 0
        if k == 0 or budget < 2 * max(k - 1, 1):
            return risultati
        for cond, costo, cop in lingua.condizioni:
            if costo > budget:
                break
            cattura = cop & scoperte
            oss = cattura & rimaste
            if not oss:
                continue
            e = next((e for e in esiti_rimasti if per_esito[e] & oss), None)
            if per_esito[e] & oss != oss:
                continue  # cattura osservazioni con esiti diversi
            qui = tuple((i, e) for i in _bits(cattura))
            for resto, c in risolvi(scoperte & ~cattura, rimaste & ~cattura, budget - costo).items():
                ass = tuple(sorted(qui + resto))
                tot = costo + c
                if tot < risultati.get(ass, 10**9):
                    risultati[ass] = tot
        return risultati

    budget = 0
    while True:
        trovati = risolvi(tutte, oss_mask, budget)
        if trovati:
            break
        budget += 1
    minimo = min(trovati.values())
    trovati = risolvi(tutte, oss_mask, minimo + extra)
    return {tuple(e for _, e in ass): c for ass, c in trovati.items()}


class CervelloSimbolico2(WorldModel):
    def __init__(self, seme: int = 0, lingua: Linguaggio = FASE2, extra: int = 2):
        self.rng = random.Random(seme)
        self.lingua = lingua
        self.extra = extra
        self.osservati: dict[int, int] = {}
        self._aggiorna()

    def _aggiorna(self):
        tutti = cerca(self.lingua, self.osservati, self.extra)
        self.minimo = min(tutti.values())
        minimi = sorted(b for b, c in tutti.items() if c == self.minimo)
        if getattr(self, "_scelto", None) not in minimi:
            self._scelto = self.rng.choice(minimi)
        comitato = sorted(tutti)
        if len(comitato) > MAX_COMITATO:
            comitato = self.rng.sample(comitato, MAX_COMITATO)
        self.comitato = comitato
        self.n_minimi = len(minimi)
        self._incertezza = {}

    def update(self, transizioni: list[Transizione]) -> None:
        cambiato = False
        for t in transizioni:
            i = self.lingua.indice[self.lingua.estrai(t.prima, t.azione)]
            e = self.lingua.esiti.index(esito(t))
            if self.osservati.get(i) != e:
                self.osservati[i] = e
                cambiato = True
        if cambiato:
            self._aggiorna()

    @property
    def certo(self) -> bool:
        """Il comitato è d'accordo su tutte le situazioni: il cervello sa, non indovina."""
        return all(self.incertezza_indice(i) == 0 for i in range(len(self.lingua.situazioni)))

    def predici_esito(self, sit) -> str:
        return self.lingua.esiti[self._scelto[self.lingua.indice[sit]]]

    def predict(self, stato: Stato, azione: str) -> Stato:
        return applica(stato, azione, self.predici_esito(self.lingua.estrai(stato, azione)))

    def esiti_possibili(self, sit, ignoto: bool = False) -> list[str]:
        """Pianificatore ottimista (chiusura della Fase 3): gli esiti che il cervello ritiene possibili.
        - ignoto=False: quelli previsti da almeno un'ipotesi del comitato (ottimismo sulle ipotesi);
        - ignoto=True: in più, in una situazione mai osservata, qualunque esito (ottimismo sull'ignoto).
        Nelle situazioni osservate è sempre e solo l'esito visto. Il primo è quello del cervello."""
        i = self.lingua.indice[sit]
        scelto = self._scelto[i]
        if i in self.osservati:
            return [self.lingua.esiti[scelto]]
        if ignoto:
            altri = [j for j in range(len(self.lingua.esiti)) if j != scelto]
        else:
            altri = sorted({b[i] for b in self.comitato} - {scelto})
        return [self.lingua.esiti[j] for j in [scelto] + altri]

    def successori_ottimisti(self, stato: Stato, azione: str, ignoto: bool = False) -> list[Stato]:
        sit = self.lingua.estrai(stato, azione)
        visti = []
        for e in self.esiti_possibili(sit, ignoto):
            t = applica(stato, azione, e)
            if t not in visti:
                visti.append(t)
        return visti

    def incertezza_indice(self, i: int) -> float:
        if i not in self._incertezza:
            conteggi: dict[int, int] = {}
            for b in self.comitato:
                conteggi[b[i]] = conteggi.get(b[i], 0) + 1
            self._incertezza[i] = 1 - max(conteggi.values()) / len(self.comitato)
        return self._incertezza[i]

    def uncertainty(self, stato: Stato, azione: str) -> float:
        return self.incertezza_indice(self.lingua.indice[self.lingua.estrai(stato, azione)])
