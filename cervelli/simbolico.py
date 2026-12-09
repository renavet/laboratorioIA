"""Cervello 1: il modello simbolico con spazio delle versioni.

Idea in quattro righe:
- Un'ipotesi è una lista di al massimo 3 regole "SE davanti=... E dietro=... ALLORA esito", controllate
  in ordine, più un esito di default. Ogni condizione è un tipo preciso o "qualsiasi".
- Molte liste si comportano allo stesso modo sulle 9 situazioni: le raggruppiamo per COMPORTAMENTO
  (la tupla dei 9 esiti) e per ciascuno teniamo la lunghezza della lista più corta che lo produce.
- Imparare = eliminare i comportamenti smentiti da una transizione osservata (spazio delle versioni).
- Prevedere = usare un comportamento di lunghezza minima tra quelli rimasti (rasoio di Occam).
  Pareggi: se più comportamenti minimi sono rimasti, se ne sceglie uno a caso con il seme
  (decisione dell'8 dic 2026), e lo si tiene finché resta compatibile e minimo.

Scelte di progetto dichiarate:
- Lunghezza di un'ipotesi = numero di regole + numero di condizioni specificate (non "qualsiasi").
  Così "SE davanti=muro" è più corta di "SE davanti=muro E dietro=vuoto".
- L'incertezza conta i COMPORTAMENTI distinti, non le liste: due liste equivalenti sono la stessa
  spiegazione.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache

from mondo import BLOCCO, MURO, VUOTO, Stato

from .base import ESITI, NULLA, SI_MUOVE_AGENTE, SI_MUOVONO_ENTRAMBI, Transizione, WorldModel, applica, esito, situazione

TIPI = (VUOTO, MURO, BLOCCO)
QUALSIASI = None
SITUAZIONI = tuple(itertools.product(TIPI, TIPI))  # 9 coppie (davanti, dietro), ordine fisso
INDICE = {s: i for i, s in enumerate(SITUAZIONI)}
MAX_REGOLE = 3

# La regola vera del mondo, nel linguaggio delle ipotesi (serve ai test, non al cervello).
REGOLA_VERA = (
    ((MURO, QUALSIASI), NULLA),
    ((BLOCCO, VUOTO), SI_MUOVONO_ENTRAMBI),
    ((BLOCCO, QUALSIASI), NULLA),
)
DEFAULT_VERO = SI_MUOVE_AGENTE


def _soddisfa(cond, sit) -> bool:
    return all(c is QUALSIASI or c == v for c, v in zip(cond, sit))


def comportamento(regole, default) -> tuple[str, ...]:
    """I 9 esiti che una lista di regole prevede, nell'ordine di SITUAZIONI."""
    out = []
    for sit in SITUAZIONI:
        for cond, e in regole:
            if _soddisfa(cond, sit):
                out.append(e)
                break
        else:
            out.append(default)
    return tuple(out)


def lunghezza(regole) -> int:
    return sum(1 + sum(c is not QUALSIASI for c in cond) for cond, _ in regole)


@lru_cache(maxsize=1)
def tutti_i_comportamenti() -> dict[tuple[str, ...], int]:
    """Enumera tutte le liste fino a MAX_REGOLE e restituisce {comportamento: lunghezza minima}.

    Calcolato una volta sola (circa 340.000 liste, qualche secondo).
    """
    condizioni = list(itertools.product(TIPI + (QUALSIASI,), repeat=2))
    regole_singole = [(c, e) for c in condizioni for e in ESITI]
    migliori: dict[tuple[str, ...], int] = {}
    for k in range(MAX_REGOLE + 1):
        for lista in itertools.product(regole_singole, repeat=k):
            lung = lunghezza(lista)
            for default in ESITI:
                b = comportamento(lista, default)
                if lung < migliori.get(b, 10**9):
                    migliori[b] = lung
    return migliori


class CervelloSimbolico(WorldModel):
    def __init__(self, seme: int = 0):
        self.rng = random.Random(seme)
        self.spazio: dict[tuple[str, ...], int] = dict(tutti_i_comportamenti())
        self.visti: dict[tuple[str, str], str] = {}
        self._scelto: tuple[str, ...] | None = None
        self._cache_incertezza: dict[tuple[str, str], float] | None = None

    # --- apprendimento ---
    def update(self, transizioni: list[Transizione]) -> None:
        cambiato = False
        for t in transizioni:
            sit = situazione(t.prima, t.azione)
            e = esito(t)
            if self.visti.get(sit) == e:
                continue
            self.visti[sit] = e
            i = INDICE[sit]
            self.spazio = {b: l for b, l in self.spazio.items() if b[i] == e}
            cambiato = True
        if cambiato:
            self._cache_incertezza = None
            if self._scelto not in self.spazio or self.spazio[self._scelto] != self.lunghezza_minima():
                self._scelto = None

    # --- previsione ---
    def lunghezza_minima(self) -> int:
        return min(self.spazio.values())

    def ipotesi_scelta(self) -> tuple[str, ...]:
        if self._scelto is None:
            m = self.lunghezza_minima()
            minimi = sorted(b for b, l in self.spazio.items() if l == m)  # ordinati: riproducibile
            self._scelto = self.rng.choice(minimi)
        return self._scelto

    def predici_esito(self, sit: tuple[str, str]) -> str:
        return self.ipotesi_scelta()[INDICE[sit]]

    def predict(self, stato: Stato, azione: str) -> Stato:
        return applica(stato, azione, self.predici_esito(situazione(stato, azione)))

    # --- incertezza ---
    def incertezza_situazione(self, sit: tuple[str, str]) -> float:
        """Frazione dei comportamenti rimasti che NON sta con la maggioranza in quella situazione."""
        if self._cache_incertezza is None:
            self._cache_incertezza = {}
            n = len(self.spazio)
            for s in SITUAZIONI:
                i = INDICE[s]
                conteggi = {e: 0 for e in ESITI}
                for b in self.spazio:
                    conteggi[b[i]] += 1
                self._cache_incertezza[s] = 1 - max(conteggi.values()) / n
        return self._cache_incertezza[sit]

    def uncertainty(self, stato: Stato, azione: str) -> float:
        return self.incertezza_situazione(situazione(stato, azione))
