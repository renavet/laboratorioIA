"""Interfaccia comune dei cervelli e vocabolario della Fase 1.

Tutti i cervelli (simbolico, albero, rete, LLM, evolutivo) espongono update, predict e uncertainty.
Così esplorazione, pianificazione ed esperimenti si scrivono una volta sola.

Scelta di progetto dichiarata (conoscenza di base): nella Fase 1 il cervello vede il mondo solo
attraverso la `situazione`, cioè la coppia (davanti, dietro) nella direzione dell'azione.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

from mondo import BLOCCO, CHIAVE, DIREZIONI, PORTA, TV, Stato, cella

# I tre esiti possibili di un'azione.
SI_MUOVE_AGENTE = "agente"
SI_MUOVONO_ENTRAMBI = "entrambi"
NULLA = "nulla"
ESITI = (SI_MUOVE_AGENTE, SI_MUOVONO_ENTRAMBI, NULLA)
# Fase 2: due esiti in più.
RACCOGLIE = "raccoglie"
APRE = "apre"
ESITI_2 = ESITI + (RACCOGLIE, APRE)
# Fase 7: la TV cambia canale (i canali sono due: 0 e 1).
CAMBIA_CANALE = "cambia canale"
ESITI_7 = ESITI_2 + (CAMBIA_CANALE,)


class Transizione(NamedTuple):
    prima: Stato
    azione: str
    dopo: Stato


def situazione2(stato: Stato, azione: str) -> tuple[str, str, bool]:
    """Fase 2: (davanti, dietro, chiave in tasca)."""
    return situazione(stato, azione) + (stato.tasca > 0,)


def situazione(stato: Stato, azione: str) -> tuple[str, str]:
    """(davanti, dietro): i tipi delle due caselle nella direzione dell'azione."""
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    return cella(stato, (x + dx, y + dy)), cella(stato, (x + 2 * dx, y + 2 * dy))


def esito(t: Transizione) -> str:
    """Classifica una transizione osservata in uno degli esiti."""
    if t.dopo.canale != t.prima.canale:
        return CAMBIA_CANALE
    if t.dopo.agente == t.prima.agente:
        return NULLA
    if t.dopo.tasca > t.prima.tasca:
        return RACCOGLIE
    if t.dopo.porte != t.prima.porte:
        return APRE
    if t.dopo.blocchi != t.prima.blocchi:
        return SI_MUOVONO_ENTRAMBI
    return SI_MUOVE_AGENTE


def applica(stato: Stato, azione: str, e: str) -> Stato:
    """Lo stato che risulterebbe se l'azione avesse l'esito `e`. Serve ai cervelli che prevedono esiti."""
    if e == NULLA:
        return stato
    dx, dy = DIREZIONI[azione]
    if e == CAMBIA_CANALE:  # Fase 7: cambia canale solo spingendo una TV; altrove non succede nulla
        x, y = stato.agente
        if cella(stato, (x + dx, y + dy)) != TV:
            return stato
        return Stato(stato.larghezza, stato.altezza, stato.agente, stato.muri, stato.blocchi, stato.chiavi,
                     stato.porte, stato.tasca, stato.tv, 1 - stato.canale)
    x, y = stato.agente
    davanti, dietro = (x + dx, y + dy), (x + 2 * dx, y + 2 * dy)
    blocchi, chiavi, porte, tasca = stato.blocchi, stato.chiavi, stato.porte, stato.tasca
    # Un esito previsto dove non ha senso (spinta senza blocco, raccolta senza chiave...) diventa solo movimento.
    if e == SI_MUOVONO_ENTRAMBI and cella(stato, davanti) == BLOCCO:
        blocchi = (blocchi - {davanti}) | {dietro}
    elif e == RACCOGLIE and cella(stato, davanti) == CHIAVE:
        chiavi, tasca = chiavi - {davanti}, tasca + 1
    elif e == APRE and cella(stato, davanti) == PORTA:
        porte, tasca = porte - {davanti}, max(tasca - 1, 0)
    return Stato(stato.larghezza, stato.altezza, davanti, stato.muri, blocchi, chiavi, porte, tasca,
                 stato.tv, stato.canale)


class WorldModel(ABC):
    """Un cervello: impara dalle transizioni, prevede, dice quanto è incerto."""

    @abstractmethod
    def update(self, transizioni: list[Transizione]) -> None:
        """Aggiunge nuove transizioni osservate a ciò che il cervello sa."""

    @abstractmethod
    def predict(self, stato: Stato, azione: str) -> Stato:
        """Lo stato successivo previsto."""

    @abstractmethod
    def uncertainty(self, stato: Stato, azione: str) -> float:
        """Incertezza epistemica in [0, 1]: 0 = tutte le ipotesi concordano."""
