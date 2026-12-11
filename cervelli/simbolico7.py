"""Fase 7: cervelli simbolici nel mondo con la TV rumorosa.

Il linguaggio della Fase 2 si allarga: la casella davanti o dietro può essere una TV, e gli esiti
comprendono "la TV passa al canale k". Due cervelli:

- deterministico (caso=False): il cervello della Fase 2 così com'è. Per ogni situazione ricorda solo
  l'ultimo esito visto; alla TV l'esito cambia di continuo e la ricerca riparte ogni volta.
- con caso (caso=True): se in una situazione ha visto due esiti diversi, la situazione vale "casuale",
  un esito in più che le regole possono usare ("SE davanti è tv ALLORA casuale"). Dove l'ipotesi scelta
  dice "casuale" prevede l'esito visto più spesso lì (o, se la situazione non è mai stata vista, quello
  visto più spesso nelle situazioni casuali). L'incertezza resta il disaccordo del comitato: su una
  situazione casuale tutte le ipotesi concordano, quindi è zero (il caso non è ignoranza).
"""
from __future__ import annotations

from collections import Counter

from mondo import BLOCCO, CHIAVE, MURO, PORTA, TV, VUOTO, Stato

from .base import ESITI_7, NULLA, Transizione, applica, esito, situazione2
from .simbolico2 import CervelloSimbolico2, Linguaggio

CASUALE = "casuale"
VALORI_7 = [(VUOTO, MURO, BLOCCO, CHIAVE, PORTA, TV)] * 2 + [(False, True)]


def situazione7(stato: Stato, azione: str) -> tuple:
    """Come situazione2, ma davanti a una TV il cervello guarda solo la TV (conoscenza di base dichiarata:
    ciò che sta dietro e la tasca non contano). Senza questa scelta il cervello deterministico, che
    insegue il rumore, ha bisogno di un'eccezione per ogni combinazione e la ricerca esplode."""
    sit = situazione2(stato, azione)
    return (TV, MURO, False) if sit[0] == TV else sit


FASE7 = Linguaggio(VALORI_7, ESITI_7, situazione7)
FASE7_CASO = Linguaggio(VALORI_7, ESITI_7 + (CASUALE,), situazione7)


class CervelloSimbolico7(CervelloSimbolico2):
    def __init__(self, seme: int = 0, caso: bool = False, extra: int = 2):
        self.caso = caso
        self.visti: dict[int, Counter] = {}
        self.cambi = 0  # quante volte cambia l'ipotesi scelta (costo di ricerca)
        super().__init__(seme, FASE7_CASO if caso else FASE7, extra)

    def _aggiorna(self):
        prima = getattr(self, "_scelto", None)
        super()._aggiorna()
        if prima is not None and self._scelto != prima:
            self.cambi += 1

    def update(self, transizioni: list[Transizione]) -> None:
        if not self.caso:
            return super().update(transizioni)
        lingua, cambiato = self.lingua, False
        for t in transizioni:
            i = lingua.indice[lingua.estrai(t.prima, t.azione)]
            cont = self.visti.setdefault(i, Counter())
            cont[esito(t)] += 1
            e = lingua.esiti.index(CASUALE if len(cont) > 1 else next(iter(cont)))
            if self.osservati.get(i) != e:
                self.osservati[i] = e
                cambiato = True
        if cambiato:
            self._aggiorna()

    def casuale(self, sit) -> bool:
        """L'ipotesi scelta dice che in questa situazione decide il caso."""
        return self.caso and self.lingua.esiti[self._scelto[self.lingua.indice[sit]]] == CASUALE

    def predici_esito(self, sit) -> str:
        e = super().predici_esito(sit)
        if e != CASUALE:
            return e
        i = self.lingua.indice[sit]
        cont = self.visti.get(i)
        if not cont:
            cont = Counter()
            for j, c in self.visti.items():
                if len(c) > 1:
                    cont.update(c)
        return cont.most_common(1)[0][0] if cont else NULLA

    def predict(self, stato: Stato, azione: str) -> Stato:
        return applica(stato, azione, self.predici_esito(self.lingua.estrai(stato, azione)))

    def false_casuali(self) -> int:
        """Situazioni senza TV davanti che l'ipotesi scelta dichiara casuali."""
        if not self.caso:
            return 0
        k = self.lingua.esiti.index(CASUALE)
        return sum(1 for s, e in zip(self.lingua.situazioni, self._scelto) if e == k and s[0] != TV)
