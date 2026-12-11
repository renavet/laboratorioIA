"""Fase 7: la curiosità a errore di previsione, la versione ingenua del laboratorio.

Si avvolge un cervello qualsiasi: per ogni situazione (quella che vede il cervello) si tiene l'errore medio
delle previsioni che il cervello ha fatto lì, misurato PRIMA di imparare dalla transizione. Il valore di
un'azione è quell'errore medio; 1 se la situazione non è mai stata vista. L'involucro espone la stessa
interfaccia del cervello (update, predict, uncertainty, osservati), così la pianificazione della Fase 3
(CuriositaPianificata) lo usa senza cambiare: "incerto" vuol dire "errore atteso maggiore di zero".
"""
from __future__ import annotations

from mondo import Stato

from cervelli.base import Transizione, situazione2


class CuriositaErrore:
    def __init__(self, cervello):
        self.cervello = cervello
        self.errori: dict[tuple, list[int]] = {}  # situazione -> [errori, previsioni]

    def _sit(self, stato, azione):
        lingua = getattr(self.cervello, "lingua", None)
        return lingua.estrai(stato, azione) if lingua is not None else situazione2(stato, azione)

    @property
    def osservati(self):
        return self.cervello.osservati

    def update(self, transizioni: list[Transizione]) -> None:
        for t in transizioni:
            sbagliato = int(self.cervello.predict(t.prima, t.azione) != t.dopo)
            conto = self.errori.setdefault(self._sit(t.prima, t.azione), [0, 0])
            conto[0] += sbagliato
            conto[1] += 1
            self.cervello.update([t])

    def predict(self, stato: Stato, azione: str) -> Stato:
        return self.cervello.predict(stato, azione)

    def uncertainty(self, stato: Stato, azione: str) -> float:
        conto = self.errori.get(self._sit(stato, azione))
        return 1.0 if conto is None else conto[0] / conto[1]
