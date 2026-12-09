"""Cervello 2 (Fase 4): albero di decisione (scikit-learn) che prevede l'esito della mossa.

- Ogni transizione è una riga: feature codificate -> esito. Le righe uguali si contano con un peso.
- L'albero principale (su tutti i dati, cresciuto finché i gruppi sono puri) fa le previsioni.
- L'incertezza è il disaccordo di un insieme di N alberi addestrati su ricampionamenti delle
  transizioni viste (bagging, pesi multinomiali): 1 - quota del voto più frequente.
- Si riaddestra l'albero principale solo quando compare una riga nuova; l'insieme anche quando si
  rivede una riga su cui l'insieme era in disaccordo (così l'incertezza su ciò che si è rivisto cala).
- Per velocità gli alberi addestrati vengono letti come array e percorsi in Python puro, con una
  memoria delle previsioni per riga.
"""
from __future__ import annotations

import random

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from mondo import Stato

from .base import ESITI_2, NULLA, Transizione, WorldModel, applica, esito

N_ALBERI = 10


class _Albero:
    """Un albero addestrato, percorso senza scikit-learn."""

    def __init__(self, clf: DecisionTreeClassifier):
        t = clf.tree_
        self.sx, self.dx = t.children_left.tolist(), t.children_right.tolist()
        self.feat, self.soglia = t.feature.tolist(), t.threshold.tolist()
        classi = clf.classes_.tolist()
        self.esito = [classi[int(np.argmax(v))] for v in t.value[:, 0, :]]
        self.foglie = int(t.n_leaves)

    def __call__(self, x) -> int:
        n = 0
        while self.sx[n] != -1:
            n = self.sx[n] if x[self.feat[n]] <= self.soglia[n] else self.dx[n]
        return self.esito[n]


class CervelloAlbero(WorldModel):
    def __init__(self, seme: int = 0, feature: str = "giuste", n_alberi: int = N_ALBERI):
        from feature import FEATURE
        self.seme = seme
        self.rng = random.Random(seme)
        self.np_rng = np.random.RandomState(self.rng.randrange(2**31))
        self.fx = FEATURE[feature]
        self.n_alberi = n_alberi
        self.osservati: dict[tuple, int] = {}  # riga -> esito (indice in ESITI_2)
        self.conteggi: dict[tuple, int] = {}
        self.esito_iniziale = self.rng.randrange(len(ESITI_2))
        self.principale = None
        self.insieme: list[_Albero] = []
        self._prev, self._inc = {}, {}

    # --- apprendimento ---
    def _addestra_principale(self):
        righe = list(self.osservati)
        clf = DecisionTreeClassifier(random_state=self.rng.randrange(2**31))
        clf.fit(np.array(righe), [self.osservati[r] for r in righe],
                sample_weight=[self.conteggi[r] for r in righe])
        self._clf = clf
        self.principale = _Albero(clf)
        self._prev = {}

    def _addestra_insieme(self):
        righe = list(self.osservati)
        X, y = np.array(righe), np.array([self.osservati[r] for r in righe])
        p = np.array([self.conteggi[r] for r in righe], dtype=float)
        n = int(p.sum())
        p /= p.sum()
        self.insieme = []
        for _ in range(self.n_alberi):
            w = self.np_rng.multinomial(n, p)
            m = w > 0
            clf = DecisionTreeClassifier(random_state=self.np_rng.randint(2**31))
            clf.fit(X[m], y[m], sample_weight=w[m])
            self.insieme.append(_Albero(clf))
        self._inc = {}

    def update(self, transizioni: list[Transizione]) -> None:
        nuova = rivista_incerta = False
        for t in transizioni:
            r = self.fx(t.prima, t.azione)
            e = ESITI_2.index(esito(t))
            if r not in self.osservati or self.osservati[r] != e:
                nuova = True
            elif self._incertezza_riga(r) > 0:
                rivista_incerta = True
            self.osservati[r] = e
            self.conteggi[r] = self.conteggi.get(r, 0) + 1
        if nuova:
            self._addestra_principale()
        if nuova or rivista_incerta:
            self._addestra_insieme()

    # --- previsione ---
    def _esito_riga(self, r) -> int:
        if self.principale is None:
            return self.esito_iniziale
        e = self._prev.get(r)
        if e is None:
            e = self._prev[r] = self.principale(r)
        return e

    def predici_esito_grezze(self, g) -> str:
        return ESITI_2[self._esito_riga(self.fx.codifica_grezze(g))]

    def predict(self, stato: Stato, azione: str) -> Stato:
        return applica(stato, azione, ESITI_2[self._esito_riga(self.fx(stato, azione))])

    # --- incertezza ---
    def _voti(self, r) -> dict[int, int]:
        voti: dict[int, int] = {}
        for a in self.insieme:
            e = a(r)
            voti[e] = voti.get(e, 0) + 1
        return voti

    def _incertezza_riga(self, r) -> float:
        if not self.insieme:
            return 1.0
        v = self._inc.get(r)
        if v is None:
            voti = self._voti(r)
            v = self._inc[r] = 1 - max(voti.values()) / len(self.insieme)
        return v

    def uncertainty(self, stato: Stato, azione: str) -> float:
        return self._incertezza_riga(self.fx(stato, azione))

    @property
    def certo(self) -> bool:
        return bool(self.insieme) and all(v == 0 for v in self._inc.values())

    # --- pianificatore ottimista (come nella Fase 3) ---
    def successori_ottimisti(self, stato: Stato, azione: str, ignoto: bool = False) -> list[Stato]:
        r = self.fx(stato, azione)
        scelto = self._esito_riga(r)
        if r in self.osservati:
            esiti = [scelto]
        elif ignoto or not self.insieme:
            esiti = [scelto] + [j for j in range(len(ESITI_2)) if j != scelto]
        else:
            esiti = [scelto] + sorted(set(self._voti(r)) - {scelto})
        visti = []
        for e in esiti:
            t = applica(stato, azione, ESITI_2[e])
            if t not in visti:
                visti.append(t)
        return visti

    # --- lettura ---
    def foglie(self) -> int:
        return self.principale.foglie if self.principale else 1

    def feature_usate(self) -> set[str]:
        if self.principale is None:
            return set()
        return {self.fx.colonne[f].split("=")[0] for f in self.principale.feat if f >= 0}

    def testo(self) -> str:
        if self.principale is None:
            return f"(nessun dato: prevede sempre {ESITI_2[self.esito_iniziale]})"
        return export_text(self._clf, feature_names=self.fx.colonne,
                           class_names=[ESITI_2[c] for c in self._clf.classes_])
