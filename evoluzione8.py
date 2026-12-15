"""Fase 8: idoneità di un insieme di primitive e i metodi di ricerca (evoluzione con e senza specie,
caso, aggiunta golosa).

Idoneità di un insieme: per ogni mondo e seme si addestra un albero di decisione (scikit-learn,
cresciuto finché i gruppi sono puri) sulle prime n transizioni dell'esplorazione registrata, per n =
200, 400, ..., 3000, e si misura l'accuratezza sull'insieme di test del mondo (media sui gruppi di
situazioni). L'idoneità è la media di tutte queste accuratezze: l'area sotto la curva di apprendimento.
"""
from __future__ import annotations

import random

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from primitive8 import N_PRIMITIVE, colonne, insieme_di_test, registra

PASSI, OGNI = 3000, 200


class Valutatore:
    def __init__(self, mondi, semi, passi: int = PASSI, ogni: int = OGNI, seme_test: int = 0):
        self.mondi, self.semi = tuple(mondi), tuple(semi)
        self.punti = list(range(ogni, passi + 1, ogni))
        self.dati = {(m, s): registra(m, s, passi) for m in self.mondi for s in self.semi}
        self.test = {m: insieme_di_test(m, seme_test) for m in self.mondi}
        self.memo: dict[frozenset, float] = {}

    def curva(self, insieme, mondo, seme) -> list[float]:
        x, y = self.dati[(mondo, seme)]
        xt, yt, gruppi = self.test[mondo]
        cols = colonne(insieme)
        n_gruppi = gruppi.max() + 1
        conta = np.bincount(gruppi, minlength=n_gruppi)
        out = []
        for n in self.punti:
            if cols:
                albero = DecisionTreeClassifier(random_state=0).fit(x[:n, cols], y[:n])
                prev = albero.predict(xt[:, cols])
            else:  # nessuna primitiva: l'esito più frequente
                prev = np.full(len(yt), np.bincount(y[:n]).argmax())
            giusti = np.bincount(gruppi, weights=(prev == yt), minlength=n_gruppi)
            out.append(float(np.mean(giusti / conta)))
        return out

    def per_mondo(self, insieme) -> dict[str, float]:
        """Idoneità mondo per mondo (media sui semi)."""
        return {m: float(np.mean([np.mean(self.curva(insieme, m, s)) for s in self.semi])) for m in self.mondi}

    def __call__(self, insieme) -> float:
        insieme = frozenset(insieme)
        if insieme not in self.memo:
            self.memo[insieme] = float(np.mean([np.mean(self.curva(insieme, m, s))
                                                for m in self.mondi for s in self.semi]))
        return self.memo[insieme]


class Contatore:
    """Conta le valutazioni di un metodo (insiemi diversi) e ricorda la migliore idoneità via via."""

    def __init__(self, valuta):
        self.valuta = valuta
        self.visti: dict[frozenset, float] = {}
        self.storia: list[float] = []  # migliore idoneità dopo ogni valutazione nuova
        self.migliore = (None, -1.0)

    def __call__(self, insieme) -> float:
        insieme = frozenset(insieme)
        if insieme not in self.visti:
            f = self.valuta(insieme)
            self.visti[insieme] = f
            if f > self.migliore[1]:
                self.migliore = (insieme, f)
            self.storia.append(self.migliore[1])
        return self.visti[insieme]


# ------------------------------------------------------------------ evoluzione
def _casuale(rng, minimo=2, massimo=6):
    return frozenset(rng.sample(range(N_PRIMITIVE), rng.randint(minimo, massimo)))


def _vicine(p):
    """Caselle confinanti con la casella p (per la mutazione "sposta")."""
    from primitive8 import CASELLE
    if p >= len(CASELLE):
        return []
    a, l = CASELLE[p]
    return [CASELLE.index((a + da, l + dl)) for da, dl in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if (a + da, l + dl) in CASELLE]


def muta(insieme, rng):
    s = set(insieme)
    mossa = rng.choice(("aggiungi", "togli", "sposta"))
    fuori = [p for p in range(N_PRIMITIVE) if p not in s]
    if mossa == "aggiungi" or not s:
        s.add(rng.choice(fuori))
    elif mossa == "togli":
        s.discard(rng.choice(sorted(s)))
    else:
        p = rng.choice(sorted(s))
        nuove = [q for q in _vicine(p) if q not in s]
        if nuove:
            s.discard(p)
            s.add(rng.choice(nuove))
        else:
            s.add(rng.choice(fuori))
    return frozenset(s)


def incrocia(a, b, rng):
    return frozenset(p for p in a | b if (p in a and p in b) or rng.random() < 0.5)


def stessa_specie(a, b) -> bool:
    return len(a & b) >= 0.5 * max(len(a), len(b), 1)


def specie(popolazione):
    """Raggruppa: ogni insieme va nella prima specie il cui rappresentante gli somiglia."""
    rappresentanti, assegnate = [], []
    for ind in popolazione:
        for k, r in enumerate(rappresentanti):
            if stessa_specie(ind, r):
                assegnate.append(k)
                break
        else:
            rappresentanti.append(ind)
            assegnate.append(len(rappresentanti) - 1)
    return assegnate


def evolvi(valuta, seme, con_specie=True, popolazione=24, generazioni=40, elite=2, torneo=3,
           p_incrocio=0.5, iniziale=None):
    """Restituisce il Contatore (storia e migliore). `iniziale`: popolazione di partenza facoltativa."""
    rng = random.Random(seme)
    conta = Contatore(valuta)
    pop = list(iniziale) if iniziale else [_casuale(rng) for _ in range(popolazione)]
    numero_specie = []
    for _ in range(generazioni):
        grezze = [conta(i) for i in pop]
        if con_specie:
            sp = specie(pop)
            dim = {k: sp.count(k) for k in set(sp)}
            adattate = [g / dim[k] for g, k in zip(grezze, sp)]
            numero_specie.append(len(dim))
        else:
            adattate = grezze
        ordine = sorted(range(len(pop)), key=lambda i: -grezze[i])
        nuova = [pop[i] for i in ordine[:elite]]
        while len(nuova) < popolazione:
            def scegli():
                return pop[max(rng.sample(range(len(pop)), torneo), key=lambda i: adattate[i])]
            figlio = incrocia(scegli(), scegli(), rng) if rng.random() < p_incrocio else scegli()
            figlio = muta(figlio, rng)
            nuova.append(figlio)
        pop = nuova
    for i in pop:
        conta(i)
    conta.numero_specie = numero_specie
    return conta


def esaustiva(valuta, massimo=3):
    """Tutti gli insiemi con al più `massimo` primitive (verità di riferimento)."""
    from itertools import combinations
    conta = Contatore(valuta)
    for k in range(massimo + 1):
        for c in combinations(range(N_PRIMITIVE), k):
            conta(frozenset(c))
    return conta


def ricerca_casuale(valuta, seme, valutazioni=960):
    rng = random.Random(seme)
    conta = Contatore(valuta)
    tentativi = 0
    while len(conta.visti) < valutazioni and tentativi < 50 * valutazioni:
        tentativi += 1
        conta(_casuale(rng, 1, 10))
    return conta


def aggiunta_golosa(valuta, soglia=0.001):
    conta = Contatore(valuta)
    attuale, f = frozenset(), conta(frozenset())
    while True:
        prove = [(conta(attuale | {p}), p) for p in range(N_PRIMITIVE) if p not in attuale]
        if not prove:
            break
        g, p = max(prove)
        if g <= f + soglia:
            break
        attuale, f = attuale | {p}, g
    conta.scelto = attuale
    return conta
