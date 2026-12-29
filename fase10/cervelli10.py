"""Fase 10: il cervello "almeno k".

Per ogni azione l'ipotesi è: un CONTESTO C (sottoinsieme di {davanti, mano}) e, per ogni valore del contesto, un
esito che si ottiene se alcune quantità arrivano almeno a una soglia, altrimenti "nulla". Per esempio
"crea piccone di legno: assi >= 3, bastoni >= 2, tavolo vicino -> piccone di legno +1, assi -3, bastoni -2".

Conoscenza di base dichiarata: avere più materiale non fa mai fallire un'azione (monotonia), i requisiti si sommano
(congiunzione), ciò che un'azione spende bisogna averlo (se "assi -3", allora assi >= 3) e ciò che trasforma bisogna
averlo davanti (se "aria -> tavolo", allora davanti c'è aria). Allora per ogni contesto bastano due cose:
- L, il minimo per componente delle situazioni riuscite: chi ha almeno L riesce di certo;
- i fallimenti massimali: chi, contando solo ciò che sta sotto L, non ha più di un fallimento, fallisce di certo.
In mezzo c'è l'incerto, ed è lì che la curiosità va a provare.
Requisiti: il più piccolo insieme di caratteristiche (scelta golosa) che, con le quantità spese, spiega tutti i fallimenti; soglia = L.
Contesto: quello con costo minimo = contesti visti + COSTO_ECCEZIONE x eccezioni (esiti diversi dal più frequente e
fallimenti sopra L); la mano può contare per alcune cose davanti e non per altre. A parità vince il più semplice.

Cervelli di confronto, che imparano dagli stessi passi: `Albero10` (albero di decisione di scikit-learn) e
`simbolico9` (il cervello a tabelle della Fase 9, con le quantità come valori separati).
"""
from __future__ import annotations

import importlib.util
import os
from collections import Counter

import numpy as np

from . import mondo10 as M

CONTESTI = ((), (0,), (1,), (0, 1))
COSTO_ECCEZIONE = 3
CONFERME = 3
INF = 99


def consumi(esito) -> dict:
    """{indice della quantità: quanto se ne spende}: ciò che si spende bisogna averlo."""
    out = {}
    for parte in esito:
        nome, _, n = parte.rpartition(" ")
        if n.startswith("-") and nome in M.OGGETTI:
            out[M.OGGETTI.index(nome)] = min(int(n[1:]), M.MAX_Q)
    return out


def bersaglio(esito):
    """Il blocco che un esito "X -> Y" trasforma: per averlo bisogna avere X davanti (None se non trasforma nulla)."""
    for parte in esito:
        if " -> " in parte:
            return M.BLOCCHI.index(parte.split(" -> ")[0])
    return None


def _livelli(v):
    return np.digitize(v, (1, 3, 8))


class Gruppo:
    """Ciò che si è visto per un'azione in un contesto."""

    def __init__(self):
        self.esiti = Counter()     # esiti non vuoti
        self.L = None              # minimo delle situazioni riuscite
        self.falliti = np.zeros((0, M.N_CAR - 2), dtype=np.int16)  # solo i massimali
        self.contraddizioni = 0
        self._req = None

    def aggiungi(self, v: np.ndarray, e: tuple):
        if e:
            self.esiti[e] += 1
            nuovo = v.copy() if self.L is None else np.minimum(self.L, v)
            if self.L is None or (nuovo != self.L).any():
                self.L, self._req = nuovo, None
                sopra = (self.falliti >= self.L).all(axis=1)
                if sopra.any():
                    self.contraddizioni += int(sopra.sum())
                    self.falliti = self.falliti[~sopra]
        elif self.L is not None and (v >= self.L).all():
            self.contraddizioni += 1
        elif not (self.falliti >= v).all(axis=1).any():
            self.falliti = np.vstack([self.falliti[~(self.falliti <= v).all(axis=1)], v])
            self._req = None

    @property
    def eccezioni(self) -> int:
        n = sum(self.esiti.values())
        return n - max(self.esiti.values(), default=0) + self.contraddizioni

    def esito(self) -> tuple:
        return min(self.esiti, key=lambda e: (-self.esiti[e], len(e), e)) if self.esiti else ()

    def requisiti(self) -> dict:
        """{indice della quantità: soglia} (indici senza le due categoriche)."""
        if self._req is None:
            req = {}
            if self.L is not None:
                req = consumi(self.esito())
                manca = self.falliti < self.L  # fallimenti x caratteristiche
                resto = np.ones(len(manca), dtype=bool)
                for j, k in req.items():
                    resto &= self.falliti[:, j] >= k
                while resto.any():
                    n = manca[resto].sum(axis=0)
                    # quella che spiega più fallimenti; a parità la soglia più piccola (la regola più corta)
                    j = min(np.flatnonzero(n == n.max()), key=lambda j: (self.L[j], j))
                    req[int(j)] = int(self.L[j])
                    resto &= ~manca[:, j]
            self._req = req
        return self._req

    def riesce(self, v) -> bool:
        return self.L is not None and all(v[j] >= k for j, k in self.requisiti().items())

    def incerto(self, v) -> float:
        """0 = già deciso; 1 = nessuna riuscita ancora e mai provato con tanto; 0.5 = su una soglia di un requisito
        ancora larga; 0.1 = solo su caratteristiche che finora non hanno contato."""
        if self.L is None:
            if (self.falliti >= v).all(axis=1).any():
                return 0.0
            # si riprova quando due quantità, a questi livelli (1-2, 3-7, 8 o più), non sono mai state viste insieme
            # in un fallimento (il sospetto sulle coppie della Fase 9b-bis), non a ogni pezzo in più
            c = np.flatnonzero(v)
            alto = (_livelli(self.falliti[:, c]) >= _livelli(v[c])).astype(int)
            return 0.1 if (alto.T @ alto > 0).all() else 1.0
        if (v >= self.L).all():
            return 0.0
        vL = np.minimum(v, self.L)
        if (np.minimum(self.falliti, self.L) >= vL).all(axis=1).any():
            return 0.0
        return 0.1 if self.riesce(v) else 0.5


class CervelloSoglie:
    nome = "almeno k"

    def __init__(self, ricontrolla=True):
        self.ricontrolla = ricontrolla  # False = com'era nella 10a; True dalla 10a-bis
        self.gruppi = [{C: {} for C in CONTESTI} for _ in range(M.N_AZIONI)]
        self.divisi = [None] * M.N_AZIONI  # vedi _scegli_contesto
        self.usati = [{} for _ in range(M.N_AZIONI)]  # {contesto (davanti o None, mano o None): Gruppo}
        self.coppie = [set() for _ in range(M.N_AZIONI)]
        self.esiti = [set() for _ in range(M.N_AZIONI)]

    def update(self, passi):
        for sit, a, e in passi:
            v = np.array(sit[2:], dtype=np.int16)
            for C, g in self.gruppi[a].items():
                g.setdefault(tuple(sit[i] for i in C), Gruppo()).aggiungi(v, e)
            self.coppie[a].add(sit[:2])
            if e:
                self.esiti[a].add(e)
            self._scegli_contesto(a)

    def _scegli_contesto(self, a):
        """Tre forme: nessun contesto; solo la mano; un ramo per ogni cosa davanti, e dentro ciascun ramo la mano
        conta oppure no (come la forma "per bersaglio" della Fase 9)."""
        costo = lambda gruppi: sum(1 + COSTO_ECCEZIONE * g.eccezioni for g in gruppi)
        g = self.gruppi[a]
        per_b = {}
        for (b, m), x in g[(0, 1)].items():
            per_b.setdefault(b, {})[m] = x
        rami, tot = {}, 0
        for (b,), x in g[(0,)].items():
            uno, tanti = costo([x]), costo(per_b[b].values())
            if uno <= tanti:
                rami[(b, None)] = x
            else:
                rami.update({(b, m): y for m, y in per_b[b].items()})
            tot += min(uno, tanti)
        forme = [(costo(g[()].values()), "sempre", {(None, None): x for x in g[()].values()}),
                 (costo(g[(1,)].values()), "mano", {(None, m): x for (m,), x in g[(1,)].items()}),
                 (tot, "davanti", rami)]
        _, self.divisi[a], self.usati[a] = min(forme, key=lambda f: f[0])  # a parità la forma più semplice

    def gruppo(self, sit, a):
        """(gruppo che decide, è proprio quello del contesto scelto?)"""
        b, m = sit[:2]
        for k in ((b, m), (b, None), (None, m), (None, None)):
            if k in self.usati[a]:
                return self.usati[a][k], True
        # contesto mai visto: stessa cosa davanti con un'altra mano, poi stessa mano, poi l'azione in generale
        for D, k in (((0,), (b,)), ((1,), (m,)), ((), ())):
            if k in self.gruppi[a][D]:
                return self.gruppi[a][D][k], False
        return None, False

    def predict(self, sit, a) -> tuple:
        g, _ = self.gruppo(sit, a)
        if g is None or not g.riesce(sit[2:]) or bersaglio(g.esito()) not in (None, sit[0]):
            return ()
        return g.esito()

    def uncertainty(self, sit, a) -> float:
        g, esatto = self.gruppo(sit, a)
        v = np.array(sit[2:], dtype=np.int16)
        if self.ricontrolla:
            # un'eccezione vista poche volte (il primo diamante!) la regola più corta la ignora: va ricontrollata
            x = self.gruppi[a][(0, 1)].get(sit[:2])
            if x is not None and x.esiti and g.esiti and x.esito() != g.esito() \
                    and sum(x.esiti.values()) < CONFERME:
                return 1.0
        riusciti = [x for x in self.usati[a].values() if x.L is not None]
        if riusciti and (not esatto or g.L is None):
            # contesto senza riuscite, mentre altrove l'azione riesce: vale la pena provarla solo con i materiali
            # che bastano altrove, e una volta sola
            if not any(x.riesce(v) for x in riusciti):
                return 0.1
            if not esatto:
                return 1.0
            return 0.1 if any((g.falliti[:, list(x.requisiti())] >= [*x.requisiti().values()]).all(axis=1).any()
                              for x in riusciti) else 0.6
        if not esatto:
            return 1.0
        u = g.incerto(v)
        if self.divisi[a] != "sempre" and sit[:2] not in self.coppie[a]:
            # coppia (davanti, mano) mai provata: conta dove l'esito cambia col contesto (scavare)
            u = max(u, 0.5 if len(self.esiti[a]) > 1 else 0.1)
        return u

    def regole(self, a):
        """[(contesto {0: davanti, 1: mano}, {caratteristica: soglia}, esito)] delle regole imparate."""
        def contesto(k, e):
            ctx = {i: x for i, x in enumerate(k) if x is not None}
            if bersaglio(e) is not None:
                ctx[0] = bersaglio(e)
            return ctx
        return [(contesto(k, g.esito()), {j + 2: s for j, s in g.requisiti().items()},
                 g.esito()) for k, g in self.usati[a].items() if g.esiti]

    def descrivi(self, a) -> list[str]:
        nomi = (M.BLOCCHI, M.MANI)
        out = []
        for ctx, req, e in self.regole(a):
            p = [f"{M.CARATTERISTICHE[i]} = {nomi[i][x]}" for i, x in ctx.items()]
            p += [M.CARATTERISTICHE[j] if j >= M.TAVOLO else f"{M.CARATTERISTICHE[j]} >= {k}"
                  for j, k in sorted(req.items())]
            out.append(f"{', '.join(p) or 'sempre'} -> {M.nome_esito(e)}")
        return out


class Albero10:
    nome = "albero"

    def __init__(self, seme=0):
        self.seme = seme
        self.righe = [{} for _ in range(M.N_AZIONI)]
        self.alberi = [None] * M.N_AZIONI
        self._sporco = set()

    @staticmethod
    def codifica(sits):
        X = np.asarray(sits, dtype=np.int64).reshape(-1, M.N_CAR)
        return np.concatenate([np.eye(len(M.BLOCCHI), dtype=int)[X[:, 0]], np.eye(len(M.MANI), dtype=int)[X[:, 1]],
                               X[:, 2:]], axis=1)

    def update(self, passi):
        for sit, a, e in passi:
            self.righe[a].setdefault(sit, Counter())[e] += 1
            self._sporco.add(a)

    def prevedi_molti(self, sits, a):
        from sklearn.tree import DecisionTreeClassifier
        if a in self._sporco:
            y = [c.most_common(1)[0][0] for c in self.righe[a].values()]
            esiti = sorted(set(y))
            clf = DecisionTreeClassifier(random_state=self.seme)
            clf.fit(self.codifica(list(self.righe[a])), [esiti.index(e) for e in y],
                    sample_weight=[sum(c.values()) for c in self.righe[a].values()])
            self.alberi[a] = (clf, esiti)
            self._sporco.discard(a)
        if self.alberi[a] is None:
            return [()] * len(sits)
        clf, esiti = self.alberi[a]
        return [esiti[i] for i in clf.predict(self.codifica(sits))]


def simbolico9(seme=0):
    """Il cervello della Fase 9 senza modifiche, su una copia del modulo con le costanti del mondo 10."""
    import fase9  # noqa: F401
    qui = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fase9", "cervelli9.py")
    spec = importlib.util.spec_from_file_location("fase9._cervelli9_per_mondo10", qui)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CARATTERISTICHE, mod.DAVANTI, mod.MOVIMENTI = M.CARATTERISTICHE, M.BLOCCHI, M.MOVIMENTI
    mod.N_AZIONI, mod.N_CAR = M.N_AZIONI, M.N_CAR
    return mod.CervelloSimbolico9(seme)
