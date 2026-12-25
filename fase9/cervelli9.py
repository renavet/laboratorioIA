"""Fase 9: i cervelli portati su Craftax.

Nella griglia il cervello simbolico enumerava tutte le situazioni possibili; in Craftax sono troppe
(21 cose davanti x 4^12 inventari x 8). Le due idee che restano uguali: preferire l'ipotesi più
corta compatibile con ciò che si è visto (rasoio di Occam) e ammettere l'esito "casuale" (Fase 7).

Cervello simbolico 9. Per ogni azione l'ipotesi è una TABELLA: l'esito dipende solo da un piccolo
insieme S di caratteristiche, e per ogni combinazione di valori di S c'è un esito (o "casuale").
Due forme:
- piatta: un solo insieme S per l'azione (per esempio "crea piccone di legno" dipende da {legno, tavolo});
- per bersaglio: un insieme S_v diverso per ogni cosa v nella casella bersaglio (per esempio "fai":
  davanti a un albero non dipende da nulla, davanti alla pietra dal piccone di legno).
Lunghezza (descrizione minima, come nella Fase 1 ma contata in bit): una unità per ogni casella della
tabella, più i bit che servono per scrivere gli esiti osservati data la tabella. Una casella con un
solo esito costa 0 bit; una casella casuale costa N x entropia (N = volte vista). Così una caratteristica
inutile costa caselle in più senza togliere bit, mentre "dire che è tutto casuale" diventa caro man mano
che i dati mostrano una regola. La forma per bersaglio costa 1 in più della somma delle sue tabelle.
Vince la più corta (a pari lunghezza la piatta, poi la scelta già fatta, poi il seme). Si ricontrolla
quando compare una coppia (situazione, esito) nuova e comunque ogni 50 volte che un'azione è provata,
perché i bit crescono con le osservazioni anche senza novità.
Previsione: la casella della tabella; se la combinazione non è mai stata vista si toglie una
caratteristica alla volta e si prende l'esito più frequente tra le righe che concordano sul resto.
Incertezza: disaccordo del comitato delle tabelle lunghe al massimo minima + 2 (una combinazione mai
vista vale un voto a parte, "non so"). Se la situazione ha un valore mai visto con quell'azione (per
esempio 1 legno quando con "crea piccone" si è sempre avuto 0 legni) l'incertezza è piena: nessuna
tabella può dire nulla su una caratteristica che nei dati non è mai cambiata (ottimismo verso l'ignoto).
Con coppie=True (9b-bis) l'incertezza è almeno INCERTEZZA_COPPIA se nella situazione ci sono due cose
mai viste insieme con quell'azione (la cosa davanti e le caratteristiche presenti, cioè maggiori di 0):
le regole "in coppia" della Fase 8e (legno E tavolo) il comitato da solo non le sospetta. Non vale per i
movimenti, che dipendono solo da ciò che c'è davanti.

Cervello albero 9: un albero di decisione (scikit-learn) per azione sulle stesse caratteristiche,
cresciuto finché i gruppi sono puri; ogni riga distinta pesa quante volte è stata vista e porta
l'esito più frequente.
"""
from __future__ import annotations

import itertools
import random
from collections import Counter

import numpy as np

from .ponte import CARATTERISTICHE, DAVANTI, MOVIMENTI, N_AZIONI, N_CAR

CASUALE = "casuale"
NON_SO = "non so"
MAX_S = 6            # caratteristiche al massimo in una tabella
MAX_COMITATO = 50
INCERTEZZA_COPPIA = 0.5


def _maggioranza(cont: Counter):
    # a parità vince l'esito più corto e poi l'ordine alfabetico: niente dipendenza dall'ordine di arrivo
    return min(cont.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0]


class _Dati:
    """Le righe viste per un'azione (o per un'azione e un bersaglio): situazione -> Counter degli esiti."""

    def __init__(self):
        self.righe: dict[tuple, Counter] = {}
        self._mat = None

    def aggiungi(self, sit, e) -> bool:
        """True se la coppia (situazione, esito) è nuova."""
        c = self.righe.setdefault(sit, Counter())
        nuovo = e not in c
        c[e] += 1
        self._mat = None
        return nuovo

    def matrice(self):
        """X (coppie x caratteristiche), y (indice di esito), elenco degli esiti, w (volte viste)."""
        if self._mat is None:
            esiti = sorted({e for c in self.righe.values() for e in c}, key=lambda e: (len(e), e))
            idx = {e: i for i, e in enumerate(esiti)}
            xs, ys, ws = [], [], []
            for s, c in self.righe.items():
                for e, n in c.items():
                    xs.append(s)
                    ys.append(idx[e])
                    ws.append(n)
            self._mat = (np.array(xs, dtype=np.int64).reshape(len(xs), N_CAR), np.array(ys, dtype=np.int64),
                         esiti, np.array(ws, dtype=np.float64))
        return self._mat


def _lunghezza_dati(X: np.ndarray, y: np.ndarray, w: np.ndarray, S: tuple) -> tuple[int, float]:
    """(caselle della tabella su S, bit per scrivere gli esiti visti date le caselle).

    Una casella con un solo esito costa 0 bit; una casella casuale costa N * entropia dei suoi esiti."""
    if len(X) == 0:
        return 0, 0.0
    if S:
        chiavi = np.unique(X[:, list(S)], axis=0, return_inverse=True)[1].reshape(-1)
    else:
        chiavi = np.zeros(len(X), dtype=np.int64)
    n_caselle = int(chiavi.max()) + 1
    n_esiti = int(y.max()) + 1
    tab = np.zeros((n_caselle, n_esiti))
    np.add.at(tab, (chiavi, y), w)
    tot = tab.sum(axis=1, keepdims=True)
    p = np.where(tab > 0, tab / tot, 1.0)
    return n_caselle, float(-(tab * np.log2(p)).sum())


def _migliori(dati: _Dati, candidate: tuple, margine: float = 2.0) -> list[tuple[float, tuple]]:
    """[(lunghezza, S)] per gli insiemi S lunghi al massimo minima + margine, in ordine (lunghezza, |S|, S).

    Lunghezza (descrizione minima): una per ogni casella della tabella + i bit degli esiti dati la tabella.
    Ricerca in profondità con potatura: aggiungere caratteristiche non toglie caselle e non aggiunge bit,
    quindi caselle(S) + bit(tutte le candidate) è un limite inferiore per ogni insieme che contiene S."""
    X, y, _, w = dati.matrice()
    if len(X):
        candidate = tuple(i for i in candidate if X[:, i].min() != X[:, i].max())  # le costanti non dicono nulla
    _, bit_min = _lunghezza_dati(X, y, w, candidate)
    trovati = []
    migliore = [float("inf")]

    def visita(S, da):
        celle, bit = _lunghezza_dati(X, y, w, S)
        c = celle + bit
        if c < migliore[0]:
            migliore[0] = c
        if c <= migliore[0] + margine:
            trovati.append((round(c, 6), S))
        if len(S) >= MAX_S or celle + bit_min > migliore[0] + margine:
            return
        for j in range(da, len(candidate)):
            visita(S + (candidate[j],), j + 1)

    visita((), 0)
    lim = migliore[0] + margine
    return sorted((c, S) for c, S in trovati if c <= lim + 1e-9) if trovati else [(0.0, ())]


class _Tabella:
    """Un'ipotesi: l'esito dipende solo dalle caratteristiche in S."""

    def __init__(self, dati: _Dati, S: tuple):
        self.dati, self.S = dati, S
        self.caselle: dict[tuple, Counter] = {}
        for s, c in dati.righe.items():
            self.caselle.setdefault(tuple(s[i] for i in S), Counter()).update(c)

    def vista(self, sit) -> bool:
        return tuple(sit[i] for i in self.S) in self.caselle

    def prevedi(self, sit):
        """(esito previsto, casuale?)"""
        c = self.caselle.get(tuple(sit[i] for i in self.S))
        if c is not None:
            return _maggioranza(c), len(c) > 1
        for k in range(len(self.S) - 1, -1, -1):  # si toglie una caratteristica alla volta
            tot = Counter()
            for T in itertools.combinations(self.S, k):
                chiave = tuple(sit[i] for i in T)
                for s, cc in self.dati.righe.items():
                    if tuple(s[i] for i in T) == chiave:
                        tot.update(cc)
            if tot:
                return _maggioranza(tot), False
        return (), False

    def voto(self, sit):
        if not self.vista(sit):
            return NON_SO
        e, cas = self.prevedi(sit)
        return CASUALE if cas else e


class _Modello:
    """L'ipotesi scelta e il comitato per un'azione."""

    def __init__(self, forma, lunghezza, tabelle, comitato, ripiego):
        self.forma = forma            # "piatta" o "per bersaglio"
        self.lunghezza = lunghezza
        self.tabelle = tabelle        # piatta: {None: _Tabella}; per bersaglio: {v: _Tabella}
        self.comitato = comitato      # come tabelle, ma liste di _Tabella
        self.ripiego = ripiego        # esito più frequente dell'azione (bersaglio mai visto)

    def tabella(self, sit):
        return self.tabelle.get(None if self.forma == "piatta" else sit[0])

    def descrivi(self) -> str:
        nomi = lambda S: "{" + ", ".join(CARATTERISTICHE[i] for i in S) + "}"
        if self.forma == "piatta":
            return f"piatta {nomi(self.tabelle[None].S)}"
        return "per bersaglio: " + "; ".join(f"{DAVANTI[v]} {nomi(t.S)}" for v, t in sorted(self.tabelle.items()))


class CervelloSimbolico9:
    nome = "simbolico"

    def __init__(self, seme: int = 0, coppie: bool = False):
        self.rng = random.Random(seme)
        self.coppie = coppie
        self.coppie_viste = [set() for _ in range(N_AZIONI)]
        self.per_azione = [_Dati() for _ in range(N_AZIONI)]
        self.per_bersaglio = [dict() for _ in range(N_AZIONI)]  # azione -> {v: _Dati}
        self.modelli: list[_Modello | None] = [None] * N_AZIONI
        self._scelte = {}  # (azione, chiave) -> S scelto, per tenere la scelta finché resta minima
        self.ricalcoli = 0
        self.prove = [0] * N_AZIONI
        self.valori_visti = [[set() for _ in range(N_CAR)] for _ in range(N_AZIONI)]
        self._cache = [dict() for _ in range(N_AZIONI)]
        self._cache_inc = [dict() for _ in range(N_AZIONI)]

    def update(self, passi) -> None:
        da_rifare = set()
        for sit, a, e in passi:
            nuovo = self.per_azione[a].aggiungi(sit, e)
            for i, x in enumerate(sit):
                if x not in self.valori_visti[a][i]:
                    self.valori_visti[a][i].add(x)
                    self._cache_inc[a].clear()
            if self.coppie:
                nuove = self._coppie(sit) - self.coppie_viste[a]
                if nuove:
                    self.coppie_viste[a] |= nuove
                    self._cache_inc[a].clear()
            self.per_bersaglio[a].setdefault(sit[0], _Dati()).aggiungi(sit, e)
            self.prove[a] += 1
            if nuovo or self.prove[a] % 50 == 0:
                da_rifare.add(a)
        for a in da_rifare:
            self._rifai(a)

    def _scegli(self, chiave, migliori):
        minimo = migliori[0][0]
        minimi = [S for c, S in migliori if c == minimo]
        prima = self._scelte.get(chiave)
        if prima in minimi:
            return prima
        piu_piccoli = [S for S in minimi if len(S) == len(minimi[0])]
        S = self.rng.choice(piu_piccoli)
        self._scelte[chiave] = S
        return S

    def _rifai(self, a: int):
        self.ricalcoli += 1
        self._cache[a].clear()
        self._cache_inc[a].clear()
        dati = self.per_azione[a]
        tutte = tuple(range(N_CAR))
        senza_davanti = tuple(range(1, N_CAR))
        mig_p = _migliori(dati, tutte)
        lung_p = mig_p[0][0]
        mig_b = {v: _migliori(d, senza_davanti) for v, d in self.per_bersaglio[a].items()}
        lung_b = 1 + sum(m[0][0] for m in mig_b.values())
        tot = Counter()
        for c in dati.righe.values():
            tot.update(c)
        ripiego = _maggioranza(tot)
        if lung_p <= lung_b:
            S = self._scegli((a, "p"), mig_p)
            tab = {None: _Tabella(dati, S)}
            com = {None: [_Tabella(dati, T) for c, T in mig_p[:MAX_COMITATO]]}
            self.modelli[a] = _Modello("piatta", lung_p, tab, com, ripiego)
        else:
            tab, com = {}, {}
            for v, m in mig_b.items():
                d = self.per_bersaglio[a][v]
                tab[v] = _Tabella(d, self._scegli((a, v), m))
                com[v] = [_Tabella(d, T) for c, T in m[:MAX_COMITATO]]
            self.modelli[a] = _Modello("per bersaglio", lung_b, tab, com, ripiego)

    def prevedi(self, sit, a):
        """(esito previsto, casuale?)"""
        c = self._cache[a]
        if sit not in c:
            c[sit] = self._prevedi(sit, a)
        return c[sit]

    def _prevedi(self, sit, a):
        m = self.modelli[a]
        if m is None:
            return (), False
        t = m.tabella(sit)
        if t is None:
            return m.ripiego, False
        return t.prevedi(sit)

    def predict(self, sit, a):
        return self.prevedi(sit, a)[0]

    def casuale(self, sit, a) -> bool:
        return self.prevedi(sit, a)[1]

    def uncertainty(self, sit, a) -> float:
        c = self._cache_inc[a]
        if sit not in c:
            c[sit] = self._incertezza(sit, a)
        return c[sit]

    @staticmethod
    def _coppie(sit) -> set:
        presenti = [(0, sit[0])] + [(i, 1) for i in range(1, N_CAR - 1) if sit[i] > 0]  # "dorme" escluso
        return {(p, q) for k, p in enumerate(presenti) for q in presenti[k + 1:]}

    def _incertezza(self, sit, a) -> float:
        if any(x not in visti for x, visti in zip(sit, self.valori_visti[a])):
            return 1.0
        if self.coppie and a not in MOVIMENTI and not self._coppie(sit) <= self.coppie_viste[a]:
            return max(INCERTEZZA_COPPIA, self._incertezza_comitato(sit, a))
        return self._incertezza_comitato(sit, a)

    def _incertezza_comitato(self, sit, a) -> float:
        m = self.modelli[a]
        if m is None:
            return 1.0
        com = m.comitato.get(None if m.forma == "piatta" else sit[0])
        if not com:
            return 1.0
        voti = Counter(t.voto(sit) for t in com)
        if NON_SO in voti:
            return 1.0 - (max(v for k, v in voti.items() if k != NON_SO) if len(voti) > 1 else 0) / len(com)
        return 1.0 - max(voti.values()) / len(com)

    def descrivi(self, a) -> str:
        return self.modelli[a].descrivi() if self.modelli[a] else "nessun dato"


class CervelloAlbero9:
    nome = "albero"

    def __init__(self, seme: int = 0):
        self.seme = seme
        self.dati = [_Dati() for _ in range(N_AZIONI)]
        self.alberi = [None] * N_AZIONI  # (classificatore, esiti) oppure None
        self._sporco = set()

    @staticmethod
    def codifica(sits) -> np.ndarray:
        X = np.asarray(sits, dtype=np.int64).reshape(-1, N_CAR)
        uno = np.zeros((len(X), len(DAVANTI)), dtype=np.int64)
        uno[np.arange(len(X)), X[:, 0]] = 1
        return np.concatenate([uno, X[:, 1:]], axis=1)

    def update(self, passi) -> None:
        for sit, a, e in passi:
            d = self.dati[a]
            prima = _maggioranza(d.righe[sit]) if sit in d.righe else None
            d.aggiungi(sit, e)
            if _maggioranza(d.righe[sit]) != prima:
                self._sporco.add(a)

    def _addestra(self, a):
        from sklearn.tree import DecisionTreeClassifier
        d = self.dati[a]
        sits = list(d.righe)
        etichette = [_maggioranza(d.righe[s]) for s in sits]
        esiti = sorted(set(etichette), key=lambda e: (len(e), e))
        idx = {e: i for i, e in enumerate(esiti)}
        clf = DecisionTreeClassifier(random_state=self.seme)
        clf.fit(self.codifica(sits), [idx[e] for e in etichette],
                sample_weight=[sum(d.righe[s].values()) for s in sits])
        self.alberi[a] = (clf, esiti)

    def _pronto(self, a):
        if a in self._sporco:
            self._addestra(a)
            self._sporco.discard(a)
        return self.alberi[a]

    def prevedi_molti(self, sits, a) -> list:
        t = self._pronto(a)
        if t is None:
            return [()] * len(sits)
        clf, esiti = t
        return [esiti[i] for i in clf.predict(self.codifica(sits))]

    def predict(self, sit, a):
        return self.prevedi_molti([sit], a)[0]

    def uncertainty(self, sit, a) -> float:  # nella 9a non serve: l'esplorazione è casuale
        return 0.0
