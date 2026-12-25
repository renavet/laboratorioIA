"""Fase 9c: le primitive candidate di Craftax e l'idoneità di un insieme di primitive.

Il menu (125 primitive, ognuna un numero intero calcolato da ciò che l'agente vede prima di agire e
dall'azione):
- 0 bersaglio: blocco o creatura nella casella su cui agisce l'azione (indice in DAVANTI);
- 1-12 inventario: le 12 voci, livelli 0-3;
- 13-19 dorme, direzione, salute, cibo, acqua, energia, luce (0 notte, 1 penombra, 2 giorno);
- "blocco B entro d caselle" (distanza a scacchiera, la propria casella esclusa) per 11 blocchi e d = 1, 2, 3;
- "creatura C entro d" per zombie, mucca, scheletro e d = 1, 2, 3;
- le 63 caselle della finestra 7x9 una per una (blocco o creatura, indice in DAVANTI).
Le scelte fatte a mano nella 9a (CARATTERISTICHE di ponte.py) corrispondono a NOSTRE: bersaglio, inventario,
tavolo e fornace entro 1, dorme.

Idoneità (come nella Fase 8): un albero di decisione per azione, addestrato sui primi n passi registrati per
n in PUNTI, misurato sulle prove costruite di `prove_9c` (tavolo e fornace a 1, 2 o 3 caselle). Per ogni n
l'accuratezza è bilanciata: la media tra le prove dove succede qualcosa e quelle dove non succede nulla
(chi dice sempre "nulla" fa 0,5). L'idoneità è la media sui punti: l'area sotto la curva.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from itertools import combinations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .ponte import (AZIONI, BLOCCHI, CREATURE, DAVANTI, MOVIMENTI, N_AZIONI, OGGETTI, PROFILI, BERSAGLI_PROVA,
                    RIPETIZIONI, VISTA, MAX_LIVELLO, _costruisci, _esito_da_numeri)

BLOCCHI_VICINI = ("tavolo", "fornace", "acqua", "lava", "albero", "pietra", "carbone", "ferro", "diamante",
                  "sabbia", "pianta")
CREATURE_VICINE = ("zombie", "mucca", "scheletro")
DISTANZE = (1, 2, 3)
CENTRO = (VISTA[0] // 2, VISTA[1] // 2)
# spostamento della casella bersaglio per direzione (1 sinistra, 2 destra, 3 su, 4 giù; 0 = fermo)
SPOSTA = {0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}

NOMI: list[str] = ["bersaglio"] + list(OGGETTI) + ["dorme", "direzione", "salute", "cibo", "acqua",
                                                     "energia", "luce"]
INIZIO_ENTRO = len(NOMI)
NOMI += [f"{b} entro {d}" for b in BLOCCHI_VICINI for d in DISTANZE]
NOMI += [f"{c} entro {d}" for c in CREATURE_VICINE for d in DISTANZE]
INIZIO_CELLE = len(NOMI)
CELLE = [(r, c) for r in range(VISTA[0]) for c in range(VISTA[1])]
NOMI += [f"casella {r - CENTRO[0]:+d},{c - CENTRO[1]:+d}" for r, c in CELLE]
N_PRIMITIVE = len(NOMI)
CATEGORICHE = frozenset([0] + list(range(INIZIO_CELLE, N_PRIMITIVE)))  # indici in DAVANTI: si codificano one-hot

SOLO_DAVANTI_INVENTARIO = frozenset(range(13))
NOSTRE = frozenset(list(range(13)) + [13, NOMI.index("tavolo entro 1"), NOMI.index("fornace entro 1")])
TUTTE = frozenset(range(N_PRIMITIVE))
PUNTI = (1000, 2500, 5000, 10_000)


def vicine(p: int) -> list[int]:
    """Primitive confinanti, per la mutazione "sposta": caselle accanto nella finestra; stessa cosa entro d±1."""
    if p >= INIZIO_CELLE:
        r, c = CELLE[p - INIZIO_CELLE]
        return [INIZIO_CELLE + CELLE.index((r + dr, c + dc)) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (r + dr, c + dc) in CELLE]
    if p >= INIZIO_ENTRO:
        k, d = divmod(p - INIZIO_ENTRO, len(DISTANZE))
        return [INIZIO_ENTRO + k * len(DISTANZE) + e for e in (d - 1, d + 1) if 0 <= e < len(DISTANZE)]
    return []


# ------------------------------------------------------------------ calcolo delle primitive
def calcola(blocchi, creature, direzione, inventario, dorme, bisogni, luce, azione) -> np.ndarray:
    """Matrice (N, N_PRIMITIVE) di interi. Argomenti in blocco: blocchi e creature (N, 7, 9), direzione (N,),
    inventario (N, 12) quantità vere, dorme (N,), bisogni (N, 4), luce (N,) in [0, 1], azione (N,)."""
    blocchi, creature = np.asarray(blocchi), np.asarray(creature)
    n = len(blocchi)
    vista = np.where(creature >= 0, len(BLOCCHI) + creature, blocchi)
    azione, direzione = np.asarray(azione), np.asarray(direzione)
    d = np.where((azione >= 1) & (azione <= 4), azione, direzione)
    dr = np.array([SPOSTA[int(x)][0] for x in range(5)])[d]
    dc = np.array([SPOSTA[int(x)][1] for x in range(5)])[d]
    out = np.zeros((n, N_PRIMITIVE), dtype=np.int16)
    out[:, 0] = vista[np.arange(n), CENTRO[0] + dr, CENTRO[1] + dc]
    out[:, 1:13] = np.minimum(np.asarray(inventario), MAX_LIVELLO)
    out[:, 13] = np.asarray(dorme)
    out[:, 14] = direzione
    out[:, 15:19] = np.asarray(bisogni)
    luce = np.asarray(luce, dtype=float)
    out[:, 19] = np.where(luce > 0.7, 2, np.where(luce > 0.3, 1, 0))
    j = INIZIO_ENTRO
    r0, c0 = CENTRO
    anello = {}
    for dist in DISTANZE:
        m = np.zeros(VISTA, dtype=bool)
        m[r0 - dist:r0 + dist + 1, c0 - dist:c0 + dist + 1] = True
        m[r0, c0] = False
        anello[dist] = m
    for b in BLOCCHI_VICINI:
        uguale = blocchi == BLOCCHI.index(b)
        for dist in DISTANZE:
            out[:, j] = (uguale & anello[dist]).any(axis=(1, 2))
            j += 1
    for c in CREATURE_VICINE:
        uguale = creature == CREATURE.index(c)
        for dist in DISTANZE:
            out[:, j] = (uguale & anello[dist]).any(axis=(1, 2))
            j += 1
    out[:, INIZIO_CELLE:] = vista.reshape(n, -1)
    return out


def da_osservazioni(osservazioni, azioni) -> np.ndarray:
    """Primitive da una lista di ponte.Osservazione (prima di agire) e delle azioni scelte."""
    o = osservazioni
    return calcola([x.blocchi for x in o], [x.creature for x in o], [x.direzione for x in o],
                   [x.inventario for x in o], [int(x.dorme) for x in o], [x.bisogni for x in o],
                   [x.luce for x in o], azioni)


# ------------------------------------------------------------------ dati: esperienze dell'agente a catene
def registra(seme: int, passi: int = 10_000, strategia: str = "catene"):
    """Fa agire l'agente della 9b-bis e restituisce (primitive (passi, N_PRIMITIVE), azioni, esiti)."""
    from .agenti9 import AGENTI
    from .cervelli9 import CervelloSimbolico9
    from .ponte import Mondo9

    m = Mondo9(seme, vista=True)
    cs = CervelloSimbolico9(seme, coppie=(strategia == "catene"))
    agente = AGENTI[strategia](cs, seme)
    oss = m.osserva()
    prima, azioni, esiti = [], [], []
    for _ in range(passi):
        a = agente.scegli(oss)
        p = m.passo(a)
        cs.update([(p.situazione, p.azione, p.esito)])
        agente.dopo(p)
        prima.append(oss)
        azioni.append(a)
        esiti.append(p.esito)
        if p.fine:
            agente.nuovo_mondo()
        oss = p.oss
    return da_osservazioni(prima, azioni), np.array(azioni), esiti


# ------------------------------------------------------------------ prove costruite con tavolo lontano
POSTI_TAVOLO = (None, (-1, -1), (-2, -2), (-3, -3))
POSTI_FORNACE = (None, (1, -1), (2, -2))


def prove_9c(seme: int = 12345, bersagli=BERSAGLI_PROVA, profili=None):
    """Come ponte.prove_costruite, ma tavolo e fornace stanno a 1, 2 o 3 caselle (o mancano) e per ogni prova
    si tengono le primitive. Restituisce (primitive (N, N_PRIMITIVE), azioni (N,), lista di Counter)."""
    c = _costruisci()
    jax, jnp, BT = c["jax"], c["jnp"], c["BlockType"]
    base = c["reset"](jax.random.PRNGKey(seme))
    pos = np.array([32, 32])
    campi_inv = ("wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe", "stone_pickaxe",
                 "iron_pickaxe", "wood_sword", "stone_sword", "iron_sword")
    morte = lambda m: m.replace(mask=jnp.zeros_like(m.mask))
    base = base.replace(zombies=morte(base.zombies), cows=morte(base.cows), skeletons=morte(base.skeletons),
                        arrows=morte(base.arrows), player_position=jnp.array(pos), player_direction=2,
                        player_health=9, player_food=5, player_drink=5, player_energy=9, is_sleeping=False,
                        light_level=1.0, growing_plants_mask=jnp.zeros_like(base.growing_plants_mask))
    m = np.asarray(base.map).copy()
    m[pos[0] - 3:pos[0] + 4, pos[1] - 3:pos[1] + 4] = BT.GRASS.value
    azioni_prova = [a for a in range(N_AZIONI) if a not in MOVIMENTI or a == 2]
    az = jnp.repeat(jnp.array(azioni_prova, dtype=jnp.int32), RIPETIZIONI)
    molti = jax.jit(jax.vmap(c["passo"], in_axes=(0, None, 0)))
    righe, azioni, conteggi = [], [], []
    k = jax.random.PRNGKey(seme + 1)
    for nome_b in bersagli:
        b = BLOCCHI.index(nome_b)
        for pt in POSTI_TAVOLO:
            for pf in POSTI_FORNACE:
                mm = m.copy()
                mm[pos[0], pos[1] + 1] = b
                if pt:
                    mm[pos[0] + pt[0], pos[1] + pt[1]] = BT.CRAFTING_TABLE.value
                if pf:
                    mm[pos[0] + pf[0], pos[1] + pf[1]] = BT.FURNACE.value
                for prof in (profili or PROFILI).values():
                    inv = base.inventory.replace(**{campi_inv[OGGETTI.index(n)]: v for n, v in prof.items()})
                    s = base.replace(map=jnp.array(mm), inventory=inv)
                    dati, bl, cr = (np.asarray(x) for x in c["osserva"](s))
                    k, kk = jax.random.split(k)
                    _, _, vs, _ = molti(jax.random.split(kk, len(az)), s, az)
                    vs = np.asarray(vs)
                    for j, a in enumerate(azioni_prova):
                        conteggi.append(Counter(_esito_da_numeri(a, vs[j * RIPETIZIONI + r])
                                                for r in range(RIPETIZIONI)))
                        azioni.append(a)
                        righe.append((bl, cr, dati))
    no = len(OGGETTI)
    prim = calcola([r[0] for r in righe], [r[1] for r in righe], [r[2][2] for r in righe],
                   [r[2][3:3 + no] for r in righe], [r[2][3 + no] for r in righe],
                   [r[2][4 + no:8 + no] for r in righe], [r[2][8 + no] / 100 for r in righe], azioni)
    return prim, np.array(azioni), conteggi


# ------------------------------------------------------------------ idoneità
class Codifica:
    """Codifica one-hot le primitive categoriche (bersaglio, caselle) e lascia numeriche le altre; ricorda
    quali colonne appartengono a ogni primitiva."""

    def __init__(self):
        self.colonne_di, k = [], 0
        for p in range(N_PRIMITIVE):
            w = len(DAVANTI) if p in CATEGORICHE else 1
            self.colonne_di.append(list(range(k, k + w)))
            k += w
        self.larghezza = k

    def __call__(self, prim: np.ndarray) -> np.ndarray:
        out = np.zeros((len(prim), self.larghezza), dtype=np.float32)
        for p in range(N_PRIMITIVE):
            cols = self.colonne_di[p]
            if p in CATEGORICHE:
                out[np.arange(len(prim)), cols[0] + prim[:, p]] = 1
            else:
                out[:, cols[0]] = prim[:, p]
        return out

    def colonne(self, insieme) -> list[int]:
        return [c for p in sorted(insieme) for c in self.colonne_di[p]]


CODIFICA = Codifica()


class Valutatore9:
    """Idoneità di un insieme di primitive sui dati di una registrazione (vedi in cima al file)."""
    n_primitive = N_PRIMITIVE

    def __init__(self, dati, prove, punti=PUNTI, seme_albero: int = 0):
        prim, azioni, esiti = dati
        pt, at, conteggi = prove
        self.punti = tuple(n for n in punti if n <= len(azioni)) or (len(azioni),)
        self.seme_albero = seme_albero
        self.esiti = sorted({e for e in esiti} | {e for c in conteggi for e in c}, key=lambda e: (len(e), e))
        indice = {e: i for i, e in enumerate(self.esiti)}
        self.nulla = indice[()]
        self.x, self.a, self.y = CODIFICA(prim), np.asarray(azioni), np.array([indice[e] for e in esiti])
        self.xt, self.at = CODIFICA(pt), np.asarray(at)
        # probabilità di ogni esito in ogni prova (le prove casuali hanno più esiti)
        self.prob = np.zeros((len(conteggi), len(self.esiti)), dtype=np.float32)
        for i, c in enumerate(conteggi):
            tot = sum(c.values())
            for e, v in c.items():
                self.prob[i, indice[e]] = v / tot
        self.eventi = self.prob.argmax(axis=1) != self.nulla
        self.memo: dict[frozenset, float] = {}

    def previsioni(self, insieme, n: int) -> np.ndarray:
        """Esito previsto (indice) per ogni prova, con alberi addestrati sui primi n passi."""
        cols = CODIFICA.colonne(insieme)
        pred = np.full(len(self.at), self.nulla)
        for a in np.unique(self.at):
            prova = self.at == a
            dentro = self.a[:n] == a
            ys = self.y[:n][dentro]
            if len(ys) == 0:
                continue
            if not cols or len(np.unique(ys)) == 1:
                pred[prova] = np.bincount(ys).argmax()
                continue
            albero = DecisionTreeClassifier(random_state=self.seme_albero)
            albero.fit(self.x[:n][dentro][:, cols], ys)
            pred[prova] = albero.predict(self.xt[prova][:, cols])
        return pred

    def accuratezze(self, insieme, n: int) -> tuple[float, float]:
        """(accuratezza dove succede qualcosa, accuratezza dove non succede nulla)."""
        acc = self.prob[np.arange(len(self.at)), self.previsioni(insieme, n)]
        return float(acc[self.eventi].mean()), float(acc[~self.eventi].mean())

    def per_azione(self, insieme, n: int) -> dict:
        """Per ogni azione delle prove: (accuratezza dove succede qualcosa, quante prove, accuratezza su nulla)."""
        acc = self.prob[np.arange(len(self.at)), self.previsioni(insieme, n)]
        out = {}
        for a in np.unique(self.at):
            ev, nu = (self.at == a) & self.eventi, (self.at == a) & ~self.eventi
            out[AZIONI[a]] = (float(acc[ev].mean()) if ev.any() else None, int(ev.sum()),
                              float(acc[nu].mean()) if nu.any() else None)
        return out

    def __call__(self, insieme) -> float:
        insieme = frozenset(insieme)
        if insieme not in self.memo:
            self.memo[insieme] = float(np.mean([sum(self.accuratezze(insieme, n)) / 2 for n in self.punti]))
        return self.memo[insieme]

    vicine = staticmethod(vicine)


def aggiunta_golosa9(valuta, soglia: float = 0.001, migliori_coppie: int = 20):
    """Aggiunge ogni volta la primitiva che migliora di più. Quando nessuna migliora da sola, prova una volta le
    coppie tra le `migliori_coppie` primitive che da sole rendevano di più (tutte le 7.750 coppie costerebbero
    troppo); se una coppia migliora la aggiunge e riprende."""
    from evoluzione8 import Contatore

    conta = Contatore(valuta)
    attuale, f = frozenset(), conta(frozenset())
    coppie_provate = False
    conta.ordine = []  # le primitive nell'ordine in cui sono state aggiunte
    while True:
        prove = sorted(((conta(attuale | {p}), p) for p in range(N_PRIMITIVE) if p not in attuale), reverse=True)
        if not prove:
            break
        g, p = prove[0]
        if g > f + soglia:
            attuale, f = attuale | {p}, g
            conta.ordine.append(p)
            continue
        if coppie_provate:
            break
        coppie_provate = True
        candidate = [q for _, q in prove[:migliori_coppie]]
        g, c = max((conta(attuale | set(c)), c) for c in combinations(candidate, 2))
        if g <= f + soglia:
            break
        attuale, f = attuale | set(c), g
        conta.ordine += list(c)
    conta.scelto = attuale
    return conta


def nomi(insieme) -> list[str]:
    return [NOMI[p] for p in sorted(insieme)]


def salva_dati(nome: str, dati):
    prim, azioni, esiti = dati
    with gzip.open(nome, "wt") as f:
        json.dump({"primitive": prim.tolist(), "azioni": azioni.tolist(), "esiti": [list(e) for e in esiti]}, f)


def carica_dati(nome: str):
    with gzip.open(nome, "rt") as f:
        d = json.load(f)
    return (np.array(d["primitive"], dtype=np.int16), np.array(d["azioni"]), [tuple(e) for e in d["esiti"]])
