"""Fase 10a: un'arena piatta con le regole di Minecraft 1.21.4 (non il gioco: un modello delle sue regole).

Ricette, attrezzi necessari, materiali lasciati e durata vengono da minecraft-data (dati_1.21.4.json, estratti con
ponte_js/estrai_dati.js). Aggiunte a mano: la fusione (1 ferro grezzo + 1 carbone -> 1 lingotto, accanto a una
fornace), il limite di 3 caselle per usare tavolo e fornace, ciò che si raccoglie entra subito nell'inventario.

L'arena è LATO x LATO caselle con un bordo di roccia madre; i blocchi stanno sul pavimento, alti uno. La stessa
arena (stesso seme) si può costruire nel gioco vero con `blocchi_arena`: è il confronto della 10b.

Situazione: (davanti, mano, quantità 0-8 degli oggetti..., tavolo vicino, fornace vicina). Per un movimento
"davanti" è la casella verso cui si va. Esito: tupla ordinata di cambiamenti, vuota se non cambia nulla.
"""
from __future__ import annotations

import json
import os
import random
from typing import NamedTuple

with open(os.path.join(os.path.dirname(__file__), "dati_1.21.4.json")) as _f:
    DATI = json.load(_f)

LATO = 24
RAGGIO = 4       # l'agente vede le caselle entro 4 (finestra 9x9)
PORTATA = 3      # tavolo e fornace si usano entro 3 caselle
MAX_Q = 8        # nella situazione 8 vuol dire "8 o più"
PASSI_EPISODIO = 500

# nome italiano -> nome in Minecraft
BLOCCHI_MC = {"aria": "air", "tronco": "oak_log", "pietra": "stone", "pietrisco": "cobblestone",
              "minerale di carbone": "coal_ore", "minerale di ferro": "iron_ore",
              "minerale di diamante": "diamond_ore", "terra": "dirt", "sabbia": "sand", "ossidiana": "obsidian",
              "roccia madre": "bedrock", "tavolo": "crafting_table", "fornace": "furnace"}
BLOCCHI = tuple(BLOCCHI_MC)
OGGETTI_MC = {"tronco": "oak_log", "assi": "oak_planks", "bastoni": "stick", "pietrisco": "cobblestone",
              "carbone": "coal", "ferro grezzo": "raw_iron", "lingotto di ferro": "iron_ingot",
              "diamante": "diamond", "terra": "dirt", "sabbia": "sand", "ossidiana": "obsidian",
              "tavolo": "crafting_table", "fornace": "furnace", "torcia": "torch",
              "piccone di legno": "wooden_pickaxe", "piccone di pietra": "stone_pickaxe",
              "piccone di ferro": "iron_pickaxe", "piccone di diamante": "diamond_pickaxe"}
OGGETTI = tuple(OGGETTI_MC)
_DA_MC = {v: k for k, v in OGGETTI_MC.items()}
MANI = ("vuota", "piccone di legno", "piccone di pietra", "piccone di ferro", "piccone di diamante")
PIAZZABILI = ("tavolo", "fornace", "pietrisco")
RICETTE = ("assi", "bastoni", "tavolo", "piccone di legno", "piccone di pietra", "fornace", "torcia",
           "piccone di ferro", "piccone di diamante")
AZIONI = (("su", "giù", "sinistra", "destra", "scava") + tuple(f"mano {m}" for m in MANI)
          + tuple(f"piazza {p}" for p in PIAZZABILI) + tuple(f"crea {r}" for r in RICETTE) + ("fondi ferro",))
N_AZIONI = len(AZIONI)
DIREZIONI = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
MOVIMENTI = frozenset(DIREZIONI)
SCAVA = 4
FONDI = N_AZIONI - 1
MANO = {5 + i: i for i in range(len(MANI))}
PIAZZA = {10 + i: p for i, p in enumerate(PIAZZABILI)}
CREA = {13 + i: r for i, r in enumerate(RICETTE)}

CARATTERISTICHE = ("davanti", "mano") + OGGETTI + ("tavolo vicino", "fornace vicina")
N_CAR = len(CARATTERISTICHE)
CATEGORICHE = (0, 1)
TAVOLO, FORNACE = N_CAR - 2, N_CAR - 1
SI_SPOSTA = "si sposta"

TRAGUARDI = tuple(f"ottieni {o}" for o in OGGETTI if o not in ("terra", "sabbia")) + (
    "piazza tavolo", "piazza fornace")

QUANTI = {"tronco": 24, "pietra": 60, "minerale di carbone": 12, "minerale di ferro": 12,
          "minerale di diamante": 6, "terra": 15, "sabbia": 15, "ossidiana": 4}


def arena(seme) -> dict:
    """{(riga, colonna): blocco} dell'arena, bordo compreso; il centro (partenza) è sempre libero."""
    r = random.Random(f"arena-{seme}")
    m = {(i, j): "roccia madre" for i in range(LATO) for j in range(LATO)
         if i in (0, LATO - 1) or j in (0, LATO - 1)}
    c = LATO // 2
    libere = [(i, j) for i in range(1, LATO - 1) for j in range(1, LATO - 1)
              if max(abs(i - c), abs(j - c)) > 1]
    r.shuffle(libere)
    for b, n in QUANTI.items():
        for _ in range(n):
            m[libere.pop()] = b
    return m


class Oss(NamedTuple):
    pos: tuple
    direzione: int
    mano: int
    inventario: tuple  # quantità vere
    vista: dict        # {(r, c): indice in BLOCCHI} delle caselle visibili


class Passo(NamedTuple):
    situazione: tuple
    azione: int
    esito: tuple
    fine: bool
    traguardi: frozenset
    oss: Oss


def situazione(davanti, mano, inventario, tavolo, fornace) -> tuple:
    return (davanti, mano) + tuple(min(x, MAX_Q) for x in inventario) + (int(tavolo), int(fornace))


def nome_esito(e) -> str:
    return ", ".join(e) if e else "nulla"


class Mondo10:
    def __init__(self, seme, passi_episodio=PASSI_EPISODIO):
        self.seme, self.passi_episodio = seme, passi_episodio
        self.episodi = 0
        self.nuovo()

    def nuovo(self):
        self.mappa = arena(f"{self.seme}-{self.episodi}")
        self.episodi += 1
        self.pos, self.direzione, self.mano = (LATO // 2, LATO // 2), 0, 0
        self.inv = dict.fromkeys(OGGETTI, 0)
        self.usura = {}  # attrezzo -> usi di quello in uso
        self.t = 0
        self.traguardi = set()

    def blocco(self, p) -> str:
        return self.mappa.get(p, "aria")

    def vicino(self, b) -> bool:
        r, c = self.pos
        return any(self.blocco((r + i, c + j)) == b for i in range(-PORTATA, PORTATA + 1)
                   for j in range(-PORTATA, PORTATA + 1))

    def bersaglio(self, a):
        d = DIREZIONI[a if a in MOVIMENTI else self.direzione]
        return (self.pos[0] + d[0], self.pos[1] + d[1])

    def situazione(self, a) -> tuple:
        return situazione(BLOCCHI.index(self.blocco(self.bersaglio(a))), self.mano,
                          [self.inv[o] for o in OGGETTI], self.vicino("tavolo"), self.vicino("fornace"))

    def osserva(self) -> Oss:
        r, c = self.pos
        vista = {(i, j): BLOCCHI.index(self.blocco((i, j))) for i in range(r - RAGGIO, r + RAGGIO + 1)
                 for j in range(c - RAGGIO, c + RAGGIO + 1) if 0 <= i < LATO and 0 <= j < LATO}
        return Oss(self.pos, self.direzione, self.mano, tuple(self.inv[o] for o in OGGETTI), vista)

    # --- le regole ---
    def _applica(self, a) -> list:
        """Esegue l'azione e restituisce i cambiamenti che non riguardano l'inventario."""
        t = self.bersaglio(a)
        b = self.blocco(t)
        if a in MOVIMENTI:
            self.direzione = a
            if b == "aria":
                self.pos = t
                return [SI_SPOSTA]
            return []
        if a == SCAVA:
            dati = DATI["blocchi"].get(BLOCCHI_MC[b])
            if dati is None or not dati["scavabile"]:
                return []
            attrezzo = MANI[self.mano]
            if dati["attrezzi"] is None or (self.mano and OGGETTI_MC[attrezzo] in dati["attrezzi"]):
                for x in dati["lascia"]:
                    self.inv[_DA_MC[x]] += 1
            del self.mappa[t]
            if self.mano:
                self.usura[attrezzo] = self.usura.get(attrezzo, 0) + 1
                if self.usura[attrezzo] >= DATI["durata"][OGGETTI_MC[attrezzo]]:
                    self.usura[attrezzo] = 0
                    self.inv[attrezzo] -= 1
                    if not self.inv[attrezzo]:
                        self.mano = 0
            return [f"{b} -> aria"]
        if a in MANO:
            m = MANO[a]
            if m == self.mano or (m and not self.inv[MANI[m]]):
                return []
            self.mano = m
            return [f"in mano {MANI[m]}"]
        if a in PIAZZA:
            x = PIAZZA[a]
            if b != "aria" or not self.inv[x]:
                return []
            self.inv[x] -= 1
            self.mappa[t] = x
            return [f"aria -> {x}"]
        if a in CREA:
            x = CREA[a]
            ric = DATI["ricette"][OGGETTI_MC[x]]
            ing = {_DA_MC[k]: n for k, n in ric["ingredienti"].items()}
            if (ric["tavolo"] and not self.vicino("tavolo")) or any(self.inv[k] < n for k, n in ing.items()):
                return []
            for k, n in ing.items():
                self.inv[k] -= n
            self.inv[x] += ric["quanti"]
            return []
        if self.vicino("fornace") and self.inv["ferro grezzo"] and self.inv["carbone"]:  # fondi
            self.inv["ferro grezzo"] -= 1
            self.inv["carbone"] -= 1
            self.inv["lingotto di ferro"] += 1
        return []

    def passo(self, a) -> Passo:
        sit = self.situazione(a)
        prima = dict(self.inv)
        cambi = self._applica(a)
        for o in OGGETTI:
            d = self.inv[o] - prima[o]
            if d:
                cambi.append(f"{o} {d:+d}")
                if d > 0 and f"ottieni {o}" in TRAGUARDI:
                    self.traguardi.add(f"ottieni {o}")
        if a in PIAZZA and cambi and f"piazza {PIAZZA[a]}" in TRAGUARDI:
            self.traguardi.add(f"piazza {PIAZZA[a]}")
        self.t += 1
        fine, trag = self.t >= self.passi_episodio, frozenset(self.traguardi)
        if fine:
            self.nuovo()
        return Passo(sit, a, tuple(sorted(cambi)), fine, trag, self.osserva())


# --- prove costruite ---
def _prova(m: Mondo10, davanti, mano, inv, tavolo, fornace, a):
    """(situazione, azione, esito) in uno stato preparato: agente al centro di un'arena vuota, guarda a destra."""
    m.mappa = {}
    p = m.pos = (LATO // 2, LATO // 2)
    m.direzione, m.mano, m.usura, m.t = 3, mano, {}, 0
    if davanti != "aria":
        m.mappa[(p[0], p[1] + 1)] = davanti
    if tavolo:
        m.mappa[(p[0] - 1, p[1] - 1)] = "tavolo"
    if fornace:
        m.mappa[(p[0] + 1, p[1] - 1)] = "fornace"
    m.inv = dict.fromkeys(OGGETTI, 0)
    m.inv.update(inv)
    if mano:
        m.inv[MANI[mano]] = max(1, m.inv[MANI[mano]])
    q = m.passo(a)
    return q.situazione, a, q.esito


def serve(a) -> tuple[dict, bool, bool]:
    """(quantità minime, serve il tavolo, serve la fornace) di una ricetta, della fusione o di un piazzamento."""
    if a in CREA:
        r = DATI["ricette"][OGGETTI_MC[CREA[a]]]
        return {_DA_MC[k]: n for k, n in r["ingredienti"].items()}, r["tavolo"], False
    if a in PIAZZA:
        return {PIAZZA[a]: 1}, False, False
    if a == FONDI:
        return {"ferro grezzo": 1, "carbone": 1}, False, True
    if MANO.get(a):
        return {MANI[MANO[a]]: 1}, False, False
    return {}, False, False


def prove_costruite(seme=12345, varianti=6) -> list:
    """Prove attorno ai confini delle regole: per ogni azione con requisiti, quantità giuste, una in meno, una in
    più, senza tavolo o fornace, con altri oggetti presi a caso; per scava e muovi, ogni blocco con ogni mano."""
    r = random.Random(seme)
    m = Mondo10(0)
    out = {}

    def caso():
        return {o: r.choice((0, 0, 1, 2, 4, 8)) for o in OGGETTI}

    def aggiungi(*x):
        s, a, e = _prova(m, *x)
        out[(s, a)] = e

    for b in BLOCCHI:
        for a in (3, SCAVA) + tuple(PIAZZA):
            for mano in range(len(MANI)):
                for _ in range(2):
                    aggiungi(b, mano, caso(), r.random() < .5, r.random() < .5, a)
    for a in list(CREA) + [FONDI] + list(PIAZZA) + list(MANO):
        req, tav, forn = serve(a)
        for _ in range(varianti):
            scelte = [({}, tav, forn)] * max(1, len(req) * 2)  # riuscite
            scelte += [({k: +1}, tav, forn) for k in req] + [({k: -1}, tav, forn) for k in req]
            scelte += [({}, False, forn)] * tav + [({}, tav, False)] * forn
            for delta, t, f in scelte:
                inv = caso()
                inv.update({k: n + delta.get(k, 0) for k, n in req.items()})
                aggiungi("aria", 0, inv, t or (not tav and r.random() < .5), f or (not forn and r.random() < .5), a)
    return [(s, a, e) for (s, a), e in out.items()]
