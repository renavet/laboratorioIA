"""Fase 10b: il mondo 10 dentro Minecraft, attraverso ponte_js/ponte.js (Mineflayer).

`MondoMinecraft` ha la stessa interfaccia di mondo10.Mondo10 (passo, osserva, nuovo), quindi agenti e cervelli si usano
senza modifiche. L'esito non è calcolato da regole nostre: è la differenza tra ciò che il gioco mostra prima e dopo.

Confronto passo per passo con il simulatore, dallo stesso stato e con la stessa azione:
    python -m fase10.ponte10 --porta 25565 [--passi 300] [--seme 0] [--agente curiosa] [--prova]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import Counter

from . import mondo10 as M

QUI = os.path.join(os.path.dirname(__file__), "ponte_js")
_BLOCCO = {v: k for k, v in M.BLOCCHI_MC.items()}
_OGGETTO = {v: k for k, v in M.OGGETTI_MC.items()}


def richiesta(a) -> dict:
    """L'azione del mondo 10 come richiesta per il ponte."""
    if a in M.MOVIMENTI:
        return {"tipo": "muovi", "arg": M.AZIONI[a]}
    if a == M.SCAVA:
        return {"tipo": "scava"}
    if a in M.MANO:
        return {"tipo": "mano", "arg": M.OGGETTI_MC.get(M.MANI[M.MANO[a]])}
    if a in M.PIAZZA:
        return {"tipo": "piazza", "arg": M.BLOCCHI_MC[M.PIAZZA[a]]}
    if a in M.CREA:
        return {"tipo": "crea", "arg": M.OGGETTI_MC[M.CREA[a]]}
    return {"tipo": "fondi"}


class MondoMinecraft:
    def __init__(self, seme, porta=25565, passi_episodio=M.PASSI_EPISODIO, prova=False, cartella=QUI):
        self.seme, self.passi_episodio, self.episodi = seme, passi_episodio, 0
        self.p = subprocess.Popen(["node", "ponte.js", "--porta", str(porta)] + ["--prova"] * prova, cwd=cartella,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.errori = Counter()
        self._leggi()
        self.nuovo()

    def _leggi(self) -> dict:
        for riga in self.p.stdout:
            if riga.startswith("@@"):
                return json.loads(riga[2:])
        raise RuntimeError("il ponte si è chiuso: vedi i messaggi sopra")

    def _chiedi(self, **q) -> dict:
        self.p.stdin.write(json.dumps(q) + "\n")
        self.p.stdin.flush()
        r = self._leggi()
        if "errore" in r:
            self.errori[f"{q.get('tipo', q['cmd'])}: {r['errore']}"] += 1
        return r

    def chiudi(self):
        self.p.stdin.close()
        self.p.wait(timeout=20)

    def _stato(self, r):
        self.pos, self.direzione = tuple(r["pos"]), M.AZIONI.index(r["direzione"])
        # "vuota" vuol dire senza attrezzo: nel gioco un blocco raccolto può finire in mano da solo
        nome = _OGGETTO.get(r["mano"])
        self.mano = M.MANI.index(nome) if nome in M.MANI else 0
        self.inv = {o: r["inventario"].get(n, 0) for o, n in M.OGGETTI_MC.items()}
        for i, j, b in r["vista"]:
            if b is not None:
                self.mappa[(i, j)] = _BLOCCO[b]

    def nuovo(self):
        arena = M.arena(f"{self.seme}-{self.episodi}")
        self.episodi += 1
        self.mappa, self.t, self.traguardi = {}, 0, set()
        r = self._chiedi(cmd="arena", lato=M.LATO, blocchi=[[i, j, M.BLOCCHI_MC[b]] for (i, j), b in arena.items()])
        if "errore" in r:
            raise RuntimeError(r["errore"])
        self._stato(r)

    # stesse letture del mondo simulato, sullo stato riferito dal gioco
    blocco = M.Mondo10.blocco
    vicino = M.Mondo10.vicino
    bersaglio = M.Mondo10.bersaglio
    situazione = M.Mondo10.situazione
    osserva = M.Mondo10.osserva

    def passo(self, a) -> M.Passo:
        sit, bers = self.situazione(a), self.bersaglio(a)
        prima = (self.pos, self.blocco(bers), self.mano, self.inv)
        self._stato(self._chiedi(cmd="passo", **richiesta(a)))
        cambi = []
        if self.pos != prima[0]:
            cambi.append(M.SI_SPOSTA)
        if self.blocco(bers) != prima[1]:
            cambi.append(f"{prima[1]} -> {self.blocco(bers)}")
        if self.mano != prima[2] and a in M.MANO:
            cambi.append(f"in mano {M.MANI[self.mano]}")
        for o in M.OGGETTI:
            d = self.inv[o] - prima[3][o]
            if d:
                cambi.append(f"{o} {d:+d}")
                if d > 0 and f"ottieni {o}" in M.TRAGUARDI:
                    self.traguardi.add(f"ottieni {o}")
        if a in M.PIAZZA and cambi and f"piazza {M.PIAZZA[a]}" in M.TRAGUARDI:
            self.traguardi.add(f"piazza {M.PIAZZA[a]}")
        self.t += 1
        fine, trag = self.t >= self.passi_episodio, frozenset(self.traguardi)
        if fine:
            self.nuovo()
        return M.Passo(sit, a, tuple(sorted(cambi)), fine, trag, self.osserva())


def esito_simulato(vero, a) -> tuple:
    """Che cosa farebbe il simulatore dallo stato in cui si trova il gioco."""
    s = M.Mondo10(0)
    s.mappa = {p: b for p, b in vero.mappa.items() if b != "aria"}
    s.pos, s.direzione, s.mano, s.inv = vero.pos, vero.direzione, vero.mano, dict(vero.inv)
    return s.passo(a).esito


def main():
    from .agenti10 import AGENTI
    from .cervelli10 import CervelloSoglie
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", type=int, default=25565)
    ap.add_argument("--passi", type=int, default=300)
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--agente", default="curiosa", choices=sorted(AGENTI))
    ap.add_argument("--prova", action="store_true")
    ap.add_argument("--cartella", default=QUI, help="dove sta ponte.js con node_modules")
    x = ap.parse_args()
    m = MondoMinecraft(x.seme, x.porta, prova=x.prova, cartella=x.cartella)
    c = CervelloSoglie()
    g, oss = AGENTI[x.agente](c, x.seme), m.osserva()
    uguali, diversi, tempi = Counter(), Counter(), {}
    for _ in range(x.passi):
        a = g.scegli(oss)
        atteso, t0 = esito_simulato(m, a), time.time()
        p = m.passo(a)
        tempi.setdefault(M.AZIONI[a].split()[0], []).append(time.time() - t0)
        c.update([(p.situazione, p.azione, p.esito)])
        g.dopo(p)
        oss = p.oss
        uguali[bool(p.esito or atteso)] += p.esito == atteso
        if p.esito != atteso:
            diversi[f"{M.AZIONI[a]}: gioco «{M.nome_esito(p.esito)}», simulatore «{M.nome_esito(atteso)}»"] += 1
    print(f"concordi {sum(uguali.values())}/{x.passi} (dove succede qualcosa: {uguali[True]})")
    for k, n in diversi.most_common(30):
        print(f"{n:4d}  {k}")
    print("secondi medi:", {k: round(sum(v) / len(v), 2) for k, v in tempi.items()})
    print("errori del ponte:", dict(m.errori))
    m.chiudi()


if __name__ == "__main__":
    main()
