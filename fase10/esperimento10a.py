"""Esperimento 10a: imparare le regole di Minecraft nel mondo simulato.

Uso: python -m fase10.esperimento10a N_SEMI --strategia {casuale,curiosa} [--da 0] [--passi 5000] [--processi 4]
     [--uscita risultati/esperimento10a_X.json.gz] [--senza-fase9]

I tre cervelli (almeno k, albero, tabelle della Fase 9) imparano dagli stessi passi. Misura: accuratezza sulle prove
costruite, media tra "succede qualcosa" e "non succede nulla" (chi risponde sempre "nulla" fa 0,5).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from multiprocessing import Pool

from . import mondo10 as M
from .agenti10 import AGENTI
from .cervelli10 import Albero10, CervelloSoglie, simbolico9

PUNTI = (100, 250, 500, 1000, 2000, 3000, 5000, 10_000)
FINO_FASE9 = 1000  # le tabelle della Fase 9 si fermano qui: con tante quantità la loro ricerca diventa lentissima


def misura(prevedi, prove) -> dict:
    ok, n = [0, 0], [0, 0]
    for a, L in prove.items():
        for p, (_, e) in zip(prevedi([s for s, _ in L], a), L):
            i = int(bool(e))
            ok[i] += p == e
            n[i] += 1
    return {"nulla": ok[0] / n[0], "eventi": ok[1] / n[1], "media": (ok[0] / n[0] + ok[1] / n[1]) / 2}


def ricette_esatte(c) -> dict:
    """{ricetta: i requisiti imparati coincidono con quelli veri?}"""
    out = {}
    for a in list(M.CREA) + [M.FONDI]:
        q, tav, forn = M.serve(a)
        vero = {2 + M.OGGETTI.index(o): k for o, k in q.items()}
        vero.update({M.TAVOLO: 1} if tav else {})
        vero.update({M.FORNACE: 1} if forn else {})
        r = c.regole(a)
        out[M.AZIONI[a]] = len(r) == 1 and not r[0][0] and r[0][1] == vero
    return out


def una_corsa(arg):
    strategia, seme, passi, con9 = arg
    t0 = time.time()
    prove = {}
    for s, a, e in M.prove_costruite():
        prove.setdefault(a, []).append((s, e))
    m = M.Mondo10(seme)
    cs, ca = CervelloSoglie(), Albero10(seme)
    cervelli = {"almeno k": cs, "albero": ca}
    prevedi = {"almeno k": lambda ss, a: [cs.predict(s, a) for s in ss], "albero": ca.prevedi_molti}
    if con9:
        c9 = simbolico9(seme)
        cervelli["tabelle Fase 9"] = c9
        prevedi["tabelle Fase 9"] = lambda ss, a: [c9.predict(s, a) for s in ss]
    agente = AGENTI[strategia](cs, seme)
    oss, curva, prima, per_ep = m.osserva(), [], {}, []
    for i in range(1, passi + 1):
        p = m.passo(agente.scegli(oss))
        for n, c in cervelli.items():
            if n == "tabelle Fase 9" and i > FINO_FASE9:
                continue
            c.update([(p.situazione, p.azione, p.esito)])
        agente.dopo(p)
        for t in p.traguardi:
            prima.setdefault(t, i)
        if p.fine:
            per_ep.append(len(p.traguardi))
        oss = p.oss
        if i in PUNTI:
            curva.append({"passi": i, **{n: misura(f, prove) for n, f in prevedi.items()
                                             if n != "tabelle Fase 9" or i <= FINO_FASE9},
                          "ricette esatte": ricette_esatte(cs)})
    return {"seme": seme, "curva": curva, "prima_volta": prima, "traguardi_per_episodio": per_ep,
            "conteggi": dict(getattr(agente, "conteggi", {})),
            "regole": {M.AZIONI[a]: cs.descrivi(a) for a in range(M.N_AZIONI)}, "secondi": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_semi", type=int)
    ap.add_argument("--strategia", required=True, choices=sorted(AGENTI))
    ap.add_argument("--da", type=int, default=0)
    ap.add_argument("--passi", type=int, default=5000)
    ap.add_argument("--processi", type=int, default=4)
    ap.add_argument("--uscita", default=None)
    ap.add_argument("--senza-fase9", action="store_true")
    x = ap.parse_args()
    uscita = x.uscita or f"risultati/esperimento10a_{x.strategia}.json.gz"
    os.makedirs(os.path.dirname(uscita) or ".", exist_ok=True)
    corse = []
    with Pool(x.processi) as pool:
        lavori = [(x.strategia, s, x.passi, not x.senza_fase9) for s in range(x.da, x.da + x.n_semi)]
        for c in pool.imap_unordered(una_corsa, lavori):
            corse.append(c)
            u = c["curva"][-1]
            print(f"seme {c['seme']}: " + ", ".join(f"{k} {v['media']:.3f}" for k, v in u.items()
                                                    if isinstance(v, dict) and "media" in v)
                  + f", ricette esatte {sum(u['ricette esatte'].values())}/10, traguardi "
                  f"{len(c['prima_volta'])}/{len(M.TRAGUARDI)}, {c['secondi']:.0f} s", flush=True)
            with gzip.open(uscita, "wt") as f:
                json.dump({"param": vars(x), "corse": sorted(corse, key=lambda c: c["seme"])}, f)


if __name__ == "__main__":
    main()
