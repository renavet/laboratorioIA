"""Esperimento 9c: la macchina sceglie le primitive (cosa guardare) in Craftax Classic.

Uso:  python -m fase9.esperimento9c N_REPLICHE [--da 0] [--passi 10000] [--valutazioni 960] [--parte nome]

Per ogni replica: l'agente a catene della 9b-bis agisce per `passi` passi con il seme della replica e si
registrano le primitive candidate (primitive9.py) prima di ogni azione. Poi si cerca l'insieme di primitive
con l'idoneità migliore (alberi per azione, area sotto la curva, accuratezza bilanciata sulle prove con tavolo e
fornace a 1-3 caselle): aggiunta golosa, evoluzione senza specie e ricerca a caso con `valutazioni`
valutazioni, e i riferimenti (solo bersaglio e inventario, le nostre 16 della 9a, tutte le 125).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections import Counter

from evoluzione8 import evolvi, ricerca_casuale

from .ponte import AZIONI, nome_esito
from .primitive9 import (NOMI, NOSTRE, PUNTI, SOLO_DAVANTI_INVENTARIO, TUTTE, Valutatore9, aggiunta_golosa9, nomi,
                         prove_9c, registra)


def una_replica(seme, prove, passi, valutazioni):
    t0 = time.time()
    dati = registra(seme, passi)
    t_reg = time.time() - t0
    v = Valutatore9(dati, prove)
    ultimo = v.punti[-1]

    def scheda(insieme, extra=None):
        return {"insieme": sorted(insieme), "nomi": nomi(insieme), "idoneita": v(insieme),
                "finale": v.accuratezze(insieme, ultimo), "per_azione": v.per_azione(insieme, ultimo),
                **(extra or {})}

    out = {"seme": seme, "secondi_registra": t_reg,
           "esiti_vissuti": Counter(f"{AZIONI[a]}: {nome_esito(e)}" for a, e in zip(dati[1], dati[2])),
           "riferimenti": {n: scheda(s) for n, s in (("vuoto", frozenset()), ("solo bersaglio e inventario",
                                                                                 SOLO_DAVANTI_INVENTARIO),
                                                       ("nostre", NOSTRE), ("tutte", TUTTE))}}
    t = time.time()
    g = aggiunta_golosa9(v)
    out["golosa"] = scheda(g.scelto, {"valutazioni": len(g.visti), "secondi": time.time() - t,
                                      "ordine": [NOMI[p] for p in g.ordine]})
    t = time.time()
    e = evolvi(v, seme, con_specie=False, popolazione=24, generazioni=valutazioni // 24)
    out["evoluzione"] = scheda(e.migliore[0], {"valutazioni": len(e.visti), "secondi": time.time() - t,
                                               "storia": e.storia[::10]})
    t = time.time()
    c = ricerca_casuale(v, seme, valutazioni)
    out["caso"] = scheda(c.migliore[0], {"valutazioni": len(c.visti), "secondi": time.time() - t})
    out["secondi"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_repliche", type=int)
    ap.add_argument("--da", type=int, default=0)
    ap.add_argument("--passi", type=int, default=10_000)
    ap.add_argument("--valutazioni", type=int, default=960)
    ap.add_argument("--parte", default="")
    args = ap.parse_args()
    t = time.time()
    prove = prove_9c()
    print(f"prove {len(prove[1])} ({time.time() - t:.0f} s)", flush=True)
    os.makedirs("risultati", exist_ok=True)
    nome = f"risultati/esperimento9c{'_' + args.parte if args.parte else ''}.json.gz"
    repliche = []
    for seme in range(args.da, args.da + args.n_repliche):
        r = una_replica(seme, prove, args.passi, args.valutazioni)
        repliche.append(r)
        rif = r["riferimenti"]
        print(f"replica {seme}: solo {rif['solo bersaglio e inventario']['idoneita']:.3f}, "
              f"nostre {rif['nostre']['idoneita']:.3f}, tutte {rif['tutte']['idoneita']:.3f}, "
              f"golosa {r['golosa']['idoneita']:.3f} ({len(r['golosa']['insieme'])} primitive, "
              f"{r['golosa']['valutazioni']} valutazioni), evoluzione {r['evoluzione']['idoneita']:.3f}, "
              f"caso {r['caso']['idoneita']:.3f} | {r['secondi']:.0f} s", flush=True)
        print("   golosa:", ", ".join(r["golosa"]["nomi"]), flush=True)
        with gzip.open(nome, "wt") as f:
            json.dump({"param": vars(args), "punti": list(PUNTI), "repliche": repliche}, f)


if __name__ == "__main__":
    main()
