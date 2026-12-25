"""Unisce i semi dell'esperimento 9e (uno o più modelli) e scrive il riassunto.

Uso:  python -m fase9.unisci9e cartella/esperimento9e_*.json.gz   (scrive risultati/esperimento9e.json.gz)
"""
from __future__ import annotations

import gzip
import os
import json
import statistics
import sys
from collections import defaultdict

MISURE = ("regole eventi", "ricette mai viste", "vissuto eventi", "regole")


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def main(file):
    per = defaultdict(list)
    for f in file:
        with gzip.open(f, "rt") as g:
            c = json.load(g)["corsa"]
        per[c["modello"]].append(c)
    os.makedirs("risultati", exist_ok=True)
    with gzip.open("risultati/esperimento9e.json.gz", "wt") as g:
        json.dump({m: sorted(L, key=lambda c: c["seme"]) for m, L in per.items()}, g)
    for modello, corse in sorted(per.items()):
        corse.sort(key=lambda c: c["seme"])
        cervelli = [k for k in corse[0]["curva"][-1] if isinstance(corse[0]["curva"][-1][k], dict)]
        print(f"Modello {modello}: {len(corse)} semi (semi {corse[0]['seme']}-{corse[-1]['seme']}), "
              f"{corse[0]['curva'][-1]['passi']} passi dell'agente ai traguardi.\n")
        for mis in MISURE:
            print(f"- {mis} (mediana sui semi)")
            passi = [p["passi"] for p in corse[0]["curva"]]
            print("    passi        " + "".join(f"{n:>14}" for n in cervelli))
            for j, n in enumerate(passi):
                riga = [med([c["curva"][j][k][mis] for c in corse if j < len(c["curva"])]) for k in cervelli]
                print(f"    {n:>6}       " + "".join(f"{x:14.3f}" for x in riga))
        n_mai = [c["curva"][-1]["n ricette mai viste"] for c in corse]
        print(f"\nProve di ricette mai viste per seme: mediana {med(n_mai)}")
        print("\nChiamate al modello e programmi")
        for v in corse[0]["llm"]:
            ch = [c["llm"][v]["conti"]["chiamate"] for c in corse]
            tok = [c["llm"][v]["conti"]["token_ingresso"] + c["llm"][v]["conti"]["token_uscita"] for c in corse]
            sec = [c["llm"][v]["conti"]["secondi"] for c in corse]
            senza = sum(c["llm"][v]["codice"] is None for c in corse)
            print(f"  {v:10} chiamate mediana {med(ch)} (min {min(ch)}, max {max(ch)}); token mediana {med(tok):.0f}; "
                  f"secondi di modello mediana {med(sec):.0f}; semi senza programma {senza}")
        print("\nConfronto per seme a fine corsa (regole eventi)")
        for c in corse:
            u = c["curva"][-1]
            print(f"  seme {c['seme']:3}: " + ", ".join(f"{k} {u[k]['regole eventi']:.3f}" for k in cervelli)
                  + " | mai viste " + ", ".join(f"{k} {u[k]['ricette mai viste'] if u[k]['ricette mai viste'] is None else round(u[k]['ricette mai viste'], 3)}" for k in cervelli))
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
