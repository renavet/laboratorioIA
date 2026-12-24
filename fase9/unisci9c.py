"""Unisce le parti dell'esperimento 9c e scrive il riassunto.

Uso:  python -m fase9.unisci9c parti/*.json.gz   (scrive risultati/esperimento9c.json.gz e stampa il riassunto)
"""
from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import Counter

from .primitive9 import INIZIO_CELLE

METODI = ("vuoto", "solo bersaglio e inventario", "nostre", "tutte", "golosa", "evoluzione", "caso")
AZIONI_RICETTE = ("piazza tavolo", "crea piccone di legno", "piazza fornace", "crea piccone di pietra",
                  "crea piccone di ferro", "fai")


def scheda(r, m):
    return r["riferimenti"][m] if m in r["riferimenti"] else r[m]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def main(file):
    repliche, param = [], None
    for f in file:
        with gzip.open(f, "rt") as g:
            d = json.load(g)
        repliche += d["repliche"]
        param = d["param"]
    repliche.sort(key=lambda r: r["seme"])
    n = len(repliche)
    with gzip.open("risultati/esperimento9c.json.gz", "wt") as g:
        json.dump({"param": param, "repliche": repliche}, g)
    print(f"Esperimento 9c: {n} repliche, {param['passi']} passi dell'agente a catene, "
          f"{param['valutazioni']} valutazioni per evoluzione e caso.\n")
    print("Idoneità (accuratezza bilanciata, area sotto la curva): mediana [min-max]; ultimo punto eventi/nulla")
    for m in METODI:
        f = [scheda(r, m)["idoneita"] for r in repliche]
        fin = [scheda(r, m)["finale"] for r in repliche]
        dim = [len(scheda(r, m)["insieme"]) for r in repliche]
        val = [scheda(r, m).get("valutazioni") for r in repliche]
        extra = f"; valutazioni mediana {med(val):.0f}" if val[0] is not None else ""
        print(f"  {m:28s} {med(f):.3f} [{min(f):.3f}-{max(f):.3f}]  eventi {med([x[0] for x in fin]):.3f}, "
              f"nulla {med([x[1] for x in fin]):.3f}; primitive mediana {med(dim):.0f}{extra}")

    g = [r["golosa"] for r in repliche]
    nostre = [scheda(r, "nostre")["idoneita"] for r in repliche]
    solo = [scheda(r, "solo bersaglio e inventario")["idoneita"] for r in repliche]
    tutte = [scheda(r, "tutte")["idoneita"] for r in repliche]
    ev = [r["evoluzione"]["idoneita"] for r in repliche]
    print("\nPrevisioni")
    print(f"  P4a  nostre - solo bersaglio e inventario: mediana {100 * med([a - b for a, b in zip(nostre, solo)]):.1f} "
          f"punti")
    pos = []
    for x in g:
        k = x["ordine"].index("tavolo entro 1") if "tavolo entro 1" in x["ordine"] else None
        pos.append(k)
    print(f"  P4b  'tavolo entro 1' nella golosa: {sum('tavolo entro 1' in x['nomi'] for x in g)}/{n}; "
          f"tra le prime 5 aggiunte: {sum(k is not None and k < 5 for k in pos)}/{n}; "
          f"'tavolo entro 2': {sum('tavolo entro 2' in x['nomi'] for x in g)}, "
          f"'tavolo entro 3': {sum('tavolo entro 3' in x['nomi'] for x in g)}")
    print(f"  P4c  golosa >= nostre: {sum(a >= b for a, b in zip([x['idoneita'] for x in g], nostre))}/{n}; "
          f"con meno di 12 primitive: {sum(len(x['insieme']) < 12 for x in g)}/{n}")
    print(f"  P4d  'fornace entro 1' nella golosa: {sum('fornace entro 1' in x['nomi'] for x in g)}/{n}")
    celle = [sum(p >= INIZIO_CELLE for p in x["insieme"]) for x in g]
    print(f"  P4e  caselle della finestra nella golosa: mediana {med(celle)} (per replica {celle})")
    print(f"  P4f  tutte / golosa: mediana {med([a / x['idoneita'] for a, x in zip(tutte, g)]):.3f}")
    print(f"  P5c  evoluzione entro 0,5 punti dalla golosa (o sopra): "
          f"{sum(e >= x['idoneita'] - 0.005 for e, x in zip(ev, g))}/{n}")

    print("\nPrimitive scelte dalla golosa (in quante repliche):")
    conta = Counter(nm for x in g for nm in x["nomi"])
    print("  " + "; ".join(f"{k} {v}" for k, v in conta.most_common()))
    print("Primitive nel migliore dell'evoluzione (in almeno 3 repliche):")
    conta = Counter(nm for r in repliche for nm in r["evoluzione"]["nomi"])
    print("  " + "; ".join(f"{k} {v}" for k, v in conta.most_common() if v >= 3))

    print("\nRicette: accuratezza dove succede qualcosa, all'ultimo punto (mediana sulle repliche)")
    print("  " + " " * 24 + "".join(f"{m[:14]:>16s}" for m in METODI[1:]))
    for a in AZIONI_RICETTE:
        riga = []
        for m in METODI[1:]:
            riga.append(med([scheda(r, m)["per_azione"].get(a, (None,))[0] for r in repliche]))
        print(f"  {a:24s}" + "".join(f"{x:16.3f}" for x in riga))
    print("\nQuante volte l'agente ha visto le ricette riuscire (mediana sulle repliche)")
    for k in ("piazza tavolo: bersaglio -> tavolo, legno -2", "crea piccone di legno: legno -1, piccone di legno +1",
              "piazza fornace: bersaglio -> fornace, pietra -1",
              "crea piccone di pietra: legno -1, piccone di pietra +1, pietra -1"):
        v = [r["esiti_vissuti"].get(k, 0) for r in repliche]
        print(f"  {k}: mediana {med(v)}, repliche con almeno una {sum(x > 0 for x in v)}/{n}")
    print(f"\nTempo per replica: mediana {med([r['secondi'] for r in repliche]):.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
