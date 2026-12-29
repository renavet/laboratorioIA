"""Unisce le parti dell'esperimento 10a e stampa il riassunto.

Uso: python -m fase10.unisci10a parti/*.json.gz   -> risultati/esperimento10a.json.gz e riassunto a schermo
"""
from __future__ import annotations

import gzip
import json
import statistics
import sys

from . import mondo10 as M


def ic(xs) -> str:
    """media ± semiampiezza dell'intervallo al 95%."""
    s = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{100 * statistics.mean(xs):5.1f} ± {196 * s / len(xs) ** .5:3.1f}"


def main():
    gruppi = {}
    for f in sys.argv[1:]:
        with gzip.open(f, "rt") as fh:
            d = json.load(fh)
        gruppi.setdefault((d["param"]["strategia"], d["param"]["passi"]), []).extend(d["corse"])
    for (strategia, passi), corse in sorted(gruppi.items()):
        corse.sort(key=lambda c: c["seme"])
        print(f"\n=== {strategia}, {passi} passi, {len(corse)} semi ({corse[0]['seme']}-{corse[-1]['seme']}) ===")
        print("accuratezza % sulle prove costruite (media eventi/nulla):")
        nomi = ("almeno k", "albero", "tabelle Fase 9")
        print(f"{'passi':>6} " + " ".join(f"{n:>15}" for n in nomi) + "   ricette esatte su 10 | almeno k: eventi, nulla")
        for i, u in enumerate(corse[0]["curva"]):
            L = [c["curva"][i] for c in corse]
            print(f"{u['passi']:>6} " + " ".join(f"{ic([x[n]['media'] for x in L]) if n in u else '-':>15}" for n in nomi)
                  + f"   {statistics.mean(sum(x['ricette esatte'].values()) for x in L):.2f}"
                  + f" | {ic([x['almeno k']['eventi'] for x in L])}, {ic([x['almeno k']['nulla'] for x in L])}")
        print("ricette esatte alla fine (semi):", {k: sum(c["curva"][-1]["ricette esatte"][k] for c in corse)
                                                  for k in corse[0]["curva"][-1]["ricette esatte"]})
        print("traguardi: semi in cui è raggiunto, passo mediano della prima volta")
        for t in M.TRAGUARDI:
            v = [c["prima_volta"][t] for c in corse if t in c["prima_volta"]]
            print(f"  {t:32} {len(v):4d}  {statistics.median(v) if v else '-'}")
        ep = [c["traguardi_per_episodio"] for c in corse]
        print(f"traguardi per episodio: primo {statistics.mean(e[0] for e in ep):.2f}, "
              f"ultimo {statistics.mean(e[-1] for e in ep):.2f}, media {statistics.mean(map(statistics.mean, ep)):.2f}")
        print(f"secondi per seme: {statistics.mean(c['secondi'] for c in corse):.0f}")
    with gzip.open("risultati/esperimento10a.json.gz", "wt") as fh:
        json.dump({f"{s} {p}": c for (s, p), c in gruppi.items()}, fh)


if __name__ == "__main__":
    main()
