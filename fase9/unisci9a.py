"""Unisce le parti dell'esperimento 9a e scrive il riassunto.

Uso:  python -m fase9.unisci9a parti/*.json.gz   (scrive risultati/esperimento9a.json.gz e stampa il riassunto)
"""
from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from collections import Counter

from .ponte import TRAGUARDI


def ic95(xs):
    m = statistics.mean(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def fmt(xs, cifre=3):
    m, h = ic95(xs)
    return f"mediana {statistics.median(xs):.{cifre}f}, media {m:.{cifre}f} ± {h:.{cifre}f}"


def primo_passo(curva, cervello, misura, soglia):
    for p in curva:
        if p[cervello][misura] >= soglia:
            return p["passi"]
    return None


def main(file):
    corse, base, param = [], None, None
    for f in file:
        with gzip.open(f, "rt") as g:
            d = json.load(g)
        corse += d["corse"]
        base, param = d["base"], d["param"]
    corse.sort(key=lambda c: c["seme"])
    with gzip.open("risultati/esperimento9a.json.gz", "wt") as g:
        json.dump({"param": param, "base": base, "corse": corse}, g)
    riassunto(corse, base, param, "Esperimento 9a")


def riassunto(corse, base, param, titolo):
    n = len(corse)
    print(f"{titolo}: {n} semi, {param['passi']} passi ciascuno, misure ogni {param['ogni']} passi.")
    print(f"Chi risponde sempre 'non succede nulla': regole {base['regole sempre nulla']:.3f}, "
          f"vissuto {base['vissuto sempre nulla']:.3f}.\n")

    print("Accuratezza nel tempo (mediana sui semi; S = simbolico, A = albero; 'eventi' = solo dove succede qualcosa)")
    print(f"{'passi':>7} | {'regole S':>8} {'A':>6} | {'eventi S':>8} {'A':>6} | {'vissuto S':>9} {'A':>6} | {'eventi S':>8} {'A':>6}")
    for i, p in enumerate(corse[0]["curva"]):
        v = lambda c, m: statistics.median(cc["curva"][i][c][m] for cc in corse)
        print(f"{p['passi']:>7} | {v('simbolico', 'regole'):>8.3f} {v('albero', 'regole'):>6.3f} | "
              f"{v('simbolico', 'regole eventi'):>8.3f} {v('albero', 'regole eventi'):>6.3f} | "
              f"{v('simbolico', 'vissuto'):>9.3f} {v('albero', 'vissuto'):>6.3f} | "
              f"{v('simbolico', 'vissuto eventi'):>8.3f} {v('albero', 'vissuto eventi'):>6.3f}")

    print("\nAlla fine")
    for c in ("simbolico", "albero"):
        for m in ("regole", "regole eventi", "vissuto", "vissuto eventi"):
            print(f"- {c}, {m}: {fmt([cc['curva'][-1][c][m] for cc in corse])}")
        for g in corse[0]["curva"][-1][c]["gruppi"]:
            print(f"    {g}: {fmt([cc['curva'][-1][c]['gruppi'][g] for cc in corse])}")

    print("\nPasso in cui si supera una soglia (mediana dei semi che ci arrivano; quanti ci arrivano)")
    for misura, soglie in (("vissuto", (0.95, 0.98)), ("vissuto eventi", (0.80, 0.90, 0.95)),
                           ("regole", (0.85, 0.90)), ("regole eventi", (0.25, 0.50, 0.75))):
        for s in soglie:
            parti = []
            for c in ("simbolico", "albero"):
                xs = [primo_passo(cc["curva"], c, misura, s) for cc in corse]
                ok = [x for x in xs if x is not None]
                parti.append(f"{c} {statistics.median(ok) if ok else '-'} ({len(ok)}/{n})")
            print(f"- {misura} >= {s}: " + "; ".join(parti))

    cas = [cc["curva"][-1]["simbolico"]["casuali riconosciuti"] for cc in corse]
    print(f"\nProve casuali dichiarate casuali dal simbolico alla fine: {fmt(cas)}")
    pian = [cc["piantina_casuale"] for cc in corse]
    print(f"Piantina dall'erba riconosciuta casuale (in più di metà delle prove): {sum(p > 0.5 for p in pian)}/{n} semi")

    print("\nAgente casuale: episodi e traguardi")
    ep = [cc["episodi"] for cc in corse]
    lunghezze = [param["passi"] / e for e in ep]
    print(f"- episodi in {param['passi']} passi: {fmt(ep, 1)}; passi per episodio {fmt(lunghezze, 0)}")
    tutti = [t for cc in corse for t in cc["traguardi_per_episodio"]]
    print(f"- traguardi per episodio: {fmt([bin(t).count('1') for t in tutti], 2)} (su 22, {len(tutti)} episodi)")
    for k, nome in enumerate(TRAGUARDI):
        q = sum((t >> k) & 1 for t in tutti) / len(tutti)
        semi = sum(any((t >> k) & 1 for t in cc["traguardi_per_episodio"]) for cc in corse)
        if q or semi:
            print(f"    {nome}: {100 * q:.1f}% degli episodi, almeno una volta in {semi}/{n} semi")

    print("\nPrima volta di ogni esito (mediana del passo; semi in cui accade)")
    prima = Counter()
    passi = {}
    for cc in corse:
        for k, v in cc["prima_volta"].items():
            prima[k] += 1
            passi.setdefault(k, []).append(v)
    for k, cnt in sorted(prima.items(), key=lambda kv: (-kv[1], statistics.median(passi[kv[0]]))):
        print(f"- {k}: passo {statistics.median(passi[k]):.0f}, {cnt}/{n} semi")

    print("\nRegole scelte dal simbolico alla fine (le 3 più frequenti tra i semi, per azione)")
    for az in corse[0]["regole_simbolico"]:
        cont = Counter(cc["regole_simbolico"][az] for cc in corse)
        print(f"- {az}:")
        for r, k in cont.most_common(3):
            print(f"    {k}/{n}: {r[:300]}")
    print(f"\nTempo per seme: {fmt([cc['secondi'] for cc in corse], 0)} s")


if __name__ == "__main__":
    main(sys.argv[1:])
