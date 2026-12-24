"""Unisce le parti dell'esperimento 9b (tutte le strategie) e scrive il riassunto.

Uso:  python -m fase9.unisci9b parti/*.json.gz   (scrive risultati/esperimento9b.json.gz e stampa il riassunto)
"""
from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import defaultdict

from .ponte import TRAGUARDI
from .unisci9a import fmt, riassunto

# Le ricette e le raccolte rare, in ordine di difficoltà.
RARI = [("piazza tavolo", "bersaglio -> tavolo, legno -2"),
        ("crea piccone di legno", "legno -1, piccone di legno +1"),
        ("fai", "bersaglio -> sentiero, pietra +1"),
        ("piazza fornace", "bersaglio -> fornace, pietra -1"),
        ("crea piccone di pietra", "legno -1, piccone di pietra +1, pietra -1"),
        ("fai", "bersaglio -> sentiero, carbone +1"),
        ("fai", "bersaglio -> sentiero, ferro +1"),
        ("crea piccone di ferro", "carbone -1, ferro -1, legno -1, piccone di ferro +1, pietra -1"),
        ("fai", "bersaglio -> sentiero, diamante +1")]


def main(file):
    per = defaultdict(list)
    base = param = None
    for f in file:
        with gzip.open(f, "rt") as g:
            d = json.load(g)
        for c in d["corse"]:
            per[c["strategia"]].append(c)
        base, param = d["base"], d["param"]
    ordine = [s for s in ("casuale", "curiosa locale", "pianificata", "catene senza coppie", "catene",
                                "traguardi") if s in per]
    for s in ordine:
        per[s].sort(key=lambda c: c["seme"])
    uscita = ("risultati/esperimento9d.json.gz" if "traguardi" in ordine else
              "risultati/esperimento9b_bis.json.gz" if any(s.startswith("catene") for s in ordine) else
              "risultati/esperimento9b.json.gz")
    with gzip.open(uscita, "wt") as g:
        json.dump({"param": param, "base": base, "corse": {s: per[s] for s in ordine}}, g)

    print(f"Esperimento {'9d' if '9d' in uscita else '9b-bis' if 'bis' in uscita else '9b'}: {', '.join(f'{s} {len(per[s])} semi' for s in ordine)}; {param['passi']} passi.\n")
    print("Confronto alla fine (cervello simbolico, che guida la curiosità; albero tra parentesi)")
    for m in ("regole eventi", "vissuto eventi", "regole"):
        print(f"- {m}:")
        for s in ordine:
            xs = [c["curva"][-1]["simbolico"][m] for c in per[s]]
            ys = [c["curva"][-1]["albero"][m] for c in per[s]]
            print(f"    {s:15} {fmt(xs)}   (albero mediana {statistics.median(ys):.3f})")
    print("- traguardi per episodio:")
    for s in ordine:
        tutti = [bin(t).count("1") for c in per[s] for t in c["traguardi_per_episodio"]]
        ep = [c["episodi"] for c in per[s]]
        print(f"    {s:15} {fmt(tutti, 2)}; episodi in {param['passi']} passi mediana {statistics.median(ep):.0f}")
    if all("fine_episodi" in c for s in ordine for c in per[s]):
        meta = param["passi"] // 2
        print(f"- traguardi per episodio, solo episodi finiti dopo il passo {meta}:")
        seconda = {}
        for s in ordine:
            seconda[s] = [t for c in per[s] for t, f in zip(c["traguardi_per_episodio"], c["fine_episodi"])
                          if f > meta]
            print(f"    {s:15} {fmt([bin(t).count('1') for t in seconda[s]], 2)} ({len(seconda[s])} episodi)")
        print("- quota di episodi della seconda metà che prendono ogni traguardo:")
        for k, nome in enumerate(TRAGUARDI):
            q = [sum((t >> k) & 1 for t in seconda[s]) / max(len(seconda[s]), 1) for s in ordine]
            if any(q):
                print(f"    {nome:22}" + "".join(f"{s} {100 * x:5.1f}%   " for s, x in zip(ordine, q)))
    print("\nRicette e raccolte rare: semi in cui accadono; mediana del passo della prima volta")
    for az, es in RARI:
        k = f"{az}: {es}"
        parti = []
        for s in ordine:
            xs = [c["prima_volta"][k] for c in per[s] if k in c["prima_volta"]]
            parti.append(f"{s} {len(xs)}/{len(per[s])}" + (f" (passo {statistics.median(xs):.0f})" if xs else ""))
        print(f"- {az} -> {es}: " + "; ".join(parti))
    for s in ordine:
        print("\n" + "=" * 100)
        riassunto(per[s], base, param, f"Strategia {s}")


if __name__ == "__main__":
    main(sys.argv[1:])
