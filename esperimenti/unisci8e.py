"""Unisce le parti dell'esperimento 8e e stampa il riassunto.

  python -m esperimenti.unisci8e risultati/esperimento8e_*.json.gz
"""
from __future__ import annotations

import gzip
import json
import sys

from esperimenti.esperimento8e import stampa


def unisci(nomi):
    out = {"corse": [], "valutazioni": None}
    for nome in nomi:
        with gzip.open(nome, "rt") as f:
            parte = json.load(f)
        if out["valutazioni"] not in (None, parte["valutazioni"]):
            raise ValueError(f"{nome}: valutazioni diverse")
        out["valutazioni"] = parte["valutazioni"]
        out["corse"].extend(parte["corse"])
    chiavi = [(c["esperimento"], c["metodo"], c["replica"]) for c in out["corse"]]
    if len(chiavi) != len(set(chiavi)):
        raise ValueError("corse ripetute: le parti si sovrappongono")
    return out


def main():
    out = unisci(sys.argv[1:])
    with gzip.open("risultati/esperimento8e.json.gz", "wt") as f:
        json.dump(out, f)
    stampa(out)


if __name__ == "__main__":
    main()
