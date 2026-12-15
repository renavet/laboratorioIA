"""Unisce le parti dell'esperimento 8 e stampa il riassunto.

  python -m esperimenti.unisci8 risultati/esperimento8_*.json.gz

Salva l'unione in risultati/esperimento8.json.gz. Controlla che nessun compito compaia due volte.
"""
from __future__ import annotations

import gzip
import json
import sys

from esperimenti.esperimento8 import stampa


def unisci(nomi):
    out = {"compiti": [], "opzioni": None}
    for nome in nomi:
        with gzip.open(nome, "rt") as f:
            parte = json.load(f)
        if out["opzioni"] not in (None, parte["opzioni"]):
            raise ValueError(f"{nome}: opzioni diverse")
        out["opzioni"] = parte["opzioni"]
        out["compiti"].extend(parte["compiti"])
    chiavi = [(c["tipo"], c["replica"], c["arg"]) for c in out["compiti"]]
    if len(chiavi) != len(set(chiavi)):
        raise ValueError("compiti ripetuti: le parti si sovrappongono")
    return out


def main():
    out = unisci(sys.argv[1:])
    with gzip.open("risultati/esperimento8.json.gz", "wt") as f:
        json.dump(out, f)
    stampa(out)


if __name__ == "__main__":
    main()
