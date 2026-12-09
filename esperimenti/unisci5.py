"""Unisce le parti dell'esperimento 5 calcolate su macchine diverse e stampa il riassunto.

  python3 -m esperimenti.unisci5 risultati/esperimento5_*.json.gz

Salva l'unione in risultati/esperimento5.json.gz. Controlla che nessun seme compaia due volte.
"""
from __future__ import annotations

import gzip
import json
import sys

from esperimenti.esperimento5 import stampa


def unisci(nomi):
    out = {"5a": [], "5b": [], "5c": [], "passi": None}
    for nome in nomi:
        with gzip.open(nome, "rt") as f:
            parte = json.load(f)
        if out["passi"] not in (None, parte["passi"]):
            raise ValueError(f"{nome}: passi diversi ({parte['passi']} invece di {out['passi']})")
        out["passi"] = parte["passi"]
        for k in ("5a", "5b", "5c"):
            out[k].extend(parte[k])
    for k, campi in (("5a", ("arch", "strategia", "seme")), ("5b", ("arch", "strategia", "seme"))):
        chiavi = [tuple(r[c] for c in campi) for r in out[k]]
        if len(chiavi) != len(set(chiavi)):
            raise ValueError(f"semi ripetuti in {k}: le parti si sovrappongono")
    return out


def main():
    out = unisci(sys.argv[1:])
    with gzip.open("risultati/esperimento5.json.gz", "wt") as f:
        json.dump(out, f)
    stampa(out)


if __name__ == "__main__":
    main()
