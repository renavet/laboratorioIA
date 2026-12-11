"""Unisce le parti dell'esperimento 7 e stampa il riassunto.

  python -m esperimenti.unisci7 risultati/esperimento7_*.json.gz

Salva l'unione in risultati/esperimento7.json.gz. Controlla che nessuna corsa compaia due volte.
"""
from __future__ import annotations

import gzip
import json
import sys

from esperimenti.esperimento7 import stampa


def unisci(nomi):
    out = {"corse": [], "passi": None, "limite": None}
    for nome in nomi:
        with gzip.open(nome, "rt") as f:
            parte = json.load(f)
        for campo in ("passi", "limite"):
            if out[campo] not in (None, parte[campo]):
                raise ValueError(f"{nome}: {campo} diverso")
            out[campo] = parte[campo]
        out["corse"].extend(parte["corse"])
    chiavi = [(r["esperimento"], r["cervello"], r["strategia"], r["seme"]) for r in out["corse"]]
    if len(chiavi) != len(set(chiavi)):
        raise ValueError("corse ripetute: le parti si sovrappongono")
    return out


def main():
    out = unisci(sys.argv[1:])
    with gzip.open("risultati/esperimento7.json.gz", "wt") as f:
        json.dump(out, f)
    stampa(out)


if __name__ == "__main__":
    main()
