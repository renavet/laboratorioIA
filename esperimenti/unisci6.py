"""Unisce le parti dell'esperimento 6 e stampa il riassunto.

  python -m esperimenti.unisci6 risultati/esperimento6_*.json.gz

Salva l'unione in risultati/esperimento6.json.gz. Se una corsa compare due volte si tiene quella senza errore.
"""
from __future__ import annotations

import gzip
import json
import sys

from esperimenti.esperimento6 import stampa


def unisci(nomi):
    out = {"6a": [], "6b": [], "6c": [], "passi": None, "modello": None}
    for nome in nomi:
        with gzip.open(nome, "rt") as f:
            parte = json.load(f)
        for campo in ("passi", "modello"):
            if out[campo] not in (None, parte[campo]):
                raise ValueError(f"{nome}: {campo} diverso ({parte[campo]} invece di {out[campo]})")
            out[campo] = parte[campo]
        for k in ("6a", "6b", "6c"):
            out[k].extend(parte[k])
    for k in ("6a", "6b"):  # una corsa ripetuta (la prima finita con un errore): si tiene quella senza errore
        migliori = {}
        for r in out[k]:
            chiave = (r["strategia"], r["anonimi"], r["seme"])
            if chiave not in migliori or (migliori[chiave]["errore"] and not r["errore"]):
                migliori[chiave] = r
        if len(migliori) != len(out[k]):
            print(f"{k}: {len(out[k]) - len(migliori)} corse ripetute scartate", file=sys.stderr)
        out[k] = sorted(migliori.values(), key=lambda r: (r["seme"], r["strategia"], r["anonimi"]))
    return out


def main():
    out = unisci(sys.argv[1:])
    with gzip.open("risultati/esperimento6.json.gz", "wt") as f:
        json.dump(out, f)
    stampa(out)


if __name__ == "__main__":
    main()
