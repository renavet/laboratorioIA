"""Esperimento 1 della Fase 1: curiosità contro caso.

Uso (dalla cartella principale):  python3 -m esperimenti.esperimento1
Salva risultati/esperimento1.json e stampa il riassunto. Circa un minuto su un portatile.
"""
from __future__ import annotations

import json
import os
import random
import statistics

from mondo import genera_livello, step

from cervelli.base import Transizione, esito, situazione
from cervelli.simbolico import INDICE, SITUAZIONI, CervelloSimbolico
from esplorazione import STRATEGIE
from misura import accuratezza, insieme_di_test

DENSITA = {"normale": 0.15, "bassa": 0.05}
import sys
SEMI = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
PASSI = 2000
OGNI_LIVELLO = 50
OGNI_MISURA = 10


def nome(sit):
    return f"{sit[0]}/{sit[1]}"


def una_corsa(strategia: str, seme: int, densita: float, insieme) -> dict:
    rng = random.Random(seme)
    cervello = CervelloSimbolico(seme)
    scegli = STRATEGIE[strategia]
    curva, prima_vista, indovinata_prima = [], {}, {}
    superflue = 0  # previsione 5: passi spesi su situazioni incerte che Occam prevedeva già bene
    certezza = None  # primo passo in cui resta una sola ipotesi: il cervello "sa", non indovina
    ultimo, passo_ultimo = None, -1
    s = genera_livello(rng, densita_blocchi=densita)
    for passo in range(PASSI + 1):
        if certezza is None and len(cervello.spazio) == 1:
            certezza = passo
        if passo % OGNI_MISURA == 0:
            if certezza is None or passo_ultimo < certezza:
                tot, per_sit = accuratezza(cervello, insieme)
                ultimo = {"totale": tot, "per_situazione": {nome(k): v for k, v in per_sit.items()}}
                passo_ultimo = passo
            # dopo la certezza il cervello non cambia più: si riusa l'ultima misura
            curva.append({"passo": passo, **ultimo})
        if passo == PASSI:
            break
        if passo % OGNI_LIVELLO == 0:
            s = genera_livello(rng, densita_blocchi=densita)
        a = scegli(s, cervello, rng)
        dopo = step(s, a)
        t = Transizione(s, a, dopo)
        sit, e = situazione(s, a), esito(t)
        if sit not in prima_vista:
            prima_vista[sit] = passo
            indovinata_prima[sit] = cervello.predici_esito(sit) == e
            if strategia == "curiosa" and cervello.incertezza_situazione(sit) > 0 and indovinata_prima[sit]:
                superflue += 1
        cervello.update([t])
        s = dopo

    def primo(soglia):
        return next((p["passo"] for p in curva if p["totale"] >= soglia), None)

    return {
        "strategia": strategia, "seme": seme, "densita": densita,
        "passi_95": primo(0.95), "passi_100": primo(1.0), "passi_certezza": certezza,
        "prima_vista": {nome(k): v for k, v in prima_vista.items()},
        "indovinate_prima": sum(indovinata_prima.values()),
        "situazioni_viste": len(prima_vista),
        "verifiche_superflue": superflue,
        "curva": curva,
    }


def media(valori):
    v = [x for x in valori if x is not None]
    if not v:
        return "mai"
    m = statistics.mean(v)
    extra = f" ({len(valori) - len(v)} mai)" if len(v) < len(valori) else ""
    return f"{m:.0f}{extra}"


def main():
    risultati = []
    for nome_d, d in DENSITA.items():
        insieme = insieme_di_test(seme=0, densita_blocchi=d)
        for strategia in STRATEGIE:
            for seme in SEMI:
                r = una_corsa(strategia, seme, d, insieme)
                r["densita_nome"] = nome_d
                if seme >= 10:
                    r["curva"] = [{"passo": p["passo"], "totale": round(p["totale"], 4)} for p in r["curva"]]
                risultati.append(r)
    os.makedirs("risultati", exist_ok=True)
    if len(SEMI) <= 10:
        with open("risultati/esperimento1.json", "w") as f:
            json.dump(risultati, f)
    else:  # con molti semi il file è grande: compresso e con un nome a parte
        import gzip
        with gzip.open(f"risultati/esperimento1_{len(SEMI)}semi.json.gz", "wt") as f:
            json.dump(risultati, f)

    print("densità   strategia  passi→100%  passi→certezza  viste/9  indovinate prima  superflue")
    for nome_d in DENSITA:
        for strategia in STRATEGIE:
            rs = [r for r in risultati if r["densita_nome"] == nome_d and r["strategia"] == strategia]
            print(f"{nome_d:9} {strategia:9}  {media([r['passi_100'] for r in rs]):>10}  {media([r['passi_certezza'] for r in rs]):>14}"
                  f"  {statistics.mean(r['situazioni_viste'] for r in rs):7.1f}"
                  f"  {statistics.mean(r['indovinate_prima'] for r in rs):16.1f}"
                  f"  {statistics.mean(r['verifiche_superflue'] for r in rs):9.1f}")
    print("\nPrima osservazione media per situazione (passo):")
    for nome_d in DENSITA:
        for strategia in STRATEGIE:
            rs = [r for r in risultati if r["densita_nome"] == nome_d and r["strategia"] == strategia]
            riga = []
            for sit in SITUAZIONI:
                riga.append(f"{nome(sit)}={media([r['prima_vista'].get(nome(sit)) for r in rs])}")
            print(f"  {nome_d}/{strategia}: " + ", ".join(riga))


if __name__ == "__main__":
    main()
