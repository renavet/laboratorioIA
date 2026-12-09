"""Esperimenti della Fase 3.

  python3 -m esperimenti.esperimento3 [semi_3a] [semi_3b]     (default 1000 e 100)

3a: casuale, curiosa a un passo e curiosa che pianifica nel mondo della Fase 2 (3000 passi).
3b: compiti "raggiungi la casella" con modelli congelati dopo 25-400 passi di esplorazione,
    eseguiti ad anello aperto o ripianificando alla sorpresa. Riferimento: il modello vero.
Salva risultati/esperimento3.json.gz e stampa il riassunto.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import multiprocessing
import os
import random
import statistics as st
import sys

from mondo import genera_livello, step

from cervelli.base import Transizione, situazione2
from cervelli.simbolico2 import CervelloSimbolico2
from compiti import MODI_OTTIMISTI, TIPI_COMPITO, esegui, genera_compiti
from esplorazione import scegli_casuale, scegli_curiosa
from misura2 import TIPI, accuratezza2, insieme_di_test2, tipo
from pianifica import CuriositaPianificata

PARAM2 = {"max_chiavi": 2, "max_porte": 2}
PASSI, OGNI_LIVELLO, OGNI_MISURA = 3000, 50, 10
BUDGET = (25, 50, 100, 200, 400)
MODI = ("aperto", "ripianifica") + MODI_OTTIMISTI
STRATEGIE3 = ("casuale", "curiosa", "pianificata")

_INSIEME = None
_COMPITI = None  # 10 insiemi di 30 compiti, generati una volta e condivisi tra i semi (seme % 10)


def _sceglitore(nome):
    if nome == "casuale":
        return scegli_casuale
    if nome == "curiosa":
        return scegli_curiosa
    return CuriositaPianificata()


def corsa_3a(strategia, seme):
    rng = random.Random(seme)
    c = CervelloSimbolico2(seme)
    scegli = _sceglitore(strategia)
    cache = {}
    primo_100 = {t: None for t in TIPI}
    primo_tot = certezza = None
    prima_vista = {}
    s = genera_livello(rng, **PARAM2)
    for passo in range(PASSI + 1):
        if certezza is None and len(c.comitato) == 1:
            certezza = passo
        if passo % OGNI_MISURA == 0:
            if c._scelto not in cache:
                cache[c._scelto] = accuratezza2(c, _INSIEME)
            tot, per_tipo = cache[c._scelto]
            if primo_tot is None and tot == 1.0:
                primo_tot = passo
            for t, v in per_tipo.items():
                if primo_100[t] is None and v == 1.0:
                    primo_100[t] = passo
        if passo == PASSI:
            break
        if passo % OGNI_LIVELLO == 0:
            s = genera_livello(rng, **PARAM2)
        a = scegli(s, c, rng)
        dopo = step(s, a)
        prima_vista.setdefault(tipo(situazione2(s, a)), passo)
        c.update([Transizione(s, a, dopo)])
        s = dopo
    return {"strategia": strategia, "seme": seme, "passi_100": primo_tot, "certezza": certezza,
            "passi_100_tipo": primo_100, "prima_vista": prima_vista}


def corsa_3b(seme):
    rng = random.Random(seme)
    c = CervelloSimbolico2(seme)
    scegli = CuriositaPianificata()
    istantanee = {}
    s = genera_livello(rng, **PARAM2)
    for passo in range(max(BUDGET) + 1):
        if passo in BUDGET:
            istantanee[passo] = copy.deepcopy(c)
        if passo == max(BUDGET):
            break
        if passo % OGNI_LIVELLO == 0:
            s = genera_livello(rng, **PARAM2)
        a = scegli(s, c, rng)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        s = dopo
    vero = CervelloSimbolico2(seme)
    vero.update(_INSIEME)
    istantanee["vero"] = vero
    compiti = _COMPITI[seme % len(_COMPITI)]
    righe = []
    for budget, cerv in istantanee.items():
        acc = accuratezza2(cerv, _INSIEME)[0]
        for modo in MODI:
            for k, compito in enumerate(compiti):
                r = esegui(compito, cerv, modo, random.Random(f"{seme}-{k}"))
                righe.append({"seme": seme, "budget": budget, "accuratezza": acc, "modo": modo,
                              "tipo": compito["tipo"], "ottimo": compito["ottimo"], **r})
    return righe


def _esegui(compito):
    if compito[0] == "3a":
        return "3a", [corsa_3a(compito[1], compito[2])]
    return "3b", corsa_3b(compito[1])


def riassunto(valori):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return f"{st.mean(v):.0f}±{ic:.0f} (med {st.median(v):.0f})" + (f" [{mai} mai]" if mai else "")


def main():
    global _INSIEME, _COMPITI
    n3a = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    n3b = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    _INSIEME = insieme_di_test2(0)[0]
    with multiprocessing.Pool() as pool:
        _COMPITI = pool.map(genera_compiti, range(min(10, max(n3b, 1))))
    lavori = [("3b", seme) for seme in range(n3b)]
    lavori += [("3a", strat, seme) for strat in STRATEGIE3 for seme in range(n3a)]
    out = {"3a": [], "3b": []}
    with multiprocessing.Pool() as pool:
        for chiave, righe in pool.imap_unordered(_esegui, lavori):
            out[chiave].extend(righe)
    os.makedirs("risultati", exist_ok=True)
    nome = "risultati/esperimento3.json.gz" if n3a else "risultati/esperimento3_ottimista.json.gz"
    with gzip.open(nome, "wt") as f:
        json.dump(out, f)

    if n3a:
        print(f"3a — {n3a} semi, passi per il 100% (media ± IC95%, mediana)")
    for strat in STRATEGIE3 if n3a else ():
        rs = [r for r in out["3a"] if r["strategia"] == strat]
        print(f"  {strat}: totale {riassunto([r['passi_100'] for r in rs])}; certezza {riassunto([r['certezza'] for r in rs])}")
        for t in TIPI:
            print(f"      {t:20} 100%: {riassunto([r['passi_100_tipo'][t] for r in rs]):30} "
                  f"prima volta: {riassunto([r['prima_vista'].get(t) for r in rs])}")
    print(f"\n3b — {n3b} semi, quota di successi (e 'impossibile' dichiarato all'inizio)")
    for budget in list(BUDGET) + ["vero"]:
        rs = [r for r in out["3b"] if r["budget"] == budget]
        acc = st.mean(r["accuratezza"] for r in rs)
        riga = f"  budget {str(budget):5} (accuratezza media {acc:.3f}):"
        for modo in MODI:
            for t in TIPI_COMPITO:
                x = [r for r in rs if r["modo"] == modo and r["tipo"] == t]
                succ = sum(r["successo"] for r in x) / len(x)
                imp = sum(r["impossibile_iniziale"] for r in x) / len(x)
                rapp = [r["passi"] / r["ottimo"] for r in x if r["successo"]]
                rapp = f"{st.median(rapp):.2f}" if rapp else "-"
                riga += (f"\n      {modo:16} {t:13} successi {succ:6.1%}  impossibile {imp:6.1%}"
                         f"  passi/ottimo (mediana, riusciti) {rapp}")
        print(riga)
    fall = [r for r in out["3b"] if r["modo"] == "aperto" and not r["successo"] and r["tipo"] == "porta"
            and r["budget"] in (25, 50, 100)]
    if fall:
        print(f"\n  Fallimenti ad anello aperto sulle porte (budget 25-100): {len(fall)}, "
              f"di cui 'impossibile' a torto: {sum(r['impossibile_iniziale'] for r in fall) / len(fall):.1%}")


if __name__ == "__main__":
    main()
