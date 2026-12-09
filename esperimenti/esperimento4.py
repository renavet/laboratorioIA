"""Esperimenti della Fase 4: il cervello ad albero di decisione.

  python3 -m esperimenti.esperimento4 [semi_4a] [semi_4b] [semi_4c]     (default 1000 1000 100)

4a: albero (feature giuste) con esplorazione casuale, curiosa a un passo, curiosa che pianifica (3000 passi).
4b: albero con feature giuste, ricche, povere, esplorazione casuale; in più accuratezza su griglie 12x12.
4c: albero (giuste, curiosa che pianifica) congelato dopo 25-400 passi sui compiti della Fase 3.
Salva risultati/esperimento4.json.gz e stampa il riassunto.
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

from cervelli.albero import CervelloAlbero
from cervelli.base import Transizione, situazione2
from compiti import TIPI_COMPITO, esegui, genera_compiti
from esplorazione import scegli_casuale, scegli_curiosa
from misura2 import TIPI, accuratezza2, insieme_di_test2, tipo
from pianifica import CuriositaPianificata

PARAM2 = {"max_chiavi": 2, "max_porte": 2}
PASSI, OGNI_LIVELLO, OGNI_MISURA = 3000, 50, 10
BUDGET = (25, 50, 100, 200, 400)
MODI = ("aperto", "ripianifica", "ottimista", "ottimista-ignoto")
STRATEGIE = ("casuale", "curiosa", "pianificata")
FEATURE = ("giuste", "ricche", "povere")

_INSIEME = _GRANDE = _COMPITI = None


def _sceglitore(nome):
    if nome == "casuale":
        return scegli_casuale
    if nome == "curiosa":
        return scegli_curiosa
    return CuriositaPianificata()


def corsa(strategia, feature, seme, grande=False):
    rng = random.Random(seme)
    c = CervelloAlbero(seme, feature)
    scegli = _sceglitore(strategia)
    cache = {}
    primo_100 = {t: None for t in TIPI}
    primo_tot = None
    prima_vista = {}
    porta_come_muro = None  # alla prima porta con chiave: il cervello prevedeva 'nulla'?
    s = genera_livello(rng, **PARAM2)
    for passo in range(PASSI + 1):
        if passo % OGNI_MISURA == 0:
            k = id(c.principale)
            if k not in cache:
                cache.clear()
                cache[k] = accuratezza2(c, _INSIEME)
            tot, per_tipo = cache[k]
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
        tp = tipo(situazione2(s, a))
        if tp not in prima_vista:
            prima_vista[tp] = passo
            if tp == "porte con chiave":
                porta_come_muro = c.predict(s, a) == s
        c.update([Transizione(s, a, dopo)])
        s = dopo
    r = {"strategia": strategia, "feature": feature, "seme": seme, "passi_100": primo_tot,
         "passi_100_tipo": primo_100, "prima_vista": prima_vista, "porta_come_muro": porta_come_muro,
         "acc_finale": accuratezza2(c, _INSIEME)[0], "foglie": c.foglie(), "feature_usate": sorted(c.feature_usate())}
    if grande:
        r["acc_12x12"] = accuratezza2(c, _GRANDE)[0]
    return r


def corsa_4c(seme):
    rng = random.Random(seme)
    c = CervelloAlbero(seme)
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


def _esegui(lavoro):
    if lavoro[0] == "4c":
        return "4c", corsa_4c(lavoro[1])
    return lavoro[0], [corsa(*lavoro[1:])]


def riassunto(valori):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return f"{st.mean(v):.0f}±{ic:.0f} (med {st.median(v):.0f})" + (f" [{mai} mai]" if mai else "")


def _init(insieme, grande, compiti):
    global _INSIEME, _GRANDE, _COMPITI
    _INSIEME, _GRANDE, _COMPITI = insieme, grande, compiti


def main():
    n4a, n4b, n4c = [int(x) for x in (sys.argv[1:] + ["1000", "1000", "100"][len(sys.argv) - 1:])][:3]
    insieme = insieme_di_test2(0)[0]
    grande = insieme_di_test2(0, larghezza=12, altezza=12)[0]
    with multiprocessing.Pool() as pool:
        compiti = pool.map(genera_compiti, range(min(10, max(n4c, 1))))
    lavori = [("4c", s) for s in range(n4c)]
    lavori += [("4a", strat, "giuste", s) for strat in STRATEGIE for s in range(n4a)]
    lavori += [("4b", "casuale", f, s, True) for f in FEATURE for s in range(n4b)]
    out = {"4a": [], "4b": [], "4c": []}
    with multiprocessing.Pool(initializer=_init, initargs=(insieme, grande, compiti)) as pool:
        for chiave, righe in pool.imap_unordered(_esegui, lavori, chunksize=1):
            out[chiave].extend(righe)
    os.makedirs("risultati", exist_ok=True)
    with gzip.open("risultati/esperimento4.json.gz", "wt") as f:
        json.dump(out, f)
    stampa(out, n4a, n4b, n4c)


def stampa(out, n4a, n4b, n4c):
    for chiave, gruppi, campo, n in (("4a", STRATEGIE, "strategia", n4a), ("4b", FEATURE, "feature", n4b)):
        if not n:
            continue
        print(f"{chiave} — {n} semi, passi per il 100% (media ± IC95%, mediana)")
        for g in gruppi:
            rs = [r for r in out[chiave] if r[campo] == g]
            pm = [r["porta_come_muro"] for r in rs if r["porta_come_muro"] is not None]
            riga = (f"  {g}: totale {riassunto([r['passi_100'] for r in rs])}; acc. finale media "
                    f"{st.mean(r['acc_finale'] for r in rs):.3f} (min {min(r['acc_finale'] for r in rs):.3f}); "
                    f"foglie med {st.median(r['foglie'] for r in rs)}; porta prevista muro {sum(pm) / max(len(pm), 1):.0%}")
            if chiave == "4b":
                g12 = [r["acc_12x12"] for r in rs]
                usa = sum(bool(set(r["feature_usate"]) - {"davanti", "dietro", "tasca"}) for r in rs)
                riga += (f"\n      12x12: acc. media {st.mean(g12):.3f}, corse con errori {sum(a < 1 for a in g12) / len(g12):.1%}; "
                         f"corse che usano feature inutili {usa / len(rs):.1%}")
            print(riga)
            for t in TIPI:
                print(f"      {t:20} 100%: {riassunto([r['passi_100_tipo'][t] for r in rs]):30} "
                      f"prima volta: {riassunto([r['prima_vista'].get(t) for r in rs])}")
    if n4c:
        print(f"\n4c — {n4c} semi, quota di successi (e 'impossibile' dichiarato all'inizio)")
        for budget in BUDGET:
            rs = [r for r in out["4c"] if r["budget"] == budget]
            riga = f"  budget {budget:4} (accuratezza media {st.mean(r['accuratezza'] for r in rs):.3f}):"
            for modo in MODI:
                for t in TIPI_COMPITO:
                    x = [r for r in rs if r["modo"] == modo and r["tipo"] == t]
                    succ = sum(r["successo"] for r in x) / len(x)
                    imp = sum(r["impossibile_iniziale"] for r in x) / len(x)
                    rapp = [r["passi"] / r["ottimo"] for r in x if r["successo"]]
                    rapp = f"{st.median(rapp):.2f}" if rapp else "-"
                    riga += (f"\n      {modo:16} {t:13} successi {succ:6.1%}  impossibile {imp:6.1%}"
                             f"  passi/ottimo {rapp}")
            print(riga)


if __name__ == "__main__":
    main()
