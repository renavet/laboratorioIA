"""Esperimenti della Fase 2.

  python3 -m esperimenti.esperimento2 [semi]      (default 1000)

2a scoperta: casuale contro curiosa nel mondo con chiavi e porte, 3000 passi, livello nuovo ogni 50.
2b generalizzazione: il cervello finale (curiosa) valutato su griglie 12x12, 16x16 e 8x8 con il doppio degli oggetti.
2c controllo: nel mondo della Fase 1, curiosità su tutte le ipotesi (cervello 1) contro comitato (cervello 2).
Salva risultati/esperimento2.json.gz e stampa il riassunto (media ± IC95%, mediana).
"""
from __future__ import annotations

import gzip
import multiprocessing
import json
import math
import os
import random
import statistics as st
import sys

from mondo import genera_livello, step

from cervelli.base import Transizione, esito, situazione, situazione2
from cervelli.simbolico import CervelloSimbolico
from cervelli.simbolico2 import FASE1, CervelloSimbolico2
from esplorazione import STRATEGIE
from misura import accuratezza, insieme_di_test
from misura2 import TIPI, accuratezza2, insieme_di_test2, tipo

PARAM2 = {"max_chiavi": 2, "max_porte": 2}
PASSI_2A, PASSI_2C, OGNI_LIVELLO, OGNI_MISURA = 3000, 2000, 50, 10


def _misuratore(fn, cervello, insieme, chiave):
    """L'accuratezza cambia solo quando cambia l'ipotesi scelta: si ricorda per ipotesi."""
    cache = {}

    def misura():
        k = chiave()
        if k not in cache:
            cache[k] = fn(cervello, insieme)
        return cache[k]
    return misura


def corsa_2a(strategia, seme, insieme):
    rng = random.Random(seme)
    c = CervelloSimbolico2(seme)
    misura = _misuratore(accuratezza2, c, insieme, lambda: c._scelto)
    scegli = STRATEGIE[strategia]
    primo_100 = {t: None for t in TIPI}
    primo_100_tot = certezza = None
    prima_vista, previsione_prima = {}, {}
    s = genera_livello(rng, **PARAM2)
    for passo in range(PASSI_2A + 1):
        if certezza is None and len(c.comitato) == 1:
            certezza = passo
        if passo % OGNI_MISURA == 0:
            tot, per_tipo = misura()
            if primo_100_tot is None and tot == 1.0:
                primo_100_tot = passo
            for t, v in per_tipo.items():
                if primo_100[t] is None and v == 1.0:
                    primo_100[t] = passo
        if passo == PASSI_2A:
            break
        if passo % OGNI_LIVELLO == 0:
            s = genera_livello(rng, **PARAM2)
        a = scegli(s, c, rng)
        dopo = step(s, a)
        tr = Transizione(s, a, dopo)
        sit = situazione2(s, a)
        ti = tipo(sit)
        if ti not in prima_vista:
            prima_vista[ti] = passo
            previsione_prima[ti] = c.predici_esito(sit)
        c.update([tr])
        s = dopo
    return {"strategia": strategia, "seme": seme, "passi_100": primo_100_tot, "certezza": certezza,
            "passi_100_tipo": primo_100, "prima_vista": prima_vista, "previsione_prima": previsione_prima,
            "cervello": c}


def corsa_2c(cervello_nome, seme, densita, insieme):
    rng = random.Random(seme)
    if cervello_nome == "tutte le ipotesi":
        c = CervelloSimbolico(seme)
        misura = _misuratore(accuratezza, c, insieme, lambda: c.ipotesi_scelta())
        certo = lambda: len(c.spazio) == 1
    else:
        c = CervelloSimbolico2(seme, FASE1)
        misura = _misuratore(accuratezza, c, insieme, lambda: c._scelto)
        certo = lambda: len(c.comitato) == 1
    primo_100 = certezza = None
    s = genera_livello(rng, densita_blocchi=densita)
    for passo in range(PASSI_2C + 1):
        if certezza is None and certo():
            certezza = passo
        if passo % OGNI_MISURA == 0 and primo_100 is None and misura()[0] == 1.0:
            primo_100 = passo
        if passo == PASSI_2C or (primo_100 is not None and certezza is not None):
            break
        if passo % OGNI_LIVELLO == 0:
            s = genera_livello(rng, densita_blocchi=densita)
        a = STRATEGIE["curiosa"](s, c, rng)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        s = dopo
    return {"cervello": cervello_nome, "seme": seme, "densita": densita, "passi_100": primo_100, "certezza": certezza}


_INSIEME = _TEST_2B = _INS1 = None  # impostati in main, ereditati dai processi figli (fork)


def _esegui(compito):
    tipo_es, arg, seme = compito
    if tipo_es == "2a":
        r = corsa_2a(arg, seme, _INSIEME)
        c = r.pop("cervello")
        extra = None
        if arg == "curiosa" and seme < 100:
            extra = {"seme": seme, "accuratezza_8x8_finale": accuratezza2(c, _INSIEME)[0],
                     **{k: accuratezza2(c, v)[0] for k, v in _TEST_2B.items()}}
        return "2a", r, extra
    nome_d, d, cerv = arg
    r = corsa_2c(cerv, seme, d, _INS1[d])
    r["densita_nome"] = nome_d
    return "2c", r, None


def riassunto(valori):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    m = st.mean(v)
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return f"{m:.0f}±{ic:.0f} (med {st.median(v):.0f})" + (f" [{mai} mai]" if mai else "")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    semi = range(n)
    insieme, mancanti = insieme_di_test2(0)
    out = {"mancanti": [list(map(str, m)) for m in mancanti], "2a": [], "2b": [], "2c": []}

    # 2a e 2b
    test_2b = {
        "8x8": insieme,
        "12x12": insieme_di_test2(1, larghezza=12, altezza=12)[0],
        "16x16": insieme_di_test2(2, larghezza=16, altezza=16)[0],
        "8x8 doppio": insieme_di_test2(3, densita_muri=0.2, densita_blocchi=0.3, max_chiavi=4, max_porte=4)[0],
    }
    global _TEST_2B, _INSIEME, _INS1
    _INSIEME, _TEST_2B = insieme, test_2b
    _INS1 = {d: insieme_di_test(seme=0, densita_blocchi=d) for d in (0.15, 0.05)}
    compiti = [("2a", strategia, seme) for strategia in STRATEGIE for seme in semi]
    compiti += [("2c", (nome_d, d, cerv), seme) for nome_d, d in (("normale", 0.15), ("bassa", 0.05))
                for cerv in ("tutte le ipotesi", "comitato") for seme in semi]
    with multiprocessing.Pool() as pool:  # un processo per core; i risultati non dipendono dall'ordine
        for tipo_es, r, extra_2b in pool.imap(_esegui, compiti, chunksize=4):
            out[tipo_es].append(r)
            if extra_2b:
                out["2b"].append(extra_2b)

    os.makedirs("risultati", exist_ok=True)
    with gzip.open("risultati/esperimento2.json.gz", "wt") as f:
        json.dump(out, f)

    print(f"Semi: {n}. Situazioni mai raccolte nell'insieme di test: {len(mancanti)}")
    print("\n2a — passi per il 100% (media ± IC95%, mediana)")
    for strategia in STRATEGIE:
        rs = [r for r in out["2a"] if r["strategia"] == strategia]
        print(f"  {strategia}: totale {riassunto([r['passi_100'] for r in rs])}; certezza {riassunto([r['certezza'] for r in rs])}")
        for t in TIPI:
            print(f"      {t:20} 100%: {riassunto([r['passi_100_tipo'][t] for r in rs]):28} prima volta: {riassunto([r['prima_vista'].get(t) for r in rs])}")
        for t, e_vera in (("porte con chiave", "apre"), ("chiavi", "raccoglie")):
            prev = [r["previsione_prima"].get(t) for r in rs if t in r["previsione_prima"]]
            dist = {e: prev.count(e) for e in set(prev)}
            print(f"      previsione prima di vedere '{t}' (vero: {e_vera}): {dist}")
    print(f"\n2b — accuratezza finale del cervello curioso, solo le corse al 100% su 8x8 "
          f"({sum(r['accuratezza_8x8_finale'] == 1.0 for r in out['2b'])} su {len(out['2b'])})")
    for k in test_2b:
        ok = [r for r in out["2b"] if r["accuratezza_8x8_finale"] == 1.0]
        v = [r[k] for r in ok] or [0.0]
        print(f"  {k:11} media {st.mean(v):.4f}, minima {min(v):.4f}, corse al 100%: {sum(x == 1.0 for x in v)}/{len(v)}")
    print("\n2c — mondo della Fase 1, curiosa: tutte le ipotesi contro comitato")
    for nome_d in ("normale", "bassa"):
        for cerv in ("tutte le ipotesi", "comitato"):
            rs = [r for r in out["2c"] if r["densita_nome"] == nome_d and r["cervello"] == cerv]
            print(f"  {nome_d:8} {cerv:17} 100%: {riassunto([r['passi_100'] for r in rs]):24} certezza*: {riassunto([r['certezza'] for r in rs])}")


# * certezza: per "tutte le ipotesi" resta una sola ipotesi compatibile; per il comitato le ipotesi più
#   corte (fino a minima + 2) sono tutte d'accordo. Non sono la stessa cosa: la seconda arriva prima.


if __name__ == "__main__":
    main()
