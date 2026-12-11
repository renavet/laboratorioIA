"""Esperimenti della Fase 6: un modello linguistico scrive le regole del mondo come codice.

  python -m esperimenti.esperimento6 [semi] [passi] [--semi-6c N] [--esperimenti 6a,6b]
                                     [--da K] [--parte NOME] [--processi P] [--max-chiamate M]

6a: cervello LLM (nomi veri) con esplorazione casuale e curiosa che pianifica.
6b: cervello LLM con simboli anonimi, esplorazione casuale.
6c: per i semi < semi_6c, i programmi della corsa 6a casuale congelati dopo 100 e 400 passi
    (il modello non viene più chiamato) sui compiti della Fase 3; in più accuratezza sul 12x12 a fine corsa.
Il modello linguistico è Gemini (variabili GEMINI_API_KEY, GEMINI_MODEL, GEMINI_INTERVALLO).
Salva risultati/esperimento6[_NOME].json.gz e stampa il riassunto. Le parti si uniscono con
  python -m esperimenti.unisci6 risultati/esperimento6_*.json.gz
"""
from __future__ import annotations

import copy
import glob
import gzip
import json
import math
import multiprocessing
import os
import random
import statistics as st
import sys
import time

from mondo import genera_livello, step

from cervelli.base import Transizione, situazione2
from cervelli.llm import CervelloLLM
from compiti import TIPI_COMPITO, esegui, genera_compiti
from esplorazione import scegli_casuale
from misura2 import TIPI, accuratezza2, insieme_di_test2, tipo
from modelli_linguistici import QuotaEsaurita, crea
from pianifica import CuriositaPianificata

PARAM2 = {"max_chiavi": 2, "max_porte": 2}
OGNI_LIVELLO, OGNI_MISURA = 50, 10
CONTROLLI = (100, 300, 1000, 3000)
BUDGET_6C = (100, 400)
MODI_6C = ("ripianifica", "ottimista")
COMBINAZIONI = {"6a": [("casuale", False), ("pianificata", False)], "6b": [("casuale", True)]}

_INS = _INS12 = _COMPITI = None
_MAX_CHIAMATE = 60


def _acc(c, insieme):
    c.precalcola([t.prima for t in insieme])
    return accuratezza2(c, insieme)


def corsa(esperimento, strategia, anonimi, seme, passi, n_6c):
    t0 = time.time()
    rng = random.Random(seme)
    c = CervelloLLM(seme, crea("gemini"), anonimi=anonimi, max_chiamate=_MAX_CHIAMATE)
    print(f"inizio {esperimento} {strategia}{' anonimi' if anonimi else ''} seme {seme}", file=sys.stderr, flush=True)
    scegli = scegli_casuale if strategia == "casuale" else CuriositaPianificata()
    fai_6c = esperimento == "6a" and strategia == "casuale" and seme < n_6c
    controlli, istantanee = {}, {}
    primo_100, primo_tipo = None, {t: None for t in TIPI}
    porte_con_chiave_viste, porte_viste_al_100 = 0, None
    prima_vista = {}
    ultima = None
    errore = None
    s = genera_livello(rng, **PARAM2)
    try:
        for passo in range(passi + 1):
            if fai_6c and passo in BUDGET_6C:
                cop = copy.deepcopy(c)
                cop.modello = None  # congelato: nei compiti non si chiama più il modello
                istantanee[passo] = cop
            if passo % OGNI_MISURA == 0:
                if ultima is None or ultima[0] != c.versione:
                    ultima = (c.versione, _acc(c, _INS))
                tot, per_tipo = ultima[1]
                if primo_100 is None and tot == 1.0:
                    primo_100 = passo
                for t, v in per_tipo.items():
                    if primo_tipo[t] is None and v == 1.0:
                        primo_tipo[t] = passo
                        if t == "porte con chiave":
                            porte_viste_al_100 = porte_con_chiave_viste
                if passo in CONTROLLI or passo == passi:
                    controlli[str(passo)] = {"totale": tot, **per_tipo}
            if passo == passi:
                break
            if passo % OGNI_LIVELLO == 0:
                s = genera_livello(rng, **PARAM2)
            a = scegli(s, c, rng)
            dopo = step(s, a)
            tp = tipo(situazione2(s, a))
            prima_vista.setdefault(tp, passo)
            if tp == "porte con chiave":
                porte_con_chiave_viste += 1
            c.update([Transizione(s, a, dopo)])
            s = dopo
    except QuotaEsaurita as e:  # la corsa non vale: si butta e si ferma tutto
        c.chiudi()
        return {"quota": str(e)[:300], "esperimento": esperimento}, []
    except RuntimeError as e:  # il modello non risponde più
        errore = str(e)[:500]
    r = {"esperimento": esperimento, "strategia": strategia, "anonimi": anonimi, "seme": seme,
         "controlli": controlli, "passi_100": primo_100, "primo_tipo": primo_tipo, "prima_vista": prima_vista,
         "porte_con_chiave_viste_al_100": porte_viste_al_100, "acc_finale": _acc(c, _INS)[0],
         "acc_12x12": _acc(c, _INS12)[0], "modello": c.modello.conti() if c.modello else {},
         "stesure": c.stesure, "scartate": c.scartate, "eventi": c.eventi, "codici": c.codici(),
         "errore": errore, "secondi": round(time.time() - t0, 1)}
    righe_6c = []
    for budget, cerv in istantanee.items():
        acc = _acc(cerv, _INS)[0]
        for modo in MODI_6C:
            for k, compito in enumerate(_COMPITI[seme % len(_COMPITI)]):
                e = esegui(compito, cerv, modo, random.Random(f"{seme}-{k}"))
                righe_6c.append({"seme": seme, "budget": budget, "accuratezza": acc, "modo": modo,
                                 "tipo": compito["tipo"], "ottimo": compito["ottimo"], **e})
        cerv.chiudi()
    c.chiudi()
    return r, righe_6c


def _esegui(lavoro):
    return corsa(*lavoro)


def _init(ins, ins12, compiti, max_chiamate):
    global _INS, _INS12, _COMPITI, _MAX_CHIAMATE
    _INS, _INS12, _COMPITI, _MAX_CHIAMATE = ins, ins12, compiti, max_chiamate


def _opzione(argv, nome, default):
    if nome in argv:
        i = argv.index(nome)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def main():
    argv = list(sys.argv[1:])
    n_6c = int(_opzione(argv, "--semi-6c", "0"))
    esperimenti = _opzione(argv, "--esperimenti", "6a,6b").split(",")
    da = int(_opzione(argv, "--da", "0"))
    parte = _opzione(argv, "--parte", None)
    salta_da = _opzione(argv, "--salta-da", None)
    processi = int(_opzione(argv, "--processi", "2"))
    max_chiamate = int(_opzione(argv, "--max-chiamate", "60"))
    arg = argv + ["5", "3000"][len(argv):]
    semi, passi = int(arg[0]), int(arg[1])
    ins = insieme_di_test2(0)[0]
    ins12 = insieme_di_test2(0, larghezza=12, altezza=12)[0]
    compiti = [genera_compiti(s) for s in range(min(10, max(n_6c, 1)))] if n_6c else []
    lavori = [(e, strat, anon, s, passi, n_6c) for s in range(da, da + semi)
              for e in esperimenti for strat, anon in COMBINAZIONI[e]]
    if salta_da:  # si riprende un esperimento a puntate: le corse già salvate in quella cartella si saltano
        fatte = set()
        for nome in sorted(glob.glob(os.path.join(salta_da, "esperimento6_*.json.gz"))):
            with gzip.open(nome, "rt") as f:
                vecchio = json.load(f)
            for e in ("6a", "6b"):
                fatte |= {(e, r["strategia"], r["anonimi"], r["seme"]) for r in vecchio[e] if not r["errore"]}
        lavori = [l for l in lavori if l[:4] not in fatte]
        print(f"{len(fatte)} corse già fatte, {len(lavori)} da fare", flush=True)
        if not lavori:
            return
    out = {"6a": [], "6b": [], "6c": [], "passi": passi, "modello": os.environ.get("GEMINI_MODEL", "")}
    t0 = time.time()
    with multiprocessing.Pool(processi, initializer=_init, initargs=(ins, ins12, compiti, max_chiamate)) as pool:
        for k, (r, righe) in enumerate(pool.imap_unordered(_esegui, lavori, chunksize=1)):
            if "quota" in r:
                print(f"QUOTA GIORNALIERA ESAURITA dopo {k} corse: mi fermo e salvo quelle finite. {r['quota']}", flush=True)
                pool.terminate()
                break
            out[r["esperimento"]].append(r)
            out["6c"].extend(righe)
            print(f"[{k + 1}/{len(lavori)} corse, {(time.time() - t0) / 60:.1f} min] {r['esperimento']} "
                  f"{r['strategia']}{' anonimi' if r['anonimi'] else ''} seme {r['seme']}: 100% a {r['passi_100']}, "
                  f"acc {r['acc_finale']:.3f}, chiamate {r['modello'].get('chiamate')}"
                  + (f", ERRORE {r['errore'][:120]}" if r["errore"] else ""), flush=True)
            _salva(out, parte)  # dopo ogni corsa: se la macchina viene fermata, il lavoro fatto resta
    _salva(out, parte)
    stampa(out)


def _salva(out, parte):
    os.makedirs("risultati", exist_ok=True)
    nome = f"risultati/esperimento6_{parte}.json.gz" if parte else "risultati/esperimento6.json.gz"
    with gzip.open(nome + ".tmp", "wt") as f:
        json.dump(out, f)
    os.replace(nome + ".tmp", nome)


def riassunto(valori, cifre=0):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return f"{st.mean(v):.{cifre}f}±{ic:.{cifre}f} (med {st.median(v):.{cifre}f})" + (f" [{mai} mai]" if mai else "")


def stampa(out):
    print(f"\nModello: {out.get('modello')}; passi {out['passi']}")
    for e in ("6a", "6b"):
        for strat, anon in COMBINAZIONI[e]:
            rs = [r for r in out[e] if r["strategia"] == strat and r["anonimi"] == anon]
            if not rs:
                continue
            ch = [r["modello"].get("chiamate", 0) for r in rs]
            stes = sum(r["stesure"] for r in rs)
            print(f"  {e} {strat}{' anonimi' if anon else ''} ({len(rs)} semi; {sum(bool(r['errore']) for r in rs)} con errori):")
            print(f"      passi al 100%: {riassunto([r['passi_100'] for r in rs])}")
            for k in CONTROLLI:
                accs = [r["controlli"][str(k)]["totale"] for r in rs if str(k) in r["controlli"]]
                if accs:
                    print(f"      accuratezza a {k:5} passi: {riassunto(accs, 3)}")
            print(f"      accuratezza finale {riassunto([r['acc_finale'] for r in rs], 3)}; 12x12 {riassunto([r['acc_12x12'] for r in rs], 3)}")
            print(f"      chiamate al modello: {riassunto(ch)}; token medi {st.mean(r['modello'].get('token_ingresso', 0) + r['modello'].get('token_uscita', 0) for r in rs):.0f}; "
                  f"stesure scartate {sum(r['scartate'] for r in rs)}/{stes} ({sum(r['scartate'] for r in rs) / max(stes, 1):.0%}); "
                  f"minuti per corsa {st.mean(r['secondi'] for r in rs) / 60:.1f}")
            print(f"      porte con chiave viste prima di impararle: {riassunto([r['porte_con_chiave_viste_al_100'] for r in rs])}")
            for t in TIPI:
                print(f"      {t:20} 100% a: {riassunto([r['primo_tipo'][t] for r in rs])}")
    if out["6c"]:
        print(f"\n6c — programmi congelati, {len({r['seme'] for r in out['6c']})} semi: successi")
        for budget in BUDGET_6C:
            rs = [r for r in out["6c"] if r["budget"] == budget]
            if not rs:
                continue
            print(f"  budget {budget} (accuratezza media {st.mean(r['accuratezza'] for r in rs):.3f}):")
            for modo in MODI_6C:
                for t in TIPI_COMPITO:
                    x = [r for r in rs if r["modo"] == modo and r["tipo"] == t]
                    if x:
                        print(f"      {modo:12} {t:13} successi {sum(r['successo'] for r in x) / len(x):6.1%}  "
                              f"impossibile {sum(r['impossibile_iniziale'] for r in x) / len(x):6.1%}")


if __name__ == "__main__":
    main()
