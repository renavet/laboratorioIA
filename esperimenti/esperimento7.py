"""Esperimenti della Fase 7: la TV rumorosa.

  python -m esperimenti.esperimento7 [semi] [passi] [--esperimenti 7a,7b,7c] [--cervelli caso,det]
                                     [--da K] [--parte NOME] [--processi P] [--limite SECONDI]

7a: mondo con la TV (rumore forte), strategie casuale / errore / disaccordo.
7b: stesso mondo senza TV (controllo), stesse strategie.
7c: TV a rumore raro, strategie errore / disaccordo.
Cervelli: "caso" (simbolico con l'esito casuale) e "det" (simbolico deterministico della Fase 2).
Una corsa che supera --limite secondi si ferma e viene segnata come interrotta.
Salva risultati/esperimento7[_NOME].json.gz dopo ogni corsa e stampa il riassunto.
"""
from __future__ import annotations

import gzip
import json
import math
import multiprocessing
import os
import random
import statistics as st
import sys
import time

from mondo import AZIONI, DIREZIONI, TV, cella, genera_livello, step7

from cervelli.base import Transizione, situazione2
from cervelli.simbolico7 import CervelloSimbolico7
from curiosita7 import CuriositaErrore
from esplorazione import scegli_casuale
from misura2 import TIPI, accuratezza2, insieme_di_test2
from pianifica import CuriositaPianificata

PARAM2 = {"max_chiavi": 2, "max_porte": 2}
OGNI_LIVELLO, OGNI_MISURA = 50, 10
CONTROLLI = (100, 300, 1000, 3000)
ESPERIMENTI = {"7a": ("forte", ("casuale", "errore", "disaccordo")),
               "7b": (None, ("casuale", "errore", "disaccordo")),
               "7c": ("raro", ("errore", "disaccordo"))}
CERVELLI = ("caso", "det")

_INS = None
_LIMITE = 1200.0


def _vicino_tv(s) -> bool:
    x, y = s.agente
    return any((x + dx, y + dy) in s.tv for dx, dy in DIREZIONI.values())


def corsa(esperimento, cervello, strategia, seme, passi):
    t0 = time.time()
    rumore = ESPERIMENTI[esperimento][0]
    rng = random.Random(seme)
    rng_tv = random.Random(f"tv-{seme}")  # il caso della TV non tocca la sequenza dei livelli
    c = CervelloSimbolico7(seme, caso=(cervello == "caso"))
    agente = CuriositaErrore(c) if strategia == "errore" else c
    scegli = scegli_casuale if strategia == "casuale" else CuriositaPianificata()
    cache, controlli = {}, {}
    primo_100, primo_tipo = None, {t: None for t in TIPI}
    spinte = vicino = tv_giuste = 0
    casuale_dopo = None
    interrotta = False
    param = dict(PARAM2, tv=1 if rumore else 0)
    s = genera_livello(rng, **param)
    passo = 0
    for passo in range(passi + 1):
        if passo % OGNI_MISURA == 0:
            if c._scelto not in cache:
                cache[c._scelto] = accuratezza2(c, _INS)
            tot, per_tipo = cache[c._scelto]
            if primo_100 is None and tot == 1.0:
                primo_100 = passo
            for t, v in per_tipo.items():
                if primo_tipo[t] is None and v == 1.0:
                    primo_tipo[t] = passo
            if passo in CONTROLLI:
                controlli[str(passo)] = {"totale": tot, **per_tipo}
        if passo == passi:
            break
        if time.time() - t0 > _LIMITE:
            interrotta = True
            break
        if passo % OGNI_LIVELLO == 0:
            s = genera_livello(rng, **param)
        a = scegli(s, agente, rng)
        dopo = step7(s, a, rng_tv, rumore) if rumore else step7(s, a, rng_tv)
        sit = situazione2(s, a)
        vicino += _vicino_tv(s)
        if sit[0] == TV:
            spinte += 1
            tv_giuste += int(c.predict(s, a) == dopo)
        agente.update([Transizione(s, a, dopo)])
        if sit[0] == TV and casuale_dopo is None and c.casuale(sit):
            casuale_dopo = spinte
        s = dopo
    fatti = max(passo, 1)
    tot, per_tipo = cache.get(c._scelto) or accuratezza2(c, _INS)
    return {"esperimento": esperimento, "cervello": cervello, "strategia": strategia, "seme": seme,
            "passi_100": primo_100, "primo_tipo": primo_tipo, "controlli": controlli, "acc_finale": tot,
            "spinte_tv": spinte, "quota_spinte": spinte / fatti, "quota_vicino": vicino / fatti,
            "acc_tv": tv_giuste / spinte if spinte else None, "casuale_dopo": casuale_dopo,
            "cambi": c.cambi, "false_casuali": c.false_casuali(), "interrotta": interrotta,
            "passi_fatti": passo, "secondi": round(time.time() - t0, 1)}


def _init(ins, limite):
    global _INS, _LIMITE
    _INS, _LIMITE = ins, limite


def _esegui(lavoro):
    return corsa(*lavoro)


def _opzione(argv, nome, default):
    if nome in argv:
        i = argv.index(nome)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def _salva(out, parte):
    os.makedirs("risultati", exist_ok=True)
    nome = f"risultati/esperimento7_{parte}.json.gz" if parte else "risultati/esperimento7.json.gz"
    with gzip.open(nome + ".tmp", "wt") as f:
        json.dump(out, f)
    os.replace(nome + ".tmp", nome)


def main():
    argv = list(sys.argv[1:])
    esperimenti = _opzione(argv, "--esperimenti", "7a,7b,7c").split(",")
    cervelli = _opzione(argv, "--cervelli", "caso,det").split(",")
    da = int(_opzione(argv, "--da", "0"))
    parte = _opzione(argv, "--parte", None)
    processi = int(_opzione(argv, "--processi", str(os.cpu_count() or 1)))
    limite = float(_opzione(argv, "--limite", "1200"))
    arg = argv + ["10", "3000"][len(argv):]
    semi, passi = int(arg[0]), int(arg[1])
    ins = insieme_di_test2(0)[0]
    lavori = [(e, cv, strat, s, passi) for s in range(da, da + semi) for e in esperimenti
              for cv in cervelli for strat in ESPERIMENTI[e][1]]
    # le corse più lente (deterministico, curiosità a errore) partono per prime
    lavori.sort(key=lambda l: (l[1] != "det", l[2] != "errore"))
    out = {"corse": [], "passi": passi, "limite": limite}
    t0 = time.time()
    with multiprocessing.Pool(processi, initializer=_init, initargs=(ins, limite)) as pool:
        for k, r in enumerate(pool.imap_unordered(_esegui, lavori, chunksize=1)):
            out["corse"].append(r)
            print(f"[{k + 1}/{len(lavori)}, {(time.time() - t0) / 60:.1f} min] {r['esperimento']} {r['cervello']} "
                  f"{r['strategia']} seme {r['seme']}: 100% a {r['passi_100']}, spinte {r['quota_spinte']:.1%}, "
                  f"{r['secondi']:.0f} s" + (" INTERROTTA" if r["interrotta"] else ""), flush=True)
            _salva(out, parte)
    _salva(out, parte)
    stampa(out)


def riassunto(valori, cifre=0, pct=False):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    if pct:
        v = [100 * x for x in v]
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    u = "%" if pct else ""
    return (f"{st.mean(v):.{cifre}f}{u}±{ic:.{cifre}f} (med {st.median(v):.{cifre}f}{u})"
            + (f" [{mai} mai]" if mai else ""))


def stampa(out):
    corse = out["corse"]
    print(f"\nPassi {out['passi']}; limite per corsa {out['limite']:.0f} s")
    mediane = {}
    for e, (rumore, strategie) in ESPERIMENTI.items():
        for cv in CERVELLI:
            for strat in strategie:
                rs = [r for r in corse if (r["esperimento"], r["cervello"], r["strategia"]) == (e, cv, strat)]
                if not rs:
                    continue
                complete = [r for r in rs if not r["interrotta"]]
                p100 = [r["passi_100"] for r in complete]
                mediane[(e, cv, strat)] = (st.median([x if x is not None else math.inf for x in p100])
                                           if p100 else None)
                print(f"  {e} {cv:4} {strat:10} ({len(rs)} semi, {len(rs) - len(complete)} interrotte, "
                      f"{st.mean(r['secondi'] for r in rs):.0f} s per corsa):")
                print(f"      passi al 100% regole vere: {riassunto(p100)}; accuratezza finale "
                      f"{riassunto([r['acc_finale'] for r in complete], 3)}")
                for t in ("chiavi", "porte con chiave"):
                    print(f"      {t:17} 100% a: {riassunto([r['primo_tipo'][t] for r in complete])}")
                if rumore:
                    print(f"      passi a spingere la TV: {riassunto([r['quota_spinte'] for r in rs], 1, True)}; "
                          f"accanto alla TV: {riassunto([r['quota_vicino'] for r in rs], 1, True)}")
                    print(f"      accuratezza alle spinte: {riassunto([r['acc_tv'] for r in rs], 1, True)}; "
                          f"cambi d'ipotesi per spinta: "
                          f"{riassunto([r['cambi'] / r['spinte_tv'] if r['spinte_tv'] else None for r in rs], 2)}")
                    if cv == "caso":
                        print(f"      TV casuale dopo spinte: {riassunto([r['casuale_dopo'] for r in rs], 1)}; "
                              f"corse con false casualità: {sum(r['false_casuali'] > 0 for r in rs)}")
    print("\nRallentamento dovuto alla TV (mediana 7a / mediana 7b dei passi al 100%):")
    for cv in CERVELLI:
        for strat in ESPERIMENTI["7a"][1]:
            a, b = mediane.get(("7a", cv, strat)), mediane.get(("7b", cv, strat))
            if a is not None and b:
                print(f"  {cv:4} {strat:10} {a / b:.2f}x" if math.isfinite(a) and math.isfinite(b)
                      else f"  {cv:4} {strat:10} {a} / {b}")


if __name__ == "__main__":
    main()
