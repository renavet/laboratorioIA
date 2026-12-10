"""Esperimenti della Fase 5: il cervello a reti neurali (insieme di 5 reti).

  python3 -m esperimenti.esperimento5 [semi_5a] [semi_5b] [semi_5c] [passi] [--da K] [--parte NOME] [--strategie casuale,curiosa,...]
  (default 100 100 100 3000)

Per dividere il lavoro tra più macchine: --da K fa usare i semi K, K+1, ... (semi_5a e semi_5b sono
quanti semi, semi_5c resta il numero TOTALE di semi con il 5c: lo fanno i semi < semi_5c).
--parte NOME salva in risultati/esperimento5_NOME.json.gz; le parti si uniscono con
  python3 -m esperimenti.unisci5 risultati/esperimento5_*.json.gz

5a: MLP e CNN (finestra 7x7) con esplorazione casuale, curiosa a un passo, curiosa che pianifica.
    Le corse casuali misurano anche le griglie 12x12 (servono al 5b).
5b: in più l'MLP sulla griglia intera 8x8, esplorazione casuale (sul 12x12 non si può applicare).
5c: la CNN della corsa 5a "pianificata", congelata dopo 100, 400 e 3000 passi, sui compiti della
    Fase 3, ripianificando e con l'ottimista sull'ensemble. Solo per i primi semi_5c semi.
Accuratezza misurata ogni 10 passi (dopo ogni addestramento) sull'insieme di test della Fase 2.
Salva risultati/esperimento5.json.gz e stampa il riassunto.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import multiprocessing
import os

# Un processo per seme: la libreria di algebra lineare deve usare un solo thread, altrimenti i
# processi si contendono i core e tutto rallenta di molte volte.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import random
import statistics as st
import sys
import time

from mondo import genera_livello, step

from cervelli.base import Transizione, situazione2
from cervelli.reti import CervelloReti, InsiemePreparato, accuratezza_rapida
from compiti import TIPI_COMPITO, esegui, genera_compiti
from esplorazione import scegli_casuale, scegli_curiosa
from misura2 import TIPI, insieme_di_test2, tipo
from pianifica import CuriositaPianificata

PARAM2 = {"max_chiavi": 2, "max_porte": 2}
OGNI_LIVELLO, OGNI_MISURA = 50, 10
CONTROLLI = (100, 300, 1000, 3000, 10000, 30000)
SOGLIE = (0.95, 0.99, 1.0)
BUDGET_5C = (100, 400, 3000)
MODI_5C = ("ripianifica", "ottimista")
STRATEGIE = ("casuale", "curiosa", "pianificata")

_PREP = _PREP_G = _PREP_12 = _COMPITI = None


def _sceglitore(nome):
    if nome == "casuale":
        return scegli_casuale
    if nome == "curiosa":
        return scegli_curiosa
    return CuriositaPianificata()


def corsa(arch, strategia, seme, passi, grande=False, n_5c=0):
    t0 = time.time()
    rng = random.Random(seme)
    c = CervelloReti(seme, arch)
    prep = _PREP_G if arch == "griglia" else _PREP
    scegli = _sceglitore(strategia)
    controlli = {}
    primo = {str(s): None for s in SOGLIE}
    primo_tipo = {t: None for t in TIPI}
    prima_vista, porta_come_muro = {}, None
    istantanee = {}
    fai_5c = arch == "cnn" and strategia == "pianificata" and seme < n_5c
    ultima = None
    s = genera_livello(rng, **PARAM2)
    for passo in range(passi + 1):
        if fai_5c and passo in BUDGET_5C:
            istantanee[passo] = copy.deepcopy(c)
        if passo % OGNI_MISURA == 0:
            if ultima is None or ultima[0] != c.addestramenti:
                ultima = (c.addestramenti, accuratezza_rapida(c, prep))
            tot, per_tipo = ultima[1]
            for soglia in SOGLIE:
                if primo[str(soglia)] is None and tot >= soglia:
                    primo[str(soglia)] = passo
            for t, v in per_tipo.items():
                if primo_tipo[t] is None and v == 1.0:
                    primo_tipo[t] = passo
            if passo in CONTROLLI or passo == passi:
                controlli[str(passo)] = {"totale": tot, **per_tipo}
        if passo == passi:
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
    r = {"arch": arch, "strategia": strategia, "seme": seme, "controlli": controlli, "primo": primo,
         "primo_tipo": primo_tipo, "prima_vista": prima_vista, "porta_come_muro": porta_come_muro,
         "acc_finale": controlli[str(passi)]["totale"], "secondi": round(time.time() - t0, 1)}
    if grande and arch != "griglia":
        r["acc_12x12"] = accuratezza_rapida(c, _PREP_12)[0]
    righe_5c = []
    if fai_5c:
        compiti = _COMPITI[seme % len(_COMPITI)]
        for budget, cerv in istantanee.items():
            acc = accuratezza_rapida(cerv, _PREP)[0]
            for modo in MODI_5C:
                for k, compito in enumerate(compiti):
                    e = esegui(compito, cerv, modo, random.Random(f"{seme}-{k}"))
                    righe_5c.append({"seme": seme, "budget": budget, "accuratezza": acc, "modo": modo,
                                     "tipo": compito["tipo"], "ottimo": compito["ottimo"], **e})
        r["secondi_5c"] = round(time.time() - t0 - r["secondi"], 1)
    return r, righe_5c


def _esegui(lavoro):
    return lavoro[0], corsa(*lavoro[1:])


def _init(prep, prep_g, prep_12, compiti):
    global _PREP, _PREP_G, _PREP_12, _COMPITI
    _PREP, _PREP_G, _PREP_12, _COMPITI = prep, prep_g, prep_12, compiti


def riassunto(valori, cifre=0):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return f"{st.mean(v):.{cifre}f}±{ic:.{cifre}f} (med {st.median(v):.{cifre}f})" + (f" [{mai} mai]" if mai else "")


def main():
    argv, da, parte = list(sys.argv[1:]), 0, None
    if "--da" in argv:
        i = argv.index("--da")
        da = int(argv[i + 1])
        del argv[i:i + 2]
    strategie = STRATEGIE
    if "--strategie" in argv:
        i = argv.index("--strategie")
        strategie = tuple(argv[i + 1].split(","))
        del argv[i:i + 2]
    if "--parte" in argv:
        i = argv.index("--parte")
        parte = argv[i + 1]
        del argv[i:i + 2]
    arg = argv + ["100", "100", "100", "3000"][len(argv):]
    n5a, n5b, n5c, passi = [int(x) for x in arg[:4]]
    insieme = insieme_di_test2(0)[0]
    prep, prep_g = InsiemePreparato(insieme), InsiemePreparato(insieme, griglia_intera=True)
    prep_12 = InsiemePreparato(insieme_di_test2(0, larghezza=12, altezza=12)[0])
    with multiprocessing.Pool() as pool:
        compiti = pool.map(genera_compiti, range(min(10, max(n5c, 1))))
    # i lavori più lunghi (CNN) per primi, così i processi finiscono insieme
    lavori = [("5a", "cnn", strat, s, passi, strat == "casuale", n5c) for strat in strategie[::-1]
              for s in range(da, da + n5a)]
    lavori += [("5a", "mlp", strat, s, passi, strat == "casuale", 0) for strat in strategie for s in range(da, da + n5a)]
    lavori += [("5b", "griglia", "casuale", s, passi, True, 0) for s in range(da, da + n5b)]
    out = {"5a": [], "5b": [], "5c": [], "passi": passi}
    t0 = time.time()
    fatti = 0
    with multiprocessing.Pool(initializer=_init, initargs=(prep, prep_g, prep_12, compiti)) as pool:
        for chiave, (r, righe_5c) in pool.imap_unordered(_esegui, lavori, chunksize=1):
            out[chiave].append(r)
            out["5c"].extend(righe_5c)
            fatti += 1
            if fatti % 10 == 0 or fatti == len(lavori):
                print(f"[{fatti}/{len(lavori)} corse, {(time.time() - t0) / 60:.1f} min]", flush=True)
    os.makedirs("risultati", exist_ok=True)
    nome = f"risultati/esperimento5_{parte}.json.gz" if parte else "risultati/esperimento5.json.gz"
    with gzip.open(nome, "wt") as f:
        json.dump(out, f)
    stampa(out)


def stampa(out):
    passi = out["passi"]
    corse = out["5a"] + out["5b"]
    print(f"\n5a/5b — passi per arrivare a 95%, 99%, 100% (media ± IC95%, mediana; [n mai] = non arrivate in {passi})")
    gruppi = [("cnn", s) for s in STRATEGIE] + [("mlp", s) for s in STRATEGIE] + [("griglia", "casuale")]
    for arch, strat in gruppi:
        rs = [r for r in corse if r["arch"] == arch and r["strategia"] == strat]
        if not rs:
            continue
        pm = [r["porta_come_muro"] for r in rs if r["porta_come_muro"] is not None]
        print(f"  {arch} {strat} ({len(rs)} semi, {st.mean(r['secondi'] for r in rs):.0f} s/corsa):")
        for soglia in SOGLIE:
            print(f"      {soglia:.0%}: {riassunto([r['primo'][str(soglia)] for r in rs])}")
        for k in sorted({int(x) for r in rs for x in r["controlli"]}):
            accs = [r["controlli"][str(k)]["totale"] for r in rs if str(k) in r["controlli"]]
            print(f"      accuratezza a {k:5} passi: {riassunto(accs, 3)}")
        if "acc_12x12" in rs[0]:
            g12 = [r["acc_12x12"] for r in rs]
            print(f"      12x12 a fine corsa: {riassunto(g12, 3)}")
        print(f"      porta con chiave prevista come muro alla prima occasione: {sum(pm) / max(len(pm), 1):.0%}")
        for t in TIPI:
            per_c = "  ".join(f"{k}:{st.mean(r['controlli'][str(k)].get(t, 0) for r in rs if str(k) in r['controlli']):.2f}"
                              for k in (300, passi) if any(str(k) in r["controlli"] for r in rs))
            print(f"      {t:20} acc. media {per_c}   100% a: {riassunto([r['primo_tipo'][t] for r in rs])}")
    if out["5c"]:
        semi = len({r["seme"] for r in out["5c"]})
        print(f"\n5c — CNN congelata, {semi} semi: quota di successi (e 'impossibile' dichiarato all'inizio)")
        for budget in BUDGET_5C:
            rs = [r for r in out["5c"] if r["budget"] == budget]
            if not rs:
                continue
            print(f"  budget {budget:5} (accuratezza media {st.mean(r['accuratezza'] for r in rs):.3f}):")
            for modo in MODI_5C:
                for t in TIPI_COMPITO:
                    x = [r for r in rs if r["modo"] == modo and r["tipo"] == t]
                    succ = sum(r["successo"] for r in x) / len(x)
                    imp = sum(r["impossibile_iniziale"] for r in x) / len(x)
                    rapp = [r["passi"] / r["ottimo"] for r in x if r["successo"]]
                    rapp = f"{st.median(rapp):.2f}" if rapp else "-"
                    print(f"      {modo:12} {t:13} successi {succ:6.1%}  impossibile {imp:6.1%}  passi/ottimo {rapp}")


if __name__ == "__main__":
    main()
