"""Esperimenti della Fase 8: l'evoluzione delle primitive.

  python -m esperimenti.esperimento8 [repliche] [--da K] [--esaustive N] [--parte NOME] [--processi P]
                                    [--generazioni G] [--popolazione N]

Ogni replica r usa due esplorazioni sue (semi 2r e 2r+1) nei quattro mondi di allenamento e fa:
- 8a: evoluzione con specie, evoluzione senza specie, ricerca casuale (960 insiemi), aggiunta golosa;
  si registra la migliore idoneità dopo ogni valutazione nuova. Le repliche con r < da + esaustive
  valutano anche tutti gli insiemi fino a 3 primitive (divisi in 4 pezzi).
- 8b: il migliore insieme di ogni metodo si rivaluta con esplorazioni nuove (semi 10000-10004) e un
  insieme di test nuovo, mondo per mondo, nei 7 mondi (anche i tre di prova); lo stesso per gli insiemi
  di riferimento (nessuna, nostre tre, ideale, ideale + direzione, tutte).
- 8c: dal riassunto: quante volte compare ogni primitiva nei vincenti e quanto sono grandi.
Salva risultati/esperimento8[_NOME].json.gz dopo ogni compito e stampa il riassunto.
"""
from __future__ import annotations

import gzip
import json
import math
import multiprocessing
import os
import statistics as st
import sys
import time
from itertools import combinations

from evoluzione8 import Contatore, Valutatore, aggiunta_golosa, evolvi, ricerca_casuale
from mondi8 import ALLENAMENTO, MONDI, PROVA
from primitive8 import DIREZIONE, IDEALE, N_PRIMITIVE, NOSTRE_TRE, TUTTE, nome

METODI = ("evoluzione con specie", "evoluzione senza specie", "caso", "golosa")
RIFERIMENTI = {"nessuna": frozenset(), "nostre tre": NOSTRE_TRE, "ideale": IDEALE,
               "ideale + direzione": IDEALE | {DIREZIONE}, "tutte": TUTTE}
SEMI_NUOVI = tuple(range(10000, 10005))
PEZZI = 4

_FINALE = None
_OPZ = {"generazioni": 40, "popolazione": 24}


def _finale():
    global _FINALE
    if _FINALE is None:
        _FINALE = Valutatore(MONDI, SEMI_NUOVI, seme_test=1)
    return _FINALE


def semi_replica(r):
    return (2 * r, 2 * r + 1)


def compito(tipo, r, arg):
    t0 = time.time()
    v = Valutatore(ALLENAMENTO, semi_replica(r))
    rif = {k: v(s) for k, s in RIFERIMENTI.items()}
    out = {"tipo": tipo, "replica": r, "arg": arg, "riferimenti": rif}
    if tipo == "metodo":
        g, n = _OPZ["generazioni"], _OPZ["popolazione"]
        if arg == "evoluzione con specie":
            c = evolvi(v, r, con_specie=True, popolazione=n, generazioni=g)
            out["specie"] = c.numero_specie
        elif arg == "evoluzione senza specie":
            c = evolvi(v, r, con_specie=False, popolazione=n, generazioni=g)
        elif arg == "caso":
            c = ricerca_casuale(v, r, valutazioni=n * g)
        else:
            c = aggiunta_golosa(v)
            out["scelto"] = sorted(c.scelto)
        insieme, f = c.migliore
        out.update(migliore=sorted(insieme), idoneita=f, valutazioni=len(c.visti),
                   storia=[round(x, 5) for x in c.storia])
        out["nuovi"] = _finale().per_mondo(insieme)
        if arg == "golosa":
            out["nuovi_scelto"] = _finale().per_mondo(c.scelto)
    elif tipo == "riferimenti":
        out["nuovi"] = {k: _finale().per_mondo(s) for k, s in RIFERIMENTI.items()}
    else:  # esaustiva, pezzo arg di PEZZI
        conta = Contatore(v)
        i = 0
        for k in range(4):
            for comb in combinations(range(N_PRIMITIVE), k):
                if i % PEZZI == arg:
                    conta(frozenset(comb))
                i += 1
        migliori = sorted(conta.visti.items(), key=lambda kv: -kv[1])
        out["primi"] = [[sorted(s), f] for s, f in migliori[:30]]
        out["per_dimensione"] = {}
        for k in range(4):
            dk = [(s, f) for s, f in migliori if len(s) == k]
            if dk:
                out["per_dimensione"][str(k)] = [sorted(dk[0][0]), dk[0][1]]
        out["valutati"] = len(conta.visti)
    out["secondi"] = round(time.time() - t0, 1)
    return out


def _esegui(lavoro):
    return compito(*lavoro)


def _init(opz):
    _OPZ.update(opz)


def _opzione(argv, nome_, default):
    if nome_ in argv:
        i = argv.index(nome_)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def _salva(out, parte):
    os.makedirs("risultati", exist_ok=True)
    nome_f = f"risultati/esperimento8_{parte}.json.gz" if parte else "risultati/esperimento8.json.gz"
    with gzip.open(nome_f + ".tmp", "wt") as f:
        json.dump(out, f)
    os.replace(nome_f + ".tmp", nome_f)


def main():
    argv = list(sys.argv[1:])
    da = int(_opzione(argv, "--da", "0"))
    esaustive = int(_opzione(argv, "--esaustive", "0"))
    parte = _opzione(argv, "--parte", None)
    processi = int(_opzione(argv, "--processi", str(os.cpu_count() or 1)))
    opz = {"generazioni": int(_opzione(argv, "--generazioni", "40")),
           "popolazione": int(_opzione(argv, "--popolazione", "24"))}
    repliche = int(argv[0]) if argv else 1
    lavori = []
    for r in range(da, da + repliche):
        if r < esaustive:
            lavori += [("esaustiva", r, p) for p in range(PEZZI)]
        lavori += [("metodo", r, m) for m in METODI]
    if da == 0:
        lavori.append(("riferimenti", 0, None))
    out = {"compiti": [], "opzioni": opz}
    t0 = time.time()
    with multiprocessing.Pool(processi, initializer=_init, initargs=(opz,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_esegui, lavori, chunksize=1)):
            out["compiti"].append(r)
            extra = f": {r['idoneita']:.4f} {[nome(p) for p in r['migliore']]}" if r["tipo"] == "metodo" else ""
            print(f"[{k + 1}/{len(lavori)}, {(time.time() - t0) / 60:.1f} min] {r['tipo']} {r['arg']} "
                  f"replica {r['replica']}{extra} ({r['secondi']:.0f} s)", flush=True)
            _salva(out, parte)
    _salva(out, parte)
    stampa(out)


# ------------------------------------------------------------------ riassunto
def riassunto(valori, cifre=3, pct=False):
    v = [x for x in valori if x is not None]
    if not v:
        return "nessun dato"
    if pct:
        v = [100 * x for x in v]
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    u = "%" if pct else ""
    return f"{st.mean(v):.{cifre}f}{u}±{ic:.{cifre}f} (med {st.median(v):.{cifre}f}{u}, n={len(v)})"


def _quota(xs):
    return f"{sum(xs)}/{len(xs)} ({100 * sum(xs) / len(xs):.0f}%)" if xs else "nessun dato"


def _media_mondi(d, mondi):
    return st.mean(d[m] for m in mondi)


def stampa(out):
    compiti = out["compiti"]
    met = {m: sorted((c for c in compiti if c["tipo"] == "metodo" and c["arg"] == m), key=lambda c: c["replica"])
           for m in METODI}
    print(f"\nOpzioni {out['opzioni']}")
    ideale_r = {c["replica"]: c["riferimenti"]["ideale"] for c in compiti}
    rif0 = next((c["riferimenti"] for c in compiti), None)
    print("\n== 8a: idoneità nei mondi di allenamento (esplorazioni della replica) ==")
    for k in RIFERIMENTI:
        vals = [c["riferimenti"][k] for c in met["evoluzione con specie"]] or ([rif0[k]] if rif0 else [])
        print(f"  {k:22} {riassunto(vals, 4)}")
    raggiunge = {}
    for m, cs in met.items():
        if not cs:
            continue
        rel = [c["idoneita"] / ideale_r[c["replica"]] for c in cs]
        ok98 = [c["idoneita"] >= 0.98 * ideale_r[c["replica"]] for c in cs]
        quando = []
        for c in cs:
            soglia = 0.98 * ideale_r[c["replica"]]
            quando.append(next((i + 1 for i, x in enumerate(c["storia"]) if x >= soglia), None))
        raggiunge[m] = ok98
        print(f"  {m:22} idoneità {riassunto([c['idoneita'] for c in cs], 4)}; /ideale {riassunto(rel, 3)}")
        print(f"  {'':22} valutazioni {riassunto([c['valutazioni'] for c in cs], 0)}; al 98% dell'ideale "
              f"{_quota(ok98)}, dopo {riassunto(quando, 0)} valutazioni")
        print(f"  {'':22} dimensione {riassunto([len(c['migliore']) for c in cs], 1)}")
    sp, ca = met["evoluzione con specie"], {c["replica"]: c for c in met["caso"]}
    for nome_m in ("evoluzione con specie", "evoluzione senza specie"):
        coppie = []
        for c in met[nome_m]:
            k = ca.get(c["replica"])
            if k:
                n = min(len(c["storia"]), len(k["storia"]))
                coppie.append(c["storia"][n - 1] > k["storia"][n - 1])
        if coppie:
            print(f"  {nome_m} batte il caso a parità di valutazioni: {_quota(coppie)}")
    if sp:
        print(f"  specie per generazione (con specie): inizio {riassunto([c['specie'][0] for c in sp], 1)}, "
              f"fine {riassunto([c['specie'][-1] for c in sp], 1)}")
    ese = [c for c in compiti if c["tipo"] == "esaustiva"]
    if ese:
        print("\n  Ricerca esaustiva (fino a 3 primitive):")
        for r in sorted({c["replica"] for c in ese}):
            pezzi = [c for c in ese if c["replica"] == r]
            primi = sorted((p for c in pezzi for p in c["primi"]), key=lambda p: -p[1])[:5]
            print(f"   replica {r} ({sum(c['valutati'] for c in pezzi)} insiemi, ideale {ideale_r[r]:.4f}):")
            for s, f in primi:
                print(f"     {f:.4f} ({f / ideale_r[r]:.3f} dell'ideale) {[nome(p) for p in s]}")
            migliori_met = {m: next((c["idoneita"] for c in cs if c["replica"] == r), None) for m, cs in met.items()}
            print("     metodi in questa replica: " + ", ".join(f"{m} {v:.4f}" for m, v in migliori_met.items()
                                                            if v is not None))

    print("\n== 8b: esplorazioni e insieme di test nuovi, mondo per mondo ==")
    rifc = next((c for c in compiti if c["tipo"] == "riferimenti"), None)
    righe = []
    if rifc:
        righe += [(k, [d]) for k, d in rifc["nuovi"].items()]
    for m, cs in met.items():
        if cs:
            righe.append((m, [c["nuovi"] for c in cs]))
    if met["golosa"]:
        righe.append(("golosa (scelto)", [c["nuovi_scelto"] for c in met["golosa"]]))
    print(f"  {'insieme':24}" + "".join(f"{m[:13]:>15}" for m in MONDI) + f"{'allen.':>9}{'prova':>9}")
    for k, ds in righe:
        print(f"  {k:24}" + "".join(f"{st.mean(d[m] for d in ds):15.4f}" for m in MONDI)
              + f"{st.mean(_media_mondi(d, ALLENAMENTO) for d in ds):9.4f}"
              + f"{st.mean(_media_mondi(d, PROVA) for d in ds):9.4f}")
    if rifc and sp:
        idn = rifc["nuovi"]["ideale"]
        idd = rifc["nuovi"]["ideale + direzione"]
        for m in ("chiave pesante", "treno e calamita"):
            entro = [c["nuovi"][m] >= idn[m] - 0.02 for c in sp]
            print(f"  P6 {m}: vincenti con specie entro 2 punti dall'ideale ({idn[m]:.4f}): {_quota(entro)}")
        perde = [c["nuovi"]["porte verticali"] <= idd["porte verticali"] - 0.05 for c in sp]
        print(f"  P6 porte verticali: vincenti con specie almeno 5 punti sotto ideale + direzione "
              f"({idd['porte verticali']:.4f}): {_quota(perde)}")
        rel_t = rifc["nuovi"]["tutte"]
        print(f"  P5 tutte / ideale (allenamento, nuovi semi): "
              f"{_media_mondi(rel_t, ALLENAMENTO) / _media_mondi(idn, ALLENAMENTO):.3f}")

    print("\n== 8c: cosa si scopre (vincenti dell'evoluzione con specie) ==")
    for m in ("evoluzione con specie", "evoluzione senza specie", "golosa"):
        cs = met[m]
        if not cs:
            continue
        freq = {}
        for c in cs:
            for p in c["migliore"]:
                freq[p] = freq.get(p, 0) + 1
        print(f"  {m}: dimensione mediana {st.median(len(c['migliore']) for c in cs)}")
        for p, n in sorted(freq.items(), key=lambda kv: -kv[1])[:12]:
            print(f"     {nome(p):24} {n}/{len(cs)}")
        tre = [NOSTRE_TRE <= set(c["migliore"]) for c in cs]
        due = [(IDEALE - NOSTRE_TRE) <= set(c["migliore"]) for c in cs]
        print(f"     contengono le nostre tre: {_quota(tre)}; anche tre avanti e alle spalle: {_quota(due)}")
    if met["golosa"]:
        print(f"  golosa, insiemi scelti: " + "; ".join(str([nome(p) for p in c["scelto"]]) for c in met["golosa"][:5]))
    if met["golosa"]:
        ok = [o and c["valutazioni"] < 200 for o, c in zip(raggiunge["golosa"], met["golosa"])]
        print(f"  P7: golosa al 98% dell'ideale con meno di 200 valutazioni: {_quota(ok)}")
    if raggiunge.get("evoluzione con specie") and raggiunge.get("evoluzione senza specie"):
        a = raggiunge["evoluzione con specie"]
        b = raggiunge["evoluzione senza specie"]
        print(f"\n  P3: al 98% con specie {100 * sum(a) / len(a):.0f}%, senza {100 * sum(b) / len(b):.0f}%")


if __name__ == "__main__":
    main()
