"""Esperimento 8e: primitive utili solo in coppia (o in terna), col pavimento colorato.

  python -m esperimenti.esperimento8e [repliche] [--da K] [--esperimenti 8e-2,8e-3] [--valutazioni N]
                                      [--parte NOME] [--processi P]

8e-2: mondi della 8a + "ponte" (si passa se i colori ai lati dell'agente sono diversi: serve la coppia).
8e-3: mondi della 8a + "ponte a tre" (parità di tre colori: serve la terna).
Menu di 61 primitive (le 31 della 8a + 30 colori). Ogni replica r usa le esplorazioni 2r e 2r+1.
Metodi: aggiunta golosa, golosa a coppie, caso, evoluzione con e senza specie, con al massimo N valutazioni
(default 2880: 24 insiemi x 120 generazioni); il budget di 960 si legge dalla storia dei miglioramenti.
Il vincente si rivaluta con esplorazioni e insieme di test nuovi (semi 10000-10004).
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

from evoluzione8 import Valutatore, aggiunta_golosa, evolvi, ricerca_casuale
from mondi8 import ALLENAMENTO
from primitive8 import COPPIA_PONTE, IDEALE, N_PRIMITIVE, N_PRIMITIVE_8E, TERNA_PONTE, nome

ESPERIMENTI = {"8e-2": ("ponte", COPPIA_PONTE), "8e-3": ("ponte a tre", TERNA_PONTE)}
METODI = ("golosa", "golosa a coppie", "caso", "evoluzione con specie", "evoluzione senza specie")
BUDGET = (960, 2880)
SEMI_NUOVI = tuple(range(10000, 10005))
POPOLAZIONE = 24

_FINALI: dict = {}


def mondi(esperimento):
    return ALLENAMENTO + (ESPERIMENTI[esperimento][0],)


def _finale(esperimento):
    if esperimento not in _FINALI:
        _FINALI[esperimento] = Valutatore(mondi(esperimento), SEMI_NUOVI, seme_test=1, colori=True)
    return _FINALI[esperimento]


def compito(esperimento, metodo, r, valutazioni):
    t0 = time.time()
    bersaglio = ESPERIMENTI[esperimento][1]
    v = Valutatore(mondi(esperimento), (2 * r, 2 * r + 1), colori=True)
    rif = {"ideale": v(IDEALE), "ideale + colori": v(IDEALE | bersaglio),
           "tutte 61": v(frozenset(range(N_PRIMITIVE_8E)))}
    if metodo == "golosa":
        c = aggiunta_golosa(v)
    elif metodo == "golosa a coppie":
        c = aggiunta_golosa(v, coppie=True)
    elif metodo == "caso":
        c = ricerca_casuale(v, r, valutazioni=valutazioni)
    else:
        c = evolvi(v, r, con_specie=(metodo == "evoluzione con specie"), popolazione=POPOLAZIONE,
                   generazioni=valutazioni // POPOLAZIONE)
    insieme, f = c.migliore
    return {"esperimento": esperimento, "metodo": metodo, "replica": r, "riferimenti": rif,
            "migliore": sorted(insieme), "idoneita": f, "valutazioni": len(c.visti),
            "miglioramenti": [[n, s, round(x, 5)] for n, s, x in c.miglioramenti],
            "specie": getattr(c, "numero_specie", None),
            "nuovi": _finale(esperimento).per_mondo(insieme),
            "nuovi_rif": {k: _finale(esperimento).per_mondo(s) for k, s in
                          (("ideale", IDEALE), ("ideale + colori", IDEALE | bersaglio))} if metodo == "golosa" else None,
            "secondi": round(time.time() - t0, 1)}


def _esegui(lavoro):
    return compito(*lavoro)


def _opzione(argv, nome_, default):
    if nome_ in argv:
        i = argv.index(nome_)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def _salva(out, parte):
    os.makedirs("risultati", exist_ok=True)
    f = f"risultati/esperimento8e_{parte}.json.gz" if parte else "risultati/esperimento8e.json.gz"
    with gzip.open(f + ".tmp", "wt") as fh:
        json.dump(out, fh)
    os.replace(f + ".tmp", f)


def main():
    argv = list(sys.argv[1:])
    da = int(_opzione(argv, "--da", "0"))
    esperimenti = _opzione(argv, "--esperimenti", "8e-2,8e-3").split(",")
    valutazioni = int(_opzione(argv, "--valutazioni", "2880"))
    parte = _opzione(argv, "--parte", None)
    processi = int(_opzione(argv, "--processi", str(os.cpu_count() or 1)))
    repliche = int(argv[0]) if argv else 1
    # i metodi più lenti (golosa a coppie, evoluzione) partono per primi
    ordine = ("golosa a coppie", "evoluzione con specie", "evoluzione senza specie", "caso", "golosa")
    lavori = [(e, m, r, valutazioni) for r in range(da, da + repliche) for e in esperimenti for m in ordine]
    out = {"corse": [], "valutazioni": valutazioni}
    t0 = time.time()
    with multiprocessing.Pool(processi) as pool:
        for k, c in enumerate(pool.imap_unordered(_esegui, lavori, chunksize=1)):
            out["corse"].append(c)
            print(f"[{k + 1}/{len(lavori)}, {(time.time() - t0) / 60:.1f} min] {c['esperimento']} {c['metodo']} "
                  f"replica {c['replica']}: {c['idoneita']:.4f} ({c['valutazioni']} valutazioni) "
                  f"{[nome(p) for p in c['migliore']]} ({c['secondi']:.0f} s)", flush=True)
            _salva(out, parte)
    _salva(out, parte)
    stampa(out)


# ------------------------------------------------------------------ riassunto
def riassunto(valori, cifre=3):
    v = [x for x in valori if x is not None]
    mai = len(valori) - len(v)
    if not v:
        return "mai"
    ic = 1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return f"{st.mean(v):.{cifre}f}±{ic:.{cifre}f} (med {st.median(v):.{cifre}f})" + (f" [{mai} mai]" if mai else "")


def migliore_entro(corsa, n):
    """Migliore insieme trovato entro n valutazioni (dalla storia dei miglioramenti)."""
    ok = [m for m in corsa["miglioramenti"] if m[0] <= n]
    return (set(ok[-1][1]), ok[-1][2]) if ok else (set(), 0.0)


def trovata_dopo(corsa, bersaglio):
    """Valutazioni dopo le quali il migliore contiene il bersaglio (e lo tiene fino alla fine)."""
    quando = None
    for n, s, _ in corsa["miglioramenti"]:
        if bersaglio <= set(s):
            quando = quando or n
        else:
            quando = None
    return quando


def stampa(out):
    corse = out["corse"]
    print(f"\nValutazioni massime {out['valutazioni']}")
    for e, (mondo, bersaglio) in ESPERIMENTI.items():
        ce = [c for c in corse if c["esperimento"] == e]
        if not ce:
            continue
        print(f"\n== {e}: allenamento {', '.join(mondi(e))}; bersaglio {[nome(p) for p in sorted(bersaglio)]} ==")
        g = [c for c in ce if c["metodo"] == "golosa"] or ce
        for k in ("ideale", "ideale + colori", "tutte 61"):
            print(f"  {k:24} {riassunto([c['riferimenti'][k] for c in g], 4)}")
        for m in METODI:
            cs = sorted((c for c in ce if c["metodo"] == m), key=lambda c: c["replica"])
            if not cs:
                continue
            print(f"  {m} ({len(cs)} repliche, {st.mean(c['secondi'] for c in cs):.0f} s, "
                  f"valutazioni {riassunto([c['valutazioni'] for c in cs], 0)}):")
            for n in BUDGET:
                trovate = [bersaglio <= migliore_entro(c, n)[0] for c in cs]
                rel = [migliore_entro(c, n)[1] / c["riferimenti"]["ideale + colori"] for c in cs]
                print(f"      entro {n:4}: bersaglio nel migliore {sum(trovate)}/{len(cs)} "
                      f"({100 * sum(trovate) / len(cs):.0f}%); idoneità / (ideale + colori) {riassunto(rel, 3)}")
            print(f"      trovato dopo (valutazioni): {riassunto([trovata_dopo(c, bersaglio) for c in cs], 0)}")
            inutili = [sum(1 for p in c["migliore"] if p >= N_PRIMITIVE and p not in bersaglio) for c in cs]
            print(f"      dimensione {riassunto([len(c['migliore']) for c in cs], 1)}; colori inutili "
                  f"{riassunto(inutili, 1)}; con l'ideale della 8a {sum(IDEALE <= set(c['migliore']) for c in cs)}/{len(cs)}")
            nuovi = [c["nuovi"][mondo] for c in cs]
            print(f"      esplorazioni nuove, mondo {mondo}: {riassunto(nuovi, 4)}; media mondi "
                  f"{riassunto([st.mean(c['nuovi'].values()) for c in cs], 4)}")
        nr = next((c["nuovi_rif"] for c in ce if c.get("nuovi_rif")), None)
        if nr:
            print("  riferimenti con esplorazioni nuove: " + "; ".join(
                f"{k} {d[mondo]:.4f} nel {mondo}, {st.mean(d.values()):.4f} in media" for k, d in nr.items()))


if __name__ == "__main__":
    main()
