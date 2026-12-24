"""Esperimento 9e: un modello linguistico scrive le regole di Craftax come codice, con nomi veri e anonimi.

Uso:  python -m fase9.esperimento9e N_SEMI [--da 0] [--passi 10000] [--modello gemini|groq|mistral]
                                    [--varianti nomi,anonimi] [--cartella risultati/parti9e]

Agisce l'agente ai traguardi della 9d con il suo cervello simbolico; l'albero e i cervelli LLM (llm9.py)
imparano passivamente dagli stessi passi. Ai passi CONTROLLI i cervelli LLM controllano il loro programma
(e chiamano il modello se serve), poi si misura tutto come nella 9a, più le "ricette mai viste": le prove
costruite di piazzare e fabbricare il cui esito, in quel seme, l'agente non ha mai visto.
Ogni seme si salva in un file a sé (CARTELLA/esperimento9e_MODELLO_sSEME.json.gz): i semi già salvati si
saltano, così l'esperimento si riprende a puntate. Se la quota giornaliera del modello finisce, il seme in
corso si scarta e il programma si ferma.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

from modelli_linguistici import QuotaEsaurita, crea

from .agenti9 import AGENTI
from .cervelli9 import CervelloAlbero9, CervelloSimbolico9
from .esperimento9a import _maschera, _per_azione, misura_cervelli, raccogli_vissuto
from .llm9 import CervelloLLM9
from .ponte import AZIONI, Mondo9, nome_esito, prove_costruite

CONTROLLI = (500, 1000, 2000, 4000, 7000, 10_000)
AZIONI_RICETTE = frozenset(AZIONI.index(n) for n in AZIONI if n.startswith(("piazza", "crea")))


def mai_viste(det, visti_esiti) -> list:
    """Prove costruite di piazzare/fabbricare con un esito che l'agente non ha mai visto per quell'azione."""
    return [(s, a, e) for s, a, e in det if a in AZIONI_RICETTE and e and (a, e) not in visti_esiti]


def una_corsa(seme, passi, modello, varianti, det, det_az, vissuto_az, tot_vissuto):
    t0 = time.time()
    m = Mondo9(seme, vista=True)
    cs, ca = CervelloSimbolico9(seme, coppie=True), CervelloAlbero9(seme)
    llm = {v: CervelloLLM9(seme, crea(modello), anonimi=(v == "anonimi")) for v in varianti}
    agente = AGENTI["traguardi"](cs, seme)
    oss = m.osserva()
    curva, traguardi_ep, ultimi, visti_esiti, controlli = [], [], None, set(), []
    for i in range(1, passi + 1):
        a = agente.scegli(oss)
        p = m.passo(a)
        trio = [(p.situazione, p.azione, p.esito)]
        cs.update(trio)
        ca.update(trio)
        for c in llm.values():
            c.update(trio)
        agente.dopo(p)
        visti_esiti.add((p.azione, p.esito))
        ultimi = p.traguardi
        if p.fine:
            traguardi_ep.append(_maschera(p.traguardi))
            ultimi = None
            agente.nuovo_mondo()
        oss = p.oss
        if i in CONTROLLI or i == passi:
            for v, c in llm.items():
                t = time.time()
                esito = c.controlla()
                controlli.append({"passi": i, "variante": v, "esito": esito, "secondi": time.time() - t,
                                  "chiamate": c.modello.chiamate})
                print(f"  seme {seme} passo {i} {v}: {esito} ({c.modello.chiamate} chiamate)", file=sys.stderr,
                      flush=True)
            prevedi = {"simbolico": lambda sits, a: [cs.predict(s, a) for s in sits], "albero": ca.prevedi_molti}
            prevedi.update({f"llm {v}": c.prevedi_molti for v, c in llm.items()})
            punto = {"passi": i, **misura_cervelli(prevedi, det_az, vissuto_az, tot_vissuto)}
            nuove = _per_azione(((s, a), e) for s, a, e in mai_viste(det, visti_esiti))
            n = sum(len(L) for L in nuove.values())
            for nome, f in prevedi.items():
                ok = sum(sum(pr == e for pr, (_, e) in zip(f([s for s, _ in L], a), L)) for a, L in nuove.items())
                punto[nome]["ricette mai viste"] = ok / n if n else None
            punto["n ricette mai viste"] = n
            curva.append(punto)
    if ultimi is not None:
        traguardi_ep.append(_maschera(ultimi))
    out = {"seme": seme, "modello": modello, "curva": curva, "controlli": controlli,
           "traguardi_per_episodio": traguardi_ep, "episodi": m.episodi,
           "llm": {v: {"conti": c.modello.conti(), "stesure": c.stesure, "scartate": c.scartate,
                       "eventi": c.eventi, "codice": c.codice()} for v, c in llm.items()},
           "esiti visti": sorted(f"{AZIONI[a]}: {nome_esito(e)}" for a, e in visti_esiti),
           "secondi": time.time() - t0}
    for c in llm.values():
        c.chiudi()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_semi", type=int)
    ap.add_argument("--da", type=int, default=0)
    ap.add_argument("--passi", type=int, default=10_000)
    ap.add_argument("--modello", default="gemini")
    ap.add_argument("--varianti", default="nomi,anonimi")
    ap.add_argument("--cartella", default="risultati/parti9e")
    args = ap.parse_args()
    varianti = args.varianti.split(",")
    t = time.time()
    prove = prove_costruite()
    det = [(s, a, next(iter(c))) for s, a, c in prove if len(c) == 1]
    det_az = _per_azione(((s, a), e) for s, a, e in det)
    vissuto = raccogli_vissuto()
    vissuto_az = _per_azione(vissuto.items())
    tot_vissuto = sum(sum(c.values()) for c in vissuto.values())
    print(f"modello {args.modello}; prove {len(det)}; vissuto {tot_vissuto} passi ({time.time() - t:.0f} s)",
          flush=True)
    os.makedirs(args.cartella, exist_ok=True)
    for seme in range(args.da, args.da + args.n_semi):
        nome = os.path.join(args.cartella, f"esperimento9e_{args.modello}_s{seme}.json.gz")
        if os.path.exists(nome):
            continue
        try:
            c = una_corsa(seme, args.passi, args.modello, varianti, det, det_az, vissuto_az, tot_vissuto)
        except QuotaEsaurita as e:
            print(f"seme {seme}: quota esaurita, mi fermo ({e})", flush=True)
            break
        with gzip.open(nome, "wt") as f:
            json.dump({"param": vars(args), "corsa": c}, f)
        u = c["curva"][-1]
        print(f"seme {seme}: regole eventi " + ", ".join(f"{k} {u[k]['regole eventi']:.3f}" for k in u
                                                          if isinstance(u[k], dict))
              + "; mai viste " + ", ".join(f"{k} {u[k]['ricette mai viste']}" for k in u if isinstance(u[k], dict))
              + f"; chiamate {[c['llm'][v]['conti']['chiamate'] for v in varianti]} | {c['secondi']:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
