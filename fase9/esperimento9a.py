"""Esperimento 9a: il ponte. Esplorazione casuale in Craftax Classic, cervello simbolico 9 e albero 9.

Uso:  python -m fase9.esperimento9a N_SEMI [--da 0] [--passi 10000] [--ogni 500] [--parte nome]

Per ogni seme: un agente che sceglie azioni a caso per `passi` passi (alla morte riparte in un mondo
nuovo), i due cervelli imparano da ogni passo. Ogni `ogni` passi si misurano:
- "regole": accuratezza sulle prove costruite deterministiche (ponte.prove_costruite), in totale e per
  gruppo d'azioni;
- "vissuto": accuratezza sui passi di un agente casuale in mondi mai visti (20.000 passi, seme fisso),
  pesata per frequenza; il rumore vero (piantina al 10%...) la tiene sotto il 100% per chiunque;
- "regole eventi" e "vissuto eventi": le stesse misure solo dove succede qualcosa (esito non vuoto).
  Servono perché chi risponde sempre "non succede nulla" fa già circa l'83% su entrambe;
- "casuali riconosciuti": quota delle prove casuali che il simbolico dichiara casuali.
Si registrano anche: il passo della prima volta di ogni esito, i traguardi raggiunti in ogni episodio
(la misura classica di Craftax, per l'agente casuale; come maschera di bit) e le regole scelte dal
simbolico alla fine. Per confronto: l'accuratezza di chi risponde sempre "non succede nulla".
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time
from collections import Counter, defaultdict

from .cervelli9 import CervelloAlbero9, CervelloSimbolico9
from .ponte import AZIONI, DAVANTI, N_AZIONI, Mondo9, nome_esito, prove_costruite

GRUPPI = {"movimento": (1, 2, 3, 4), "fai": (5,), "piazza": (7, 8, 9, 10), "crea": tuple(range(11, 17)),
          "fermo e dormi": (0, 6)}
GRUPPO = {a: g for g, az in GRUPPI.items() for a in az}
SEME_VISSUTO = 1_000_000
PASSI_VISSUTO = 20_000


def raccogli_vissuto(passi: int = PASSI_VISSUTO, seme: int = SEME_VISSUTO):
    """{(situazione, azione): Counter degli esiti} dei passi di un agente casuale."""
    m, r = Mondo9(seme), random.Random(seme)
    out = defaultdict(Counter)
    for _ in range(passi):
        p = m.passo(r.randrange(N_AZIONI))
        out[(p.situazione, p.azione)][p.esito] += 1
    return dict(out)


def _per_azione(coppie):
    d = defaultdict(list)
    for (sit, a), val in coppie:
        d[a].append((sit, val))
    return d


def misura_cervelli(prevedi: dict, det_az, vissuto_az, tot_vissuto) -> dict:
    """Le misure della 9a per ogni cervello; prevedi = {nome: funzione (situazioni, azione) -> esiti}."""
    out = {}
    for nome, f in prevedi.items():
        ok_g, n_g = Counter(), Counter()
        ok_ev = n_ev = 0
        for a, L in det_az.items():
            pre = f([s for s, _ in L], a)
            for p, (_, e) in zip(pre, L):
                ok_g[GRUPPO[a]] += p == e
                n_g[GRUPPO[a]] += 1
                if e:
                    ok_ev += p == e
                    n_ev += 1
        ok_v = ok_vev = n_vev = 0
        for a, L in vissuto_az.items():
            pre = f([s for s, _ in L], a)
            for p, (_, c) in zip(pre, L):
                ok_v += c[p]
                n_vev += sum(n for e, n in c.items() if e)
                ok_vev += c[p] if p else 0
        out[nome] = {"regole": sum(ok_g.values()) / sum(n_g.values()),
                     "regole eventi": ok_ev / n_ev,
                     "gruppi": {g: ok_g[g] / n_g[g] for g in n_g},
                     "vissuto": ok_v / tot_vissuto,
                     "vissuto eventi": ok_vev / n_vev}
    return out


def misura(cs, ca, det_az, cas, vissuto_az, tot_vissuto):
    out = misura_cervelli({"simbolico": lambda sits, a: [cs.predict(s, a) for s in sits],
                           "albero": ca.prevedi_molti}, det_az, vissuto_az, tot_vissuto)
    out["simbolico"]["casuali riconosciuti"] = sum(cs.casuale(s, a) for s, a in cas) / len(cas) if cas else None
    return out


def _maschera(traguardi) -> int:
    """I traguardi di un episodio come intero: bit k = traguardo k (ponte.TRAGUARDI)."""
    return sum(1 << k for k, t in enumerate(traguardi) if t)


def una_corsa(seme, passi, ogni, det_az, cas, vissuto_az, tot_vissuto, prove_piantina):
    t0 = time.time()
    m, r = Mondo9(seme), random.Random(seme)
    cs, ca = CervelloSimbolico9(seme), CervelloAlbero9(seme)
    curva, prima_volta, traguardi_ep = [], {}, []
    ultimi = None
    for i in range(1, passi + 1):
        p = m.passo(r.randrange(N_AZIONI))
        trio = [(p.situazione, p.azione, p.esito)]
        cs.update(trio)
        ca.update(trio)
        chiave = f"{AZIONI[p.azione]}: {nome_esito(p.esito)}"
        prima_volta.setdefault(chiave, i)
        ultimi = p.traguardi
        if p.fine:
            traguardi_ep.append(_maschera(p.traguardi))
            ultimi = None
        if i % ogni == 0:
            curva.append({"passi": i, **misura(cs, ca, det_az, cas, vissuto_az, tot_vissuto)})
    if ultimi is not None:  # episodio ancora in corso alla fine
        traguardi_ep.append(_maschera(ultimi))
    return {
        "seme": seme, "curva": curva, "prima_volta": prima_volta, "episodi": m.episodi,
        "traguardi_per_episodio": traguardi_ep,
        "piantina_casuale": sum(cs.casuale(s, a) for s, a in prove_piantina) / max(len(prove_piantina), 1),
        "regole_simbolico": {AZIONI[a]: cs.descrivi(a) for a in range(N_AZIONI)},
        "ricalcoli": cs.ricalcoli, "secondi": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_semi", type=int)
    ap.add_argument("--da", type=int, default=0)
    ap.add_argument("--passi", type=int, default=10_000)
    ap.add_argument("--ogni", type=int, default=500)
    ap.add_argument("--parte", default="")
    args = ap.parse_args()

    t = time.time()
    prove = prove_costruite()
    det = [(s, a, next(iter(c))) for s, a, c in prove if len(c) == 1]
    cas = [(s, a) for s, a, c in prove if len(c) > 1]
    prove_piantina = [(s, a) for s, a in cas if AZIONI[a] == "fai" and DAVANTI[s[0]] == "erba"]
    det_az = _per_azione(((s, a), e) for s, a, e in det)
    vissuto = raccogli_vissuto()
    vissuto_az = _per_azione(vissuto.items())
    tot_vissuto = sum(sum(c.values()) for c in vissuto.values())
    base = {"regole sempre nulla": sum(e == () for _, _, e in det) / len(det),
            "vissuto sempre nulla": sum(c[()] for c in vissuto.values()) / tot_vissuto}
    print(f"prove: {len(det)} deterministiche, {len(cas)} casuali; vissuto: {len(vissuto)} coppie distinte, "
          f"{tot_vissuto} passi ({time.time() - t:.0f} s); chi dice sempre 'nulla': regole "
          f"{base['regole sempre nulla']:.3f}, vissuto {base['vissuto sempre nulla']:.3f}", flush=True)

    corse = []
    os.makedirs("risultati", exist_ok=True)
    nome = f"risultati/esperimento9a{'_' + args.parte if args.parte else ''}.json.gz"
    for seme in range(args.da, args.da + args.n_semi):
        c = una_corsa(seme, args.passi, args.ogni, det_az, cas, vissuto_az, tot_vissuto, prove_piantina)
        corse.append(c)
        u = c["curva"][-1]
        print(f"seme {seme}: simbolico regole {u['simbolico']['regole']:.3f} (eventi {u['simbolico']['regole eventi']:.3f}) "
              f"vissuto {u['simbolico']['vissuto']:.3f} (eventi {u['simbolico']['vissuto eventi']:.3f}) | "
              f"albero regole {u['albero']['regole']:.3f} (eventi {u['albero']['regole eventi']:.3f}) "
              f"vissuto {u['albero']['vissuto']:.3f} (eventi {u['albero']['vissuto eventi']:.3f}) | "
              f"episodi {c['episodi']}, traguardi medi "
              f"{sum(bin(t).count('1') for t in c['traguardi_per_episodio']) / len(c['traguardi_per_episodio']):.1f} | "
              f"{c['secondi']:.0f} s", flush=True)
        with gzip.open(nome, "wt") as f:
            json.dump({"param": vars(args), "n_prove": [len(det), len(cas)], "base": base, "corse": corse}, f)


if __name__ == "__main__":
    main()
