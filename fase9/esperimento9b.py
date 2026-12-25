"""Esperimento 9b: curiosità e pianificazione in Craftax Classic.

Uso:  python -m fase9.esperimento9b N_SEMI --strategia {casuale,curiosa locale,pianificata,catene,catene senza coppie}
                                    [--da 0] [--passi 10000] [--ogni 500] [--parte nome]

Come la 9a, ma le azioni le sceglie un agente (agenti9.py) guidato dall'incertezza del cervello simbolico 9;
l'albero 9 impara passivamente dagli stessi passi. 9b-bis: strategia "catene" (agenti9.AgenteCatene) con il
cervello che sospetta le coppie mai viste; "catene senza coppie" è lo stesso agente senza quel sospetto. Stesse misure della 9a (esperimento9a.misura) più il
passo della prima volta di ogni esito e i traguardi per episodio.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time

from .agenti9 import AGENTI
from .cervelli9 import CervelloAlbero9, CervelloSimbolico9
from .esperimento9a import _maschera, _per_azione, misura, raccogli_vissuto
from .ponte import AZIONI, DAVANTI, N_AZIONI, Mondo9, nome_esito, prove_costruite


def una_corsa(strategia, seme, passi, ogni, det_az, cas, vissuto_az, tot_vissuto, prove_piantina):
    t0 = time.time()
    m = Mondo9(seme, vista=True)
    cs, ca = CervelloSimbolico9(seme, coppie=(strategia in ("catene", "traguardi"))), CervelloAlbero9(seme)
    agente = AGENTI[strategia](cs, seme)
    oss = m.osserva()
    curva, prima_volta, traguardi_ep, ultimi, fine_ep = [], {}, [], None, []
    for i in range(1, passi + 1):
        a = agente.scegli(oss)
        p = m.passo(a)
        trio = [(p.situazione, p.azione, p.esito)]
        cs.update(trio)
        ca.update(trio)
        agente.dopo(p)
        prima_volta.setdefault(f"{AZIONI[p.azione]}: {nome_esito(p.esito)}", i)
        ultimi = p.traguardi
        if p.fine:
            traguardi_ep.append(_maschera(p.traguardi))
            fine_ep.append(i)
            ultimi = None
            agente.nuovo_mondo()
        oss = p.oss
        if i % ogni == 0:
            curva.append({"passi": i, **misura(cs, ca, det_az, cas, vissuto_az, tot_vissuto)})
    if ultimi is not None:
        traguardi_ep.append(_maschera(ultimi))
        fine_ep.append(passi)
    return {
        "strategia": strategia, "seme": seme, "curva": curva, "prima_volta": prima_volta, "episodi": m.episodi,
        "traguardi_per_episodio": traguardi_ep, "fine_episodi": fine_ep,
        "mete": getattr(agente, "mete", None),
        "premi": [[AZIONI[a], nome_esito(e), sorted(k)] for (a, e), k in getattr(agente, "premi", {}).items()],
        "piantina_casuale": sum(cs.casuale(s, a) for s, a in prove_piantina) / max(len(prove_piantina), 1),
        "regole_simbolico": {AZIONI[a]: cs.descrivi(a) for a in range(N_AZIONI)},
        "ripianificazioni": getattr(agente, "ripianificazioni", None),
        "esplorazioni": getattr(agente, "esplorazioni", None),
        "catene": getattr(agente, "catene", None), "bisogni": getattr(agente, "bisogni", None),
        "ricalcoli": cs.ricalcoli, "secondi": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_semi", type=int)
    ap.add_argument("--strategia", required=True, choices=sorted(AGENTI))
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
    print(f"strategia {args.strategia}; prove {len(det)}+{len(cas)}; vissuto {tot_vissuto} passi "
          f"({time.time() - t:.0f} s)", flush=True)

    corse = []
    os.makedirs("risultati", exist_ok=True)
    nome = f"risultati/esperimento9b{'_' + args.parte if args.parte else ''}.json.gz"
    for seme in range(args.da, args.da + args.n_semi):
        c = una_corsa(args.strategia, seme, args.passi, args.ogni, det_az, cas, vissuto_az, tot_vissuto,
                      prove_piantina)
        corse.append(c)
        u = c["curva"][-1]["simbolico"]
        ricette = [k for k in c["prima_volta"] if k.startswith("crea ") and "+1" in k]
        print(f"seme {seme}: regole eventi {u['regole eventi']:.3f}, vissuto eventi {u['vissuto eventi']:.3f}, "
              f"episodi {c['episodi']}, traguardi medi "
              f"{sum(bin(t).count('1') for t in c['traguardi_per_episodio']) / len(c['traguardi_per_episodio']):.1f}, "
              f"ricette riuscite {len(ricette)} | {c['secondi']:.0f} s", flush=True)
        with gzip.open(nome, "wt") as f:
            json.dump({"param": vars(args), "n_prove": [len(det), len(cas)], "base": base, "corse": corse}, f)


if __name__ == "__main__":
    main()
