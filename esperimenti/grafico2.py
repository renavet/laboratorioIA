"""Grafico dell'esperimento 2a: passi per arrivare al 100% su ciascun tipo di situazione.

  python3 -m esperimenti.grafico2      -> risultati/tipi2.png

Per ogni tipo e strategia: punto = mediana, baffi = dal 25° al 75° percentile.
Le corse che non arrivano mai al 100% contano come 3000 passi (il limite), e il loro numero è in etichetta.
"""
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from misura2 import TIPI

LIMITE = 3000
COLORI = {"casuale": "#8a8a8a", "curiosa": "#2b6cb0"}


def quantile(v, q):
    v = sorted(v)
    return v[round(q * (len(v) - 1))]


def main():
    with gzip.open("risultati/esperimento2.json.gz", "rt") as f:
        dati = json.load(f)["2a"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, strategia in enumerate(("casuale", "curiosa")):
        rs = [r for r in dati if r["strategia"] == strategia]
        for i, t in enumerate(TIPI):
            v = [r["passi_100_tipo"][t] if r["passi_100_tipo"][t] is not None else LIMITE for r in rs]
            x = i + (k - 0.5) * 0.25
            med, q1, q3 = quantile(v, .5), quantile(v, .25), quantile(v, .75)
            ax.plot([x, x], [max(q1, 1), max(q3, 1)], color=COLORI[strategia], lw=2)
            ax.plot(x, max(med, 1), "o", color=COLORI[strategia], label=strategia if i == 0 else None)
            mai = sum(r["passi_100_tipo"][t] is None for r in rs)
            if mai:
                ax.annotate(f"{mai} mai", (x, max(q3, 1)), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8, color=COLORI[strategia])
    ax.set_yscale("log")
    ax.set_xticks(range(len(TIPI)))
    ax.set_xticklabels([t.replace(" ", "\n", 1) for t in TIPI], fontsize=9)
    ax.set_ylabel("passi per il 100% (scala log)")
    ax.set_title(f"Esperimento 2a, {len(dati) // 2} semi: mediana e quartili per tipo di situazione")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("risultati/tipi2.png", dpi=130)


if __name__ == "__main__":
    main()
