"""Il mondo a griglia: stato, regole, disegno ASCII e generatore di livelli.

Fase 1: muri e blocchi. Fase 2: chiavi, porte e la tasca dell'agente. Fase 7: la TV rumorosa.
Senza chiavi e porte il comportamento (e l'uso del generatore casuale) è identico alla Fase 1.
Solo libreria standard.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

VUOTO = "vuoto"
MURO = "muro"
BLOCCO = "blocco"
CHIAVE = "chiave"
PORTA = "porta"
TV = "tv"
N_CANALI = 2

AZIONI = ("su", "giu", "sinistra", "destra")
DIREZIONI = {
    "su": (0, -1),
    "giu": (0, 1),
    "sinistra": (-1, 0),
    "destra": (1, 0),
}

Pos = tuple[int, int]


@dataclass(frozen=True)
class Stato:
    larghezza: int
    altezza: int
    agente: Pos
    muri: frozenset[Pos]     # include sempre tutto il bordo
    blocchi: frozenset[Pos]
    chiavi: frozenset[Pos] = frozenset()
    porte: frozenset[Pos] = frozenset()
    tasca: int = 0           # chiavi raccolte e non ancora usate
    tv: frozenset[Pos] = frozenset()  # Fase 7: caselle TV (ostacoli); cambiano canale a caso se spinte
    canale: int = 0                   # il canale mostrato dalle TV


def _dentro(stato: Stato, pos: Pos) -> bool:
    x, y = pos
    return 0 <= x < stato.larghezza and 0 <= y < stato.altezza


def _con(stato: Stato, **cambi) -> Stato:
    campi = dict(larghezza=stato.larghezza, altezza=stato.altezza, agente=stato.agente, muri=stato.muri,
                 blocchi=stato.blocchi, chiavi=stato.chiavi, porte=stato.porte, tasca=stato.tasca,
                 tv=stato.tv, canale=stato.canale)
    campi.update(cambi)
    return Stato(**campi)


def cella(stato: Stato, pos: Pos) -> str:
    """MURO, BLOCCO, CHIAVE, PORTA, TV o VUOTO. Fuori griglia vale MURO; la casella dell'agente vale VUOTO."""
    if not _dentro(stato, pos) or pos in stato.muri:
        return MURO
    if pos in stato.blocchi:
        return BLOCCO
    if pos in stato.chiavi:
        return CHIAVE
    if pos in stato.porte:
        return PORTA
    if pos in stato.tv:
        return TV
    return VUOTO


def step(stato: Stato, azione: str) -> Stato:
    """Lo stato dopo l'azione. Non modifica lo stato ricevuto."""
    if azione not in DIREZIONI:
        raise ValueError(f"azione sconosciuta: {azione!r}")
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    davanti = (x + dx, y + dy)
    dietro = (x + 2 * dx, y + 2 * dy)

    tipo = cella(stato, davanti)
    if tipo == VUOTO:
        return _con(stato, agente=davanti)
    if tipo == BLOCCO and cella(stato, dietro) == VUOTO:
        return _con(stato, agente=davanti, blocchi=(stato.blocchi - {davanti}) | {dietro})
    if tipo == CHIAVE:
        return _con(stato, agente=davanti, chiavi=stato.chiavi - {davanti}, tasca=stato.tasca + 1)
    if tipo == PORTA and stato.tasca > 0:
        return _con(stato, agente=davanti, porte=stato.porte - {davanti}, tasca=stato.tasca - 1)
    return stato  # muro, blocco bloccato, porta senza chiave, TV (nel passo deterministico)


RUMORI = ("forte", "raro")
P_RARO = 0.2


def step7(stato: Stato, azione: str, rng: random.Random, rumore: str = "forte") -> Stato:
    """Fase 7: come step, ma spingere contro una TV ne cambia il canale (0 o 1) a caso.

    forte: nuovo canale a caso tra i due (metà delle volte cambia, metà resta).
    raro: cambia canale con probabilità P_RARO, altrimenti nulla.
    Il generatore `rng` si usa solo quando l'agente spinge una TV.
    """
    if rumore not in RUMORI:
        raise ValueError(f"rumore sconosciuto: {rumore!r}")
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    if cella(stato, (x + dx, y + dy)) != TV:
        return step(stato, azione)
    if rumore == "forte":
        return _con(stato, canale=rng.randrange(N_CANALI))
    if rng.random() < P_RARO:
        return _con(stato, canale=1 - stato.canale)
    return stato


SIMBOLI = {MURO: "#", BLOCCO: "B", CHIAVE: "K", PORTA: "D", TV: "T", VUOTO: "."}


def da_testo(testo: str) -> Stato:
    """Stato da un disegno: '#' muro, '.' vuoto, 'A' agente, 'B' blocco, 'K' chiave, 'D' porta, 'T' TV.

    Una riga finale facoltativa "tasca: n" indica le chiavi in tasca (default 0); prima di essa
    una riga facoltativa "canale: n" il canale delle TV (default 0).
    """
    righe = [r.strip() for r in testo.strip().splitlines()]
    tasca = canale = 0
    if righe and righe[-1].startswith("tasca:"):
        tasca = int(righe.pop().split(":", 1)[1])
        if tasca < 0:
            raise ValueError("tasca negativa")
    if righe and righe[-1].startswith("canale:"):
        canale = int(righe.pop().split(":", 1)[1])
        if not 0 <= canale < N_CANALI:
            raise ValueError("canale fuori intervallo")
    if not righe or not righe[0]:
        raise ValueError("disegno vuoto")
    larghezza, altezza = len(righe[0]), len(righe)
    if any(len(r) != larghezza for r in righe):
        raise ValueError("righe di lunghezza diversa")

    insiemi = {"#": set(), "B": set(), "K": set(), "D": set(), "T": set()}
    agenti = []
    for y, riga in enumerate(righe):
        for x, c in enumerate(riga):
            bordo = x in (0, larghezza - 1) or y in (0, altezza - 1)
            if bordo and c != "#":
                raise ValueError(f"bordo aperto in {(x, y)}")
            if c in insiemi:
                insiemi[c].add((x, y))
            elif c == "A":
                agenti.append((x, y))
            elif c != ".":
                raise ValueError(f"carattere sconosciuto {c!r} in {(x, y)}")
    if len(agenti) != 1:
        raise ValueError(f"serve esattamente un agente, trovati {len(agenti)}")
    return Stato(larghezza, altezza, agenti[0], frozenset(insiemi["#"]), frozenset(insiemi["B"]),
                 frozenset(insiemi["K"]), frozenset(insiemi["D"]), tasca, frozenset(insiemi["T"]), canale)


def disegna(stato: Stato) -> str:
    """L'inverso di da_testo, senza newline finale. La riga "tasca: n" compare solo se n > 0."""
    righe = []
    for y in range(stato.altezza):
        righe.append("".join("A" if (x, y) == stato.agente else SIMBOLI[cella(stato, (x, y))]
                             for x in range(stato.larghezza)))
    if stato.tv and stato.canale:
        righe.append(f"canale: {stato.canale}")
    if stato.tasca:
        righe.append(f"tasca: {stato.tasca}")
    return "\n".join(righe)


def _varchi(muri: set[Pos], libere: list[Pos]) -> list[Pos]:
    """Caselle libere con muri su due lati opposti: i posti naturali per una porta."""
    return [(x, y) for x, y in libere
            if {(x - 1, y), (x + 1, y)} <= muri or {(x, y - 1), (x, y + 1)} <= muri]


def genera_livello(rng: random.Random, larghezza: int = 8, altezza: int = 8,
                   densita_muri: float = 0.10, densita_blocchi: float = 0.15,
                   max_chiavi: int = 0, max_porte: int = 0, tv: int = 0) -> Stato:
    """Livello casuale riproducibile: usa solo `rng`.

    Con max_chiavi = max_porte = 0 (default) è identico al generatore della Fase 1.
    Altrimenti, dopo muri, blocchi e agente, mette da 0 a max_chiavi chiavi e da 0 a max_porte porte.
    Le porte vanno di preferenza nei varchi tra due muri. La tasca parte sempre da 0.
    Fase 7: con tv > 0, alla fine, mette `tv` TV in caselle libere e sceglie il canale (con tv = 0
    il generatore non cambia).
    """
    bordo = {(x, y) for x in range(larghezza) for y in range(altezza)
             if x in (0, larghezza - 1) or y in (0, altezza - 1)}
    interne = [(x, y) for y in range(1, altezza - 1) for x in range(1, larghezza - 1)]
    n_muri = round(densita_muri * len(interne))
    n_blocchi = round(densita_blocchi * len(interne))
    if n_muri + n_blocchi + 1 + max_chiavi + max_porte + tv > len(interne):
        raise ValueError("troppi oggetti per le caselle interne")

    scelte = rng.sample(interne, n_muri + n_blocchi + 1)
    muri = bordo | set(scelte[:n_muri])
    blocchi = set(scelte[n_muri:n_muri + n_blocchi])
    agente = scelte[-1]
    chiavi, porte = set(), set()
    if max_chiavi or max_porte:
        libere = [p for p in interne if p not in muri and p not in blocchi and p != agente]
        n_porte = rng.randint(0, max_porte)
        varchi = _varchi(muri, libere)
        rng.shuffle(varchi)
        porte = set(varchi[:n_porte])
        restanti = [p for p in libere if p not in porte]
        porte |= set(rng.sample(restanti, n_porte - len(porte)))
        restanti = [p for p in restanti if p not in porte]
        chiavi = set(rng.sample(restanti, rng.randint(0, max_chiavi)))
    tvs, canale = set(), 0
    if tv:
        libere = [p for p in interne if p not in muri and p not in blocchi and p != agente
                  and p not in chiavi and p not in porte]
        tvs = set(rng.sample(libere, tv))
        canale = rng.randrange(N_CANALI)
    return Stato(larghezza, altezza, agente, frozenset(muri), frozenset(blocchi),
                 frozenset(chiavi), frozenset(porte), 0, frozenset(tvs), canale)
