"""Fase 8: la famiglia di mondi. Stessi oggetti della Fase 2, regole in parte diverse.

`step8(stato, azione, mondo)` restituisce (stato dopo, esito). L'esito è il nome della regola che si è
applicata: così "scivola" vale anche quando il blocco si ferma dopo una sola casella, e per prevederlo
basta sapere che davanti c'è un blocco e dietro una casella libera.
"""
from __future__ import annotations

from mondo import BLOCCO, DIREZIONI, PORTA, VUOTO, Stato, _con, cella, step

from cervelli.base import ESITI_2, Transizione, esito

SCIVOLA, SPINGE_DUE, TIRA = "scivola", "spinge due", "tira"
ESITI_8 = ESITI_2 + (SCIVOLA, SPINGE_DUE, TIRA)

MONDI = ("base", "ghiaccio", "treno", "calamita", "chiave pesante", "treno e calamita", "porte verticali")
ALLENAMENTO = MONDI[:4]
PROVA = MONDI[4:]
_REGOLE = {"base": set(), "ghiaccio": {"ghiaccio"}, "treno": {"treno"}, "calamita": {"calamita"},
           "chiave pesante": {"chiave pesante"}, "treno e calamita": {"treno", "calamita"},
           "porte verticali": {"porte verticali"}, "ponte": {"ponte"}, "ponte a tre": {"ponte a tre"}}
# 8e: mondi con il pavimento colorato (le regole dipendono da due o tre colori insieme)
MONDI_8E = ("ponte", "ponte a tre")


def colore(pavimento, pos) -> int:
    """Colore del pavimento (0 chiaro, 1 scuro); fuori dalla griglia o senza pavimento: 0."""
    return pavimento.get(pos, 0) if pavimento else 0


def passa_ponte(pavimento, stato: Stato, azione: str, tre: bool) -> bool:
    """Ponte: si passa se tra le caselle ai lati dell'agente (e, a tre, quella dell'agente) le scure sono dispari."""
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    scure = colore(pavimento, (x + dy, y - dx)) + colore(pavimento, (x - dy, y + dx))
    if tre:
        scure += colore(pavimento, (x, y))
    return scure % 2 == 1


def step8(stato: Stato, azione: str, mondo: str, pavimento=None) -> tuple[Stato, str]:
    regole = _REGOLE[mondo]
    dx, dy = DIREZIONI[azione]
    x, y = stato.agente
    p1, p2, p3 = (x + dx, y + dy), (x + 2 * dx, y + 2 * dy), (x + 3 * dx, y + 3 * dy)
    c1, c2 = cella(stato, p1), cella(stato, p2)
    nulla = (stato, esito(Transizione(stato, azione, stato)))
    if c1 == VUOTO and regole & {"ponte", "ponte a tre"} and \
            not passa_ponte(pavimento, stato, azione, "ponte a tre" in regole):
        return nulla
    if c1 == BLOCCO:
        if "chiave pesante" in regole and stato.tasca > 0:
            return nulla
        if "treno" in regole and c2 == BLOCCO and cella(stato, p3) == VUOTO:
            return _con(stato, agente=p1, blocchi=(stato.blocchi - {p1}) | {p3}), SPINGE_DUE
        if "ghiaccio" in regole and c2 == VUOTO:
            fine = p2
            while cella(stato, (fine[0] + dx, fine[1] + dy)) == VUOTO:
                fine = (fine[0] + dx, fine[1] + dy)
            return _con(stato, agente=p1, blocchi=(stato.blocchi - {p1}) | {fine}), SCIVOLA
    if c1 == PORTA and "porte verticali" in regole and dx != 0:
        return nulla
    if c1 == VUOTO and "calamita" in regole and cella(stato, (x - dx, y - dy)) == BLOCCO:
        dietro = (x - dx, y - dy)
        return _con(stato, agente=p1, blocchi=(stato.blocchi - {dietro}) | {(x, y)}), TIRA
    dopo = step(stato, azione)
    return dopo, esito(Transizione(stato, azione, dopo))
