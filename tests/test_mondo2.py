"""Test 12-17 della Fase 2: chiavi, porte e tasca. Ogni docstring dice quale errore cattura."""
import random

import pytest

import mondo
from mondo import AZIONI, BLOCCO, CHIAVE, DIREZIONI, MURO, PORTA, VUOTO, Stato, cella, da_testo, disegna, step


def scena(davanti, dietro, azione, tasca=0, lato=9):
    """Agente al centro, `davanti` e `dietro` nella direzione `azione` (come nei test della Fase 1)."""
    c = lato // 2
    dx, dy = DIREZIONI[azione]
    muri = {(x, y) for x in range(lato) for y in range(lato) if x in (0, lato - 1) or y in (0, lato - 1)}
    ins = {MURO: muri, BLOCCO: set(), CHIAVE: set(), PORTA: set()}
    for tipo, pos in ((davanti, (c + dx, c + dy)), (dietro, (c + 2 * dx, c + 2 * dy))):
        if tipo != VUOTO:
            ins[tipo].add(pos)
    return Stato(lato, lato, (c, c), frozenset(muri), frozenset(ins[BLOCCO]),
                 frozenset(ins[CHIAVE]), frozenset(ins[PORTA]), tasca)


def avanti(pos, azione, k=1):
    dx, dy = DIREZIONI[azione]
    return (pos[0] + k * dx, pos[1] + k * dy)


def test_12_chiave_raccolta():
    """La regola nuova più semplice: l'agente va sulla chiave, la chiave sparisce, la tasca sale."""
    s = da_testo("""
        #####
        #AK.#
        #####
    """)
    t = step(s, "destra")
    assert t.agente == (2, 1) and t.chiavi == frozenset() and t.tasca == 1


def test_13_porta_senza_chiave_e_un_muro():
    """Senza chiave la porta blocca come un muro."""
    s = da_testo("""
        #####
        #AD.#
        #####
    """)
    assert step(s, "destra") == s


def test_14_porta_con_chiave_si_apre_e_consuma_la_chiave():
    """La chiave si consuma: una seconda porta richiede una seconda chiave."""
    s = da_testo("""
        ######
        #ADD.#
        ######
        tasca: 1
    """)
    t = step(s, "destra")
    assert t.agente == (2, 1) and t.porte == frozenset({(3, 1)}) and t.tasca == 0
    assert step(t, "destra") == t


@pytest.mark.parametrize("ostacolo", ["K", "D"])
def test_15_il_blocco_non_entra_su_chiavi_e_porte(ostacolo):
    """La svista più probabile: trattare chiavi e porte come vuoto quando si spinge un blocco."""
    s = da_testo(f"""
        ######
        #AB{ostacolo}.#
        ######
        tasca: 1
    """)
    assert step(s, "destra") == s


CASI = [
    # (davanti, dietro, tasca, atteso)
    (CHIAVE, VUOTO, 0, "raccoglie"),
    (CHIAVE, MURO, 1, "raccoglie"),
    (PORTA, VUOTO, 0, "nulla"),
    (PORTA, VUOTO, 1, "apre"),
    (PORTA, MURO, 2, "apre"),
    (BLOCCO, CHIAVE, 0, "nulla"),
    (BLOCCO, PORTA, 1, "nulla"),
    (VUOTO, PORTA, 0, "agente"),
]


@pytest.mark.parametrize("azione", AZIONI)
@pytest.mark.parametrize("davanti,dietro,tasca,atteso", CASI)
def test_16_tutte_le_direzioni(azione, davanti, dietro, tasca, atteso):
    """Gli errori di segno su dx e dy, come nel test 6."""
    s = scena(davanti, dietro, azione, tasca)
    t = step(s, azione)
    d = avanti(s.agente, azione)
    if atteso == "nulla":
        assert t == s
        return
    assert t.agente == d and t.muri == s.muri and t.blocchi == s.blocchi
    if atteso == "raccoglie":
        assert t.chiavi == s.chiavi - {d} and t.tasca == tasca + 1 and t.porte == s.porte
    elif atteso == "apre":
        assert t.porte == s.porte - {d} and t.tasca == tasca - 1 and t.chiavi == s.chiavi
    else:
        assert (t.chiavi, t.porte, t.tasca) == (s.chiavi, s.porte, s.tasca)


def test_17_generatore_fase2():
    """Tasca a zero, oggetti senza sovrapposizioni, numeri nei limiti, riproducibile."""
    for seme in range(200):
        s = mondo.genera_livello(random.Random(seme), max_chiavi=2, max_porte=2)
        assert s.tasca == 0
        assert len(s.chiavi) <= 2 and len(s.porte) <= 2
        insiemi = [s.muri, s.blocchi, s.chiavi, s.porte, frozenset({s.agente})]
        assert sum(len(i) for i in insiemi) == len(frozenset().union(*insiemi))
        assert da_testo(disegna(s)) == s
    a = mondo.genera_livello(random.Random(5), max_chiavi=2, max_porte=2)
    assert a == mondo.genera_livello(random.Random(5), max_chiavi=2, max_porte=2)


def test_17b_senza_chiavi_e_porte_il_generatore_e_quello_della_fase_1():
    """Gli esperimenti della Fase 1 devono restare riproducibili identici."""
    import importlib.util
    import pathlib
    vecchio = pathlib.Path(__file__).parent.parent / "mondo_fase1_backup.py"
    if not vecchio.exists():
        pytest.skip("copia del mondo della Fase 1 non presente")
    spec = importlib.util.spec_from_file_location("mondo_f1", vecchio)
    m1 = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["mondo_f1"] = m1  # serve alle dataclass
    spec.loader.exec_module(m1)
    for seme in range(50):
        a = mondo.genera_livello(random.Random(seme))
        b = m1.genera_livello(random.Random(seme))
        assert (a.agente, a.muri, a.blocchi) == (b.agente, b.muri, b.blocchi)


def test_tasca_nel_disegno():
    s = da_testo("""
        ####
        #A.#
        ####
        tasca: 2
    """)
    assert s.tasca == 2 and disegna(s).endswith("tasca: 2")
