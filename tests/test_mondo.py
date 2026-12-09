"""Test 1-7 della Fase 1 (più alcuni controlli di base su da_testo, disegna e genera_livello).

Ogni test dice nel docstring quale errore cattura. Questi test li ha scritti Claude e il codice
di mondo.py li deve superare senza che i test vengano modificati.
"""
import copy
import random

import pytest

import mondo
from mondo import AZIONI, BLOCCO, DIREZIONI, MURO, VUOTO, Stato, cella, da_testo, disegna, step


# ---------- aiuti ----------

def scena(davanti, dietro, azione, lato=9):
    """Griglia lato x lato con l'agente al centro; mette `davanti` e `dietro` nella direzione `azione`.

    Così i casi 1-5 si costruiscono identici in tutte e quattro le direzioni (test 6).
    """
    c = lato // 2
    agente = (c, c)
    dx, dy = DIREZIONI[azione]
    muri = {(x, y) for x in range(lato) for y in range(lato)
            if x in (0, lato - 1) or y in (0, lato - 1)}
    blocchi = set()
    for tipo, pos in ((davanti, (c + dx, c + dy)), (dietro, (c + 2 * dx, c + 2 * dy))):
        if tipo == MURO:
            muri.add(pos)
        elif tipo == BLOCCO:
            blocchi.add(pos)
    return Stato(lato, lato, agente, frozenset(muri), frozenset(blocchi))


def piu(pos, azione, k=1):
    dx, dy = DIREZIONI[azione]
    return (pos[0] + k * dx, pos[1] + k * dy)


# ---------- test 1-5 (una direzione) ----------

def test_1_movimento_nel_vuoto():
    """Caso base: se fallisce, nient'altro ha senso."""
    s = da_testo("""
        #####
        #A..#
        #####
    """)
    t = step(s, "destra")
    assert t.agente == (2, 1)
    assert t.blocchi == s.blocchi and t.muri == s.muri


def test_2_muro_davanti_resta_fermo():
    """I muri bloccano davvero (qui il muro è il bordo)."""
    s = da_testo("""
        #####
        #A..#
        #####
    """)
    assert step(s, "sinistra") == s
    assert step(s, "su") == s


def test_3_blocco_con_vuoto_dietro_si_muovono_entrambi():
    """La regola centrale del mondo."""
    s = da_testo("""
        ######
        #AB..#
        ######
    """)
    t = step(s, "destra")
    assert t.agente == (2, 1)
    assert t.blocchi == frozenset({(3, 1)})


def test_4_blocco_con_muro_dietro_nessuno_si_muove():
    """Il blocco non deve entrare nel muro."""
    s = da_testo("""
        #####
        #.AB#
        #####
    """)
    assert step(s, "destra") == s


def test_5_due_blocchi_in_fila_nessuno_si_muove():
    """Errore tipico: spingere tutta la fila."""
    s = da_testo("""
        #######
        #ABB..#
        #######
    """)
    assert step(s, "destra") == s


# ---------- test 6: i casi 1-5 in tutte le direzioni ----------

CASI = [
    # (davanti, dietro, si_muove_agente, si_muove_blocco)
    (VUOTO, VUOTO, True, False),    # caso 1
    (VUOTO, MURO, True, False),     # caso 1, con qualcosa dietro: conta solo davanti
    (VUOTO, BLOCCO, True, False),   # caso 1, idem
    (MURO, VUOTO, False, False),    # caso 2
    (MURO, BLOCCO, False, False),   # caso 2
    (BLOCCO, VUOTO, True, True),    # caso 3
    (BLOCCO, MURO, False, False),   # caso 4
    (BLOCCO, BLOCCO, False, False), # caso 5
]


@pytest.mark.parametrize("azione", AZIONI)
@pytest.mark.parametrize("davanti,dietro,muove_agente,muove_blocco", CASI)
def test_6_tutte_le_direzioni(azione, davanti, dietro, muove_agente, muove_blocco):
    """Gli errori di segno su dx e dy sono i bug più comuni e spesso colpiscono una direzione sola."""
    s = scena(davanti, dietro, azione)
    t = step(s, azione)
    if muove_agente:
        assert t.agente == piu(s.agente, azione)
    else:
        assert t == s
    if muove_blocco:
        attesi = (s.blocchi - {piu(s.agente, azione)}) | {piu(s.agente, azione, 2)}
        assert t.blocchi == attesi
    elif muove_agente:
        assert t.blocchi == s.blocchi
    assert t.muri == s.muri


# ---------- test 7 ----------

@pytest.mark.parametrize("azione", AZIONI)
def test_7_step_non_modifica_lo_stato_in_ingresso(azione):
    """Se step modificasse lo stato, le transizioni salvate cambierebbero di nascosto."""
    rng = random.Random(7)
    for _ in range(50):
        s = mondo.genera_livello(rng)
        copia = copy.deepcopy(s)
        step(s, azione)
        assert s == copia
        assert disegna(s) == disegna(copia)


# ---------- controlli di base sulle funzioni di supporto ----------

def test_cella_fuori_griglia_vale_muro():
    """Il cervello guarda due caselle avanti: accanto al bordo la seconda cade fuori griglia."""
    s = da_testo("""
        ####
        #A.#
        ####
    """)
    assert cella(s, (-1, 1)) == MURO
    assert cella(s, (1, -1)) == MURO
    assert cella(s, (4, 1)) == MURO
    assert cella(s, (0, 1)) == MURO
    assert cella(s, (2, 1)) == VUOTO
    assert cella(s, (1, 1)) == VUOTO  # la casella dell'agente


def test_azione_sconosciuta_solleva_errore():
    s = da_testo("""
        ####
        #A.#
        ####
    """)
    with pytest.raises(ValueError):
        step(s, "salta")


def test_da_testo_e_disegna_sono_inversi():
    testo = "#######\n#.....#\n#.AB..#\n#..#..#\n#######"
    s = da_testo(testo)
    assert disegna(s) == testo
    rng = random.Random(1)
    for _ in range(30):
        g = mondo.genera_livello(rng)
        assert da_testo(disegna(g)) == g


@pytest.mark.parametrize("testo", [
    "####\n#..#\n####",             # nessun agente
    "####\n#AA#\n####",             # due agenti
    "####\n#A.#\n#..\n####",        # righe di lunghezza diversa
    "####\n#A..\n####",             # bordo aperto
    "####\n#Ax#\n####",             # carattere sconosciuto
])
def test_da_testo_rifiuta_disegni_non_validi(testo):
    with pytest.raises(ValueError):
        da_testo(testo)


def test_genera_livello_rispetta_i_vincoli():
    for seme in range(20):
        s = mondo.genera_livello(random.Random(seme), larghezza=10, altezza=7,
                                 densita_muri=0.1, densita_blocchi=0.2)
        bordo = {(x, y) for x in range(10) for y in range(7) if x in (0, 9) or y in (0, 6)}
        assert bordo <= s.muri
        interne = 8 * 5
        assert len(s.muri - bordo) == round(0.1 * interne)
        assert len(s.blocchi) == round(0.2 * interne)
        assert s.agente not in s.muri and s.agente not in s.blocchi
        assert not (s.muri & s.blocchi)
        assert not (s.blocchi & bordo)


def test_genera_livello_e_riproducibile():
    a = mondo.genera_livello(random.Random(42))
    b = mondo.genera_livello(random.Random(42))
    assert a == b


def test_genera_livello_troppo_pieno_solleva_errore():
    with pytest.raises(ValueError):
        mondo.genera_livello(random.Random(0), larghezza=4, altezza=4,
                             densita_muri=0.5, densita_blocchi=0.5)
